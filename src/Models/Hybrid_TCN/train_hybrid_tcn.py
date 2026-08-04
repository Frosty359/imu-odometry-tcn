#!/usr/bin/env python3
"""
train_tcn.py
============
Trains a Temporal Convolutional Network to estimate IMU position + rotation
change from raw sensor windows, using synced session CSVs (the format
sync_core.py produces: gt_pos_*, gt_quat_*, imu_accel_*, imu_gyro_*,
imu_mag_*, imu_*_bias_*, imu_quat_*).

WHY THE TARGET IS A "DELTA", NOT ABSOLUTE POSITION
---------------------------------------------------
It's tempting to just have the network output the absolute (x, y, z)
position directly. That doesn't work, for a basic reason: absolute position
isn't observable from an isolated window of IMU data. A 1-second window of
accelerometer/gyro/mag readings looks identical whether the device is
sitting at the origin or ten meters away in the same orientation doing the
same motion -- there's nothing in the sensor data itself that encodes
"where in the room" you are. Only integration all the way from a known
starting point tells you that, and a sliding-window model with a finite
receptive field fundamentally can't do that.

What a window *does* contain enough information for is the CHANGE in
position and orientation that happened during that window. So that's what
this model predicts:
    dpos : how much the position changed over the window, expressed in the
           body frame the device was in at the START of the window
    drot : how much the orientation changed over the window (as a unit
           quaternion), also relative to the window's starting frame

At evaluation time, these per-window deltas get chained together --
starting from a known true pose and repeatedly rotating + adding each
predicted delta -- to reconstruct an absolute trajectory that can be
compared against GT. See reconstruct_and_plot() below. This is the same
idea used in published learned-inertial-odometry work (e.g. RoNIN, IONet):
predict local motion, integrate to get global position.

ROTATION IS PREDICTED AS A CORRECTION; POSITION/VELOCITY ARE NOT
------------------------------------------------------------------
windowing.py's build_windows() also returns q_rel_baseline: a self
-contained (no ground truth involved) gyro-only integration of THIS
window's own gyro stream. Checked against synced_Walk_7.csv, that baseline
alone already lands within ~8% of the true rotation magnitude over a
1s/100-sample window -- gyro integration barely drifts on that timescale.
So PoseTCN's rot_head doesn't predict the rotation itself; it predicts a
small correction (drot_error) on top of q_rel_baseline, composed back
together below wherever the final rotation is needed. Much smaller, much
more learnable target for the same reason residual learning generally
helps: the network only has to model what the physics baseline gets wrong,
not the whole quantity from scratch.

The obvious next thought -- do the same thing for position, correcting a
naive double-integration of gravity-compensated accel -- was tried and
measured, not assumed. It doesn't work here: even swapping in
*ground-truth* orientation (removing all orientation-estimation error from
the picture), the double-integration residual is already LARGER than the
raw dpos target by the shortest horizon tested (10 samples / 0.1s), and
gets worse from there. Smoothing the accelerometer first didn't change
that. In other words, "correcting" that baseline would hand the network a
target that's *harder* than the raw one, not easier -- this is the classic,
well-documented reason pure double-integration pedestrian dead reckoning is
barely usable past a fraction of a second on consumer-grade IMUs (why
ZUPT/Kalman-filter/learned-correction approaches exist in that literature
at all). See windowing.naive_integration_baseline_report() to reproduce
this check on your own data.

What DOES carry over from that idea for position: PoseTCN still has a
vel_head (predicting raw, uncorrected window-end velocity) whose output is
fed into pos_head as extra context -- a lighter-weight cascade that gives
the shared backbone an easier, correlated auxiliary task without anchoring
to a baseline we've shown is actively misleading at this timescale.
build_windows() also hands the network lin_accel_win0: the
gravity-compensated acceleration already re-expressed in the window's own
starting frame at every timestep (via this window's own gyro, still
self-contained), removing the need for the network to discover "track my
own rotation since window-start and re-project" on its own -- the one part
of the original idea that reliably reduces what the network has to learn
without relying on a numerically fragile target.

USAGE
-----
    python3 src/Models/Hybrid_TCN/train_hybrid_tcn.py --data-dir Data/Synced_Data --epochs 100 --window 100 --k-folds 5 --dropout 0.2 --stride 25 --rot-weight 0.2 --kernel-size 5 --channels 32,32,32,32

Expects one or more synced_*.csv files in --data-dir (as produced by
sync_core.py / sync_merge_gui.py from earlier).
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot
from torch.utils.data import DataLoader, Dataset

from model import PoseTCN, compute_receptive_field, pose_loss
from windowing import (build_windows, compute_norm_stats, load_sessions, split_sessions,
                        kfold_split_sessions, window_feature_names, naive_integration_baseline_report,
                        naive_integration_chained_rmse, naive_integration_chained_trajectory,
                        zupt_double_integration, zupt_chained_rmse, _infer_category)


# --------------------------------------------------------------------------
# torch Dataset -- thin wrapper around the (already-verified) numpy arrays
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X, dpos, qrel, vel, qrel_baseline, mean, std, dpos_mean, dpos_std,
                 vel_mean, vel_std, is_train=False,
                 accel_jitter=0.02, gyro_jitter=0.05,
                 accel_bias_std=0.01, gyro_bias_std=0.02):

        self.X = X
        self.dpos = dpos.astype(np.float32)
        self.vel = vel.astype(np.float32)
        self.mean = mean
        self.std = std
        self.is_train = is_train

        # Target position/velocity scaling stats
        self.dpos_mean = dpos_mean
        self.dpos_std = dpos_std
        self.vel_mean = vel_mean
        self.vel_std = vel_std

        # Pre-normalize target position deltas and velocity (rotation is
        # never normalized -- it's a unit quaternion either way)
        self.dpos_norm = (self.dpos - self.dpos_mean) / self.dpos_std
        self.vel_norm = (self.vel - self.vel_mean) / self.vel_std

        # Rotation target is a CORRECTION relative to the gyro-only
        # baseline (q_rel_baseline), not the raw rotation -- see the note
        # near the top of this file. qrel_baseline_inv * qrel composes
        # elementwise across the (M,) rotation stacks.
        qrel_rot = Rot.from_quat(qrel[:, [1, 2, 3, 0]])
        baseline_rot = Rot.from_quat(qrel_baseline[:, [1, 2, 3, 0]])
        qrel_error_rot = baseline_rot.inv() * qrel_rot
        self.qrel_error = qrel_error_rot.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)  # xyzw -> wxyz

        # Physical noise scales
        self.accel_jitter = accel_jitter      # m/s^2 (per timestep)
        self.gyro_jitter = gyro_jitter        # rad/s (per timestep)
        self.accel_bias_std = accel_bias_std  # m/s^2 (constant per window)
        self.gyro_bias_std = gyro_bias_std    # rad/s (constant per window)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        # 1. Extract a raw unnormalized window copy: shape (window_len, C)
        x = self.X[idx].copy()
        window_len = x.shape[0]

        # 2. Apply augmentation ONLY during training
        if self.is_train:
            # --- ACCELEROMETER (Channels 0, 1, 2) ---
            a_jitter = np.random.normal(0, self.accel_jitter, size=(window_len, 3))
            a_bias = np.random.normal(0, self.accel_bias_std, size=(1, 3))
            x[:, 0:3] += (a_jitter + a_bias)

            # --- GYROSCOPE (Channels 3, 4, 5) ---
            g_jitter = np.random.normal(0, self.gyro_jitter, size=(window_len, 3))
            g_bias = np.random.normal(0, self.gyro_bias_std, size=(1, 3))
            x[:, 3:6] += (g_jitter + g_bias)
            # Note: lin_accel_win0 (the last 3 channels, if present) is left
            # un-augmented here -- it's derived from accel+gyro, so it
            # already inherits their noise indirectly; jittering it a
            # second time independently wouldn't correspond to any real
            # sensor noise source.

        # 3. Apply input feature normalization AFTER adding noise
        x = (x - self.mean) / self.std

        # 4. Convert to PyTorch tensors (return normalized dpos/vel, and the
        # rotation-baseline-relative error, not the raw rotation)
        x_tensor = torch.from_numpy(x.astype(np.float32)).transpose(0, 1)
        dpos_tensor = torch.from_numpy(self.dpos_norm[idx])
        vel_tensor = torch.from_numpy(self.vel_norm[idx])
        qrel_error_tensor = torch.from_numpy(self.qrel_error[idx])

        return x_tensor, dpos_tensor, qrel_error_tensor, vel_tensor


# --------------------------------------------------------------------------
# train / eval epoch
# --------------------------------------------------------------------------

def run_epoch(model, loader, device, rot_weight, vel_weight, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total = pos_total = rot_total = vel_total = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, dpos, qrel_error, vel in loader:
            x, dpos, qrel_error, vel = x.to(device), dpos.to(device), qrel_error.to(device), vel.to(device)
            if train:
                optimizer.zero_grad()
            dpos_pred, vel_pred, qrel_error_pred = model(x)
            loss, pos_l, rot_l, vel_l = pose_loss(
                dpos_pred, dpos, qrel_error_pred, qrel_error, rot_weight=rot_weight,
                vel_pred=vel_pred, vel_true=vel, vel_weight=vel_weight,
            )
            if train:
                loss.backward()
                optimizer.step()
            bs = x.size(0)
            total += loss.item() * bs
            pos_total += pos_l.item() * bs
            rot_total += rot_l.item() * bs
            vel_total += vel_l.item() * bs
            n += bs
    if n == 0:
        return None, None, None, None
    return total / n, pos_total / n, rot_total / n, vel_total / n


def build_all(sess_list, window, stride):
    Xs, dps, qrs, vls, qbs = [], [], [], [], []
    for s in sess_list:
        X, dpos, qrel, _, vel_true, qrel_baseline = build_windows(s, window=window, stride=stride)
        if len(X):
            Xs.append(X)
            dps.append(dpos)
            qrs.append(qrel)
            vls.append(vel_true)
            qbs.append(qrel_baseline)
    if not Xs:
        empty_C = len(window_feature_names(sess_list[0]))
        return (np.empty((0, window, empty_C), dtype=np.float32),
                np.empty((0, 3)), np.empty((0, 4)), np.empty((0, 3)), np.empty((0, 4)))
    return np.concatenate(Xs), np.concatenate(dps), np.concatenate(qrs), np.concatenate(vls), np.concatenate(qbs)


def train_single_fold(fold_num, train_sessions, val_sessions, args, device):
    print(f"\n========== Fold {fold_num} ==========")
    print(f"  Train sessions: {[os.path.basename(s.path) for s in train_sessions]}")
    print(f"  Val sessions:   {[os.path.basename(s.path) for s in val_sessions]}")

    # Naive double-integration baseline, for context on what the model needs
    # to beat -- see the note near the top of this file for why this is
    # diagnostic-only and not something dpos/vel are trained against.
    naive_integration_baseline_report(val_sessions[0], args.window, args.stride)

    # Build windows independently for train/val
    X_train, dpos_train, qrel_train, vel_train, qrelb_train = build_all(train_sessions, args.window, args.stride)
    X_val, dpos_val, qrel_val, vel_val, qrelb_val = build_all(val_sessions, args.window, args.stride)

    if len(X_train) == 0 or len(X_val) == 0:
        raise RuntimeError(f"Fold {fold_num} has empty training or validation windows. Lower --window/--stride.")

    # Input feature normalization stats (computed ONLY on training set)
    mean, std = compute_norm_stats([X_train])

    # Position/velocity target normalization stats (computed ONLY on training set)
    dpos_mean = dpos_train.mean(axis=0, keepdims=True).astype(np.float32)
    dpos_std = dpos_train.std(axis=0, keepdims=True).astype(np.float32)
    dpos_std[dpos_std < 1e-8] = 1.0
    vel_mean = vel_train.mean(axis=0, keepdims=True).astype(np.float32)
    vel_std = vel_train.std(axis=0, keepdims=True).astype(np.float32)
    vel_std[vel_std < 1e-8] = 1.0

    # Data loaders
    train_ds = WindowDataset(X_train, dpos_train, qrel_train, vel_train, qrelb_train,
                              mean, std, dpos_mean, dpos_std, vel_mean, vel_std, is_train=True)
    val_ds = WindowDataset(X_val, dpos_val, qrel_val, vel_val, qrelb_val,
                            mean, std, dpos_mean, dpos_std, vel_mean, vel_std, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    channels = [int(c) for c in args.channels.split(",")]
    
    # Instantiate fresh model for each fold
    model = PoseTCN(
        num_inputs=X_train.shape[-1],
        num_channels=channels,
        kernel_size=args.kernel_size,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

    best_val_loss = float("inf")
    fold_dir = os.path.join(args.out_dir, f"fold_{fold_num}") if args.k_folds > 1 else args.out_dir
    os.makedirs(fold_dir, exist_ok=True)
    best_path = os.path.join(fold_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_pos, tr_rot, tr_vel = run_epoch(model, train_loader, device, args.rot_weight, args.vel_weight, optimizer=optimizer)
        va_loss, va_pos, va_rot, va_vel = run_epoch(model, val_loader, device, args.rot_weight, args.vel_weight, optimizer=None)

        scheduler.step(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save({
                "model_state": model.state_dict(),
                "config": {
                    "num_inputs": X_train.shape[-1], "channels": channels,
                    "kernel_size": args.kernel_size, "dropout": args.dropout,
                    "window": args.window, "feature_names": window_feature_names(train_sessions[0]),
                },
                "norm_mean": mean, "norm_std": std,
                "dpos_mean": dpos_mean, "dpos_std": dpos_std,  # Save target stats for inference
                "vel_mean": vel_mean, "vel_std": vel_std,
            }, best_path)

        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {tr_loss:.5f} | "
                  f"Val Loss: {va_loss:.5f} (pos {va_pos:.5f}, rot-err {va_rot:.5f}, vel {va_vel:.5f})")

    # Reload the BEST checkpoint (lowest val loss seen), not whatever state
    # training happened to end on -- with plateau-based LR decay the last
    # epoch usually isn't far off, but there's no reason to leave it to
    # chance when the checkpoint is right there.
    # weights_only=False: this checkpoint was written a few lines above by
    # this same run and contains numpy arrays (norm_mean/std, dpos_mean/std,
    # vel_mean/std) alongside the model weights, not just tensors -- PyTorch
    # 2.6 defaults torch.load to weights_only=True, which refuses to
    # unpickle those. Safe here since it's self-generated, not an untrusted
    # file.
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state"])

    # Evaluate EVERY val session (all categories), not just one -- see
    # evaluate_all_val_sessions()'s docstring for why relying on a single
    # session here would be misleading.
    print(f"\n  Evaluating fold {fold_num} on all {len(val_sessions)} val sessions...")
    eval_rows = evaluate_all_val_sessions(model, val_sessions, args.window, mean, std,
                                           dpos_mean, dpos_std, vel_mean, vel_std, device)

    # Keep the single-session plot too, for a visual sanity check
    eval_session = val_sessions[0]
    traj_path = os.path.join(fold_dir, "trajectory_eval.png")
    rmse = reconstruct_and_plot(model, eval_session, args.window, mean, std,
                                 dpos_mean, dpos_std, vel_mean, vel_std, device, traj_path)

    return best_val_loss, rmse, eval_rows


def compute_error_metrics(session, window, pred_pos, gt_pos, dpos_pred, dpos_true, checkpoint_rows, out_png=None):
    """Position error metrics for the model AND, for direct comparison,
    naive double integration and the ZUPT/XIMU algorithm -- same metrics,
    same methodology, computed the same way for all three so the numbers
    are actually comparable:
      - traj_rmse / traj_mae: whole-trajectory error (chained), RMSE and MAE.
      - window_rmse / window_mae: per-window error (UNCHAINED -- each
        window's own isolated prediction quality, using the TRUE rotation
        at that window's start to define the frame, same convention
        dpos_true/dpos_pred already use -- not muddied by any chained
        -rotation drift).
      - error_over_time / drift_rate_m_per_s: the chained error at every
        checkpoint, plus a linear-fit slope (m/s) summarizing how fast it
        grows. If out_png is given, plots all three methods on one chart.

    Args -- pred_pos/gt_pos/dpos_pred/dpos_true/checkpoint_rows all already
    exist as local variables at the point chain_model_over_session returns
    its dict (session, window are what it was called with):
        session, window       -- as passed to chain_model_over_session
        pred_pos, gt_pos       -- the (N+1, 3) CHAINED arrays already built
        dpos_pred, dpos_true   -- the (M, 3) UNCHAINED per-window arrays
                                   already computed
        checkpoint_rows        -- the list/array of GT row indices at each
                                   checkpoint, already built

    Requires naive_integration_chained_trajectory and
    zupt_double_integration to be imported in the calling file -- both
    already are in train_tcn.py; train_ximu_tcn.py needs
    naive_integration_chained_trajectory added to its existing
    `from windowing_ximu import (...)` line (zupt_double_integration is
    already there in both).
    """
    n = len(session)
    starts = np.arange(0, n - window, window)
    dt = float(np.median(np.diff(session.t)))

    def _rmse_mae(errs):
        errs = np.asarray(errs)
        return float(np.sqrt(np.mean(errs ** 2))), float(np.mean(errs))

    results = {"model": {"traj_errs": np.linalg.norm(pred_pos - gt_pos, axis=1),
                          "window_errs": np.linalg.norm(dpos_pred - dpos_true, axis=1)}}

    # ---- naive double integration ----
    naive_traj = naive_integration_chained_trajectory(session, window)
    if naive_traj is not None:
        naive_pred_pos, naive_gt_pos, _ = naive_traj
        vel_session = np.cumsum(session.lin_accel_session * dt, axis=0)
        pos_session = np.cumsum(vel_session * dt, axis=0)
        naive_dpos = np.empty((len(starts), 3))
        for k, s in enumerate(starts):
            e = s + window - 1
            q0 = session.gt_rot[s]
            naive_dpos[k] = q0.inv().apply((pos_session[e] - pos_session[s]) - vel_session[s] * ((e - s) * dt))
        results["naive"] = {"traj_errs": np.linalg.norm(naive_pred_pos - naive_gt_pos, axis=1),
                             "window_errs": np.linalg.norm(naive_dpos - dpos_true, axis=1)}

    # ---- ZUPT / XIMU ----
    zupt_result = zupt_double_integration(session)
    if zupt_result is not None:
        zupt_pos, _, _ = zupt_result
        zupt_dpos = np.empty((len(starts), 3))
        for k, s in enumerate(starts):
            e = s + window - 1
            q0 = session.gt_rot[s]
            zupt_dpos[k] = q0.inv().apply(zupt_pos[e] - zupt_pos[s])
        results["ximu"] = {"traj_errs": np.linalg.norm(zupt_pos[checkpoint_rows] - gt_pos, axis=1),
                            "window_errs": np.linalg.norm(zupt_dpos - dpos_true, axis=1)}

    elapsed_t = np.arange(len(results["model"]["traj_errs"])) * window * dt

    print(f"  {'method':10s} {'traj RMSE':>10s} {'traj MAE':>10s} {'window RMSE':>12s} {'window MAE':>11s} {'drift m/s':>10s}")
    out = {}
    for name, d in results.items():
        tr, tm = _rmse_mae(d["traj_errs"])
        wr, wm = _rmse_mae(d["window_errs"])
        slope = float(np.polyfit(elapsed_t, d["traj_errs"], 1)[0]) if len(elapsed_t) >= 2 else 0.0
        print(f"  {name:10s} {tr:10.4f} {tm:10.4f} {wr:12.4f} {wm:11.4f} {slope:10.4f}")
        out[name] = {"traj_rmse": tr, "traj_mae": tm, "window_rmse": wr, "window_mae": wm,
                      "error_over_time": d["traj_errs"], "drift_rate_m_per_s": slope}

    if out_png is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, d in results.items():
            ax.plot(elapsed_t, d["traj_errs"], "o-", label=name, alpha=0.85)
        ax.set_xlabel("elapsed time (s)"); ax.set_ylabel("position error (m)")
        ax.set_title("Error propagation over time")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
        print(f"  wrote {out_png}")

    out["elapsed_t"] = elapsed_t
    return out

# --------------------------------------------------------------------------
# trajectory reconstruction + evaluation plot
# --------------------------------------------------------------------------

def chain_model_over_session(model, session, window, mean, std, dpos_mean, dpos_std,
                              vel_mean, vel_std, device, zupt_correct=False):
    """Roll the model over one session using non-overlapping windows
    (stride=window), chaining predicted deltas from the session's TRUE
    starting pose. Shared by reconstruct_and_plot() (single session, for
    the plot) and evaluate_all_val_sessions() (every val session, for the
    numbers that actually matter). Returns a dict, or None if the session
    is too short for one window.

    zupt_correct=True: reuses zupt_double_integration()'s stationarity
    detector (same tuned thresholds) and, for any window where the WHOLE
    window is flagged stationary, overrides the model's dpos prediction
    with zero instead of trusting it. Motivation: the model has no
    equivalent of ZUPT's explicit "we're not moving" reset, so even small,
    unbiased per-window noise accumulates via chaining over a long mostly
    -still session -- exactly the failure mode behind the model's biggest
    category loss to the ZUPT algorithm (Still, ~2.2x worse). This is NOT
    a Kalman filter -- no uncertainty propagation, just a hard override
    when the classical detector is confident -- but it's the same
    underlying idea in its simplest form. Velocity/rotation predictions
    are left as the model's own; only dpos gets overridden, since that's
    what actually accumulates into trajectory drift.
    """
    X, dpos_true, qrel_true, starts, vel_true, qrel_baseline = build_windows(session, window=window, stride=window)
    if len(X) == 0:
        return None

    Xn = (X - mean) / std
    xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(device)

    model.eval()
    with torch.no_grad():
        dpos_pred_norm, vel_pred_norm, qrel_error_pred = model(xb)

    dpos_pred_norm = dpos_pred_norm.cpu().numpy().astype(np.float64)
    vel_pred_norm = vel_pred_norm.cpu().numpy().astype(np.float64)
    qrel_error_pred = qrel_error_pred.cpu().numpy().astype(np.float64)

    dpos_pred = (dpos_pred_norm * dpos_std) + dpos_mean
    vel_pred = (vel_pred_norm * vel_std) + vel_mean
    vel_rmse = float(np.sqrt(np.mean(np.sum((vel_pred - vel_true) ** 2, axis=1))))

    if zupt_correct:
        zupt_result = zupt_double_integration(session)
        if zupt_result is not None:
            _, _, stationary = zupt_result
            for k, s in enumerate(starts):
                e = s + window - 1
                if stationary[s:e + 1].all():
                    dpos_pred[k] = 0.0

    baseline_rot = Rot.from_quat(qrel_baseline[:, [1, 2, 3, 0]])
    error_rot = Rot.from_quat(qrel_error_pred[:, [1, 2, 3, 0]])
    qrel_pred = (baseline_rot * error_rot).as_quat()[:, [3, 0, 1, 2]]

    p = session.gt_pos[starts[0]].copy()
    q = session.gt_rot[starts[0]]
    pred_pos = [p.copy()]
    checkpoint_rows = [starts[0]]
    for k in range(len(starts)):
        p = p + q.apply(dpos_pred[k])
        q = q * Rot.from_quat(qrel_pred[k][[1, 2, 3, 0]])
        pred_pos.append(p.copy())
        checkpoint_rows.append(starts[k] + window - 1)

    pred_pos = np.array(pred_pos)
    gt_pos = session.gt_pos[checkpoint_rows]
    rmse = float(np.sqrt(np.mean(np.sum((pred_pos - gt_pos) ** 2, axis=1))))
    final_err = float(np.linalg.norm(pred_pos[-1] - gt_pos[-1]))

    metrics = compute_error_metrics(session, window, pred_pos, gt_pos, dpos_pred, dpos_true, checkpoint_rows)

    return {"pred_pos": pred_pos, "gt_pos": gt_pos, "checkpoint_rows": checkpoint_rows,
        "rmse": rmse, "final_err": final_err, "vel_rmse": vel_rmse, **metrics}


def evaluate_all_val_sessions(model, val_sessions, window, mean, std, dpos_mean, dpos_std,
                               vel_mean, vel_std, device, log=print):
    """Chained trajectory RMSE (model AND the naive-integration baseline)
    for EVERY val session in the fold, broken down by activity category
    (see windowing._infer_category), not just one. reconstruct_and_plot()'s
    single-session plot is worth keeping for a visual sanity check, but
    because load_sessions() sorts alphabetically and 'Cart' sorts before
    'Drop'/'Still'/'Throw'/'Walk', val_sessions[0] is a Cart session in
    EVERY fold -- so relying on it alone silently tells you nothing about
    the other four activities, ever. This is the number to actually trust.
    Returns a list of per-session dicts (session path, category, model
    rmse, naive rmse) for the caller to pool across folds.
    """
    rows = []
    for sess in val_sessions:
        result = chain_model_over_session(model, sess, window, mean, std, dpos_mean, dpos_std,
                                           vel_mean, vel_std, device)
        if result is None:
            continue
        result_zc = chain_model_over_session(model, sess, window, mean, std, dpos_mean, dpos_std,
                                              vel_mean, vel_std, device, zupt_correct=True)
        naive_rmse = naive_integration_chained_rmse(sess, window)
        zupt_rmse = zupt_chained_rmse(sess, checkpoint_stride=window)  # same checkpoint spacing, fair comparison
        rows.append({
            "path": os.path.basename(sess.path), "category": _infer_category(sess.path),
            "model_rmse": result["rmse"], "model_zc_rmse": result_zc["rmse"] if result_zc else None,
            "naive_rmse": naive_rmse, "zupt_rmse": zupt_rmse,
        })

    if not rows:
        log("  (no val sessions long enough to evaluate)")
        return rows

    model_rmses = [r["model_rmse"] for r in rows]
    model_zc_rmses = [r["model_zc_rmse"] for r in rows if r["model_zc_rmse"] is not None]
    naive_rmses = [r["naive_rmse"] for r in rows if r["naive_rmse"] is not None]
    zupt_rmses = [r["zupt_rmse"] for r in rows if r["zupt_rmse"] is not None]
    log(f"  evaluated {len(rows)} val session(s) (all categories, not just one):")
    log(f"    model RMSE:       mean={np.mean(model_rmses):.3f} m  std={np.std(model_rmses):.3f} m")
    if model_zc_rmses:
        log(f"    model+ZUPT-corr:  mean={np.mean(model_zc_rmses):.3f} m  std={np.std(model_zc_rmses):.3f} m "
            f"({np.mean(model_rmses)/max(np.mean(model_zc_rmses),1e-9):.2f}x vs plain model)")
    if naive_rmses:
        log(f"    naive RMSE:       mean={np.mean(naive_rmses):.3f} m  std={np.std(naive_rmses):.3f} m "
            f"(model is {np.mean(naive_rmses)/max(np.mean(model_rmses),1e-9):.1f}x better on average)")
    if zupt_rmses:
        log(f"    ZUPT RMSE:        mean={np.mean(zupt_rmses):.3f} m  std={np.std(zupt_rmses):.3f} m "
            f"(model is {np.mean(zupt_rmses)/max(np.mean(model_rmses),1e-9):.2f}x vs ZUPT-algo, "
            f"real tuned constants)")
    cats = sorted(set(r["category"] for r in rows))
    for cat in cats:
        cat_rows = [r for r in rows if r["category"] == cat]
        cm = np.mean([r["model_rmse"] for r in cat_rows])
        cmz = [r["model_zc_rmse"] for r in cat_rows if r["model_zc_rmse"] is not None]
        cn = [r["naive_rmse"] for r in cat_rows if r["naive_rmse"] is not None]
        cz = [r["zupt_rmse"] for r in cat_rows if r["zupt_rmse"] is not None]
        cmz_str = f", model+ZUPT-corr={np.mean(cmz):.3f} m" if cmz else ""
        cn_str = f", naive={np.mean(cn):.3f} m ({np.mean(cn)/max(cm,1e-9):.1f}x worse)" if cn else ""
        cz_str = f", ZUPT={np.mean(cz):.3f} m ({np.mean(cz)/max(cm,1e-9):.2f}x vs model)" if cz else ""
        log(f"      {cat:8s} (n={len(cat_rows):2d}): model={cm:.3f} m{cmz_str}{cn_str}{cz_str}")

    return rows


def reconstruct_and_plot(model, session, window, mean, std, dpos_mean, dpos_std,
                          vel_mean, vel_std, device, out_png, log=print):
    """Single-session visual sanity check -- see evaluate_all_val_sessions()
    for the number that actually matters (this is just one session, and
    thanks to alphabetical sorting it's always a Cart one; see its
    docstring). Plots GT vs model vs the self-contained naive-integration
    baseline, each on sensible axes -- the naive baseline typically
    diverges by 1-2 orders of magnitude more than GT/model (that's the
    whole point being made throughout this file), so it gets its own
    axis limits rather than being allowed to blow out the shared scale."""
    result = chain_model_over_session(model, session, window, mean, std, dpos_mean, dpos_std,
                                       vel_mean, vel_std, device)
    if result is None:
        log(f"  (session too short for one full window at window={window} -- skipping trajectory plot)")
        return None

    pred_pos, gt_pos, rmse = result["pred_pos"], result["gt_pos"], result["rmse"]
    log(f"  velocity RMSE (per-window, not chained) = {result['vel_rmse']:.4f} m/s")
    log(f"  trajectory RMSE (model, chained) = {rmse:.4f} m over {len(result['checkpoint_rows'])} checkpoints, "
        f"final-point error = {result['final_err']:.4f} m")

    naive_traj = naive_integration_chained_trajectory(session, window)
    naive_rmse = naive_integration_chained_rmse(session, window)
    if naive_rmse is not None:
        log(f"  trajectory RMSE (naive double integration, chained) = {naive_rmse:.4f} m "
            f"-- model is {naive_rmse/max(rmse,1e-9):.1f}x better")

    fig, axes = plt.subplots(1, 3 if naive_traj is not None else 2, figsize=(18 if naive_traj is not None else 12, 5))
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "o-", label="TCN (chained)", alpha=0.8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(f"Top-down trajectory (GT vs model, RMSE={rmse:.2f} m)")
    ax.axis("equal")
    ax.legend()

    ax = axes[1]
    ax.plot(gt_pos[:, 2], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 2], "o-", label="TCN (chained)", alpha=0.8)
    ax.set_xlabel("checkpoint #"); ax.set_ylabel("Z (m)")
    ax.set_title("Height over time")
    ax.legend()

    if naive_traj is not None:
        naive_pos = naive_traj[0]
        ax = axes[2]
        ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
        ax.plot(pred_pos[:, 0], pred_pos[:, 1], "o-", label="TCN (chained)", alpha=0.8)
        ax.plot(naive_pos[:, 0], naive_pos[:, 1], "-", label="Double integration", color="tab:orange", alpha=0.7)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_title(f"Same trajectory + naive baseline (RMSE={naive_rmse:.1f} m)\n"
                      f"own panel: on GT/model's scale this would be off the chart")
        ax.legend()

    fig.suptitle(f"{os.path.basename(session.path)} ({_infer_category(session.path)})")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    log(f"  wrote {out_png}")
    return rmse


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=".", help="folder containing synced session CSVs")
    ap.add_argument("--pattern", default="synced_*.csv")
    ap.add_argument("--window", type=int, default=100, help="samples per window (100 = 1s @ 100Hz)")
    ap.add_argument("--stride", type=int, default=10, help="samples between window starts (training only)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", default="32,32,64,64,64", help="comma-separated TCN channel widths, one per level")
    ap.add_argument("--kernel-size", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--rot-weight", type=float, default=1.0, help="weight on the rotation-error loss term")
    ap.add_argument("--vel-weight", type=float, default=0.5, help="weight on the velocity loss term")
    ap.add_argument("--k-folds", type=int, default=1, help="Number of folds (set >1 to enable session K-Fold CV)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--no-mag", action="store_true", help="exclude magnetometer from input features")
    ap.add_argument("--no-quat", action="store_true", help="exclude onboard IMU quaternion from input features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="hybrid_tcn_output")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    channels = [int(c) for c in args.channels.split(",")]
    rf = compute_receptive_field(args.kernel_size, len(channels))
    print(f"TCN receptive field: {rf} timesteps (window = {args.window})")
    if rf < args.window:
        print(f"  WARNING: receptive field ({rf}) < window ({args.window}) -- the model will "
              f"only ever see the most recent {rf} samples of each window; the earliest "
              f"{args.window - rf} samples are never used. Add more --channels levels, raise "
              f"--kernel-size, or lower --window to fix this.")

    print(f"Loading sessions from {args.data_dir}/{args.pattern} ...")
    sessions = load_sessions(args.data_dir, pattern=args.pattern,
                              use_mag=not args.no_mag, use_quat=not args.no_quat)
    print(f"  found {len(sessions)} session(s): {[os.path.basename(s.path) for s in sessions]}")
    wfn = window_feature_names(sessions[0])
    print(f"  input features ({len(wfn)}): {wfn}")

    # --------------------------------------------------------------------------
    # K-Fold Execution or Single Split Execution
    # --------------------------------------------------------------------------
    if args.k_folds > 1:
        val_losses, rmses, all_eval_rows = [], [], []
        print(f"\nStarting {args.k_folds}-fold session-level cross-validation...")
        
        for fold_num, train_sess, val_sess in kfold_split_sessions(sessions, k_folds=args.k_folds, seed=args.seed):
            best_val_loss, rmse, eval_rows = train_single_fold(fold_num, train_sess, val_sess, args, device)
            val_losses.append(best_val_loss)
            if rmse is not None:
                rmses.append(rmse)
            all_eval_rows.extend(eval_rows)

        print("\n================ Cross Validation Summary ================")
        print(f"Mean Val Loss:                  {np.mean(val_losses):.5f} +/- {np.std(val_losses):.5f}")
        if rmses:
            print(f"Mean Trajectory RMSE (fold-plot, Cart-biased -- see below): {np.mean(rmses):.4f} +/- {np.std(rmses):.4f} m")

        # Stratified k-fold means every session was val exactly once across
        # all folds -- pooling all_eval_rows gives a full-dataset,
        # per-category model-vs-naive-integration comparison, not just
        # whatever single (always-Cart) session each fold's plot used.
        if all_eval_rows:
            model_all = [r["model_rmse"] for r in all_eval_rows]
            model_zc_all = [r["model_zc_rmse"] for r in all_eval_rows if r["model_zc_rmse"] is not None]
            naive_all = [r["naive_rmse"] for r in all_eval_rows if r["naive_rmse"] is not None]
            zupt_all = [r["zupt_rmse"] for r in all_eval_rows if r["zupt_rmse"] is not None]
            print(f"\nFull-dataset chained trajectory RMSE (every session evaluated exactly once, pooled across folds):")
            print(f"  model:             n={len(model_all):3d}  mean={np.mean(model_all):.3f} m  std={np.std(model_all):.3f} m")
            if model_zc_all:
                print(f"  model+ZUPT-corr:   n={len(model_zc_all):3d}  mean={np.mean(model_zc_all):.3f} m  std={np.std(model_zc_all):.3f} m  "
                      f"({np.mean(model_all)/max(np.mean(model_zc_all),1e-9):.2f}x vs plain model)")
            if naive_all:
                print(f"  naive integration: n={len(naive_all):3d}  mean={np.mean(naive_all):.3f} m  std={np.std(naive_all):.3f} m  "
                      f"(model is {np.mean(naive_all)/max(np.mean(model_all),1e-9):.1f}x better on average)")
            if zupt_all:
                print(f"  ZUPT algorithm:    n={len(zupt_all):3d}  mean={np.mean(zupt_all):.3f} m  std={np.std(zupt_all):.3f} m  "
                      f"(model is {np.mean(zupt_all)/max(np.mean(model_all),1e-9):.2f}x vs ZUPT-algo, real tuned constants)")
            print(f"  per category:")
            for cat in sorted(set(r["category"] for r in all_eval_rows)):
                cat_rows = [r for r in all_eval_rows if r["category"] == cat]
                cm = np.mean([r["model_rmse"] for r in cat_rows])
                cmz = [r["model_zc_rmse"] for r in cat_rows if r["model_zc_rmse"] is not None]
                cn = [r["naive_rmse"] for r in cat_rows if r["naive_rmse"] is not None]
                cz = [r["zupt_rmse"] for r in cat_rows if r["zupt_rmse"] is not None]
                cmz_str = f"  model+ZUPT-corr={np.mean(cmz):7.3f} m" if cmz else ""
                cn_str = f"  naive={np.mean(cn):7.3f} m ({np.mean(cn)/max(cm,1e-9):5.1f}x worse)" if cn else ""
                cz_str = f"  ZUPT={np.mean(cz):7.3f} m ({np.mean(cz)/max(cm,1e-9):5.2f}x vs model)" if cz else ""
                print(f"    {cat:8s} (n={len(cat_rows):2d}): model={cm:7.3f} m{cmz_str}{cn_str}{cz_str}")
        print("==========================================================")
        
    else:
        print("\nRunning single train/val split...")
        train_sess, val_sess = split_sessions(sessions, val_fraction=args.val_fraction, seed=args.seed)
        train_single_fold(1, train_sess, val_sess, args, device)

    # Save run configuration
    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()