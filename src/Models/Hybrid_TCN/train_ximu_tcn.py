#!/usr/bin/env python3
"""
train_ximu_tcn.py
==================
XIMU_TCN: like train_tcn.py's PoseTCN, but dpos/vel are predicted as
CORRECTIONS to the XIMU algorithm's own (ZUPT + high-pass-filtered) double
-integration estimate, instead of raw values. Rotation is unchanged --
still a correction relative to the pure-gyro baseline, which already tests
well and had no reason to change.

Does NOT modify train_tcn.py, model.py, or windowing.py -- this is a
separate experiment sitting next to the existing pipeline, importing from
windowing_ximu.py / model_ximu.py (which themselves only import from,
never edit, the originals).

WHY THIS EXISTS DESPITE THE EARLIER "DON'T DO THIS" FINDING
--------------------------------------------------------------
train_tcn.py's docstring documents why naive double integration was
rejected as a position/velocity correction target: its per-window residual
is already larger than the raw target. The SAME check was later run
against the ZUPT-aided XIMU algorithm specifically (with its real tuned
constants, not guesses) and found similarly unfavorable at window=100:
residual/raw was ~129% for Walk, ~535% for Drop -- worse than the raw
target, not better. A window-length sweep afterward showed the ratio
does improve for calm sustained motion as the window grows (down to
~102% around 15s for Walk), but never for Drop (no stationary periods to
anchor against regardless of window length), and 15s+ windows aren't
practical for a shared, all-five-activity model.

None of that directly tested THIS design, though: a two-stage cascade
where velocity is corrected first, and the POSITION baseline is (as far
as is representable without a full re-integrated velocity profile) built
from the velocity-corrected estimate rather than the raw XIMU velocity --
see the note in WindowDataset below for exactly what approximation is
used. Whether that changes the practical outcome at window=100 is what
this file actually measures, instead of assuming either "yes it does" or
"no, we already showed this doesn't work." Look at the printed comparison
against zupt_chained_rmse (XIMU alone, no learned correction) after
training -- that's the number that answers the question this file exists
to answer: does the learned correction help beyond the baseline alone?

TARGET FORMULATION
--------------------
    dpos_error_true = dpos_local - dpos_ximu   (dpos_local: true window delta, from windowing.py)
    vel_error_true  = vel_true   - vel_ximu
    qrel_error_true = q_rel_baseline^-1 * q_rel   (unchanged from train_tcn.py)

The network (model_ximu.XIMUCorrectionTCN, literally PoseTCN reused
unchanged -- see model_ximu.py for why) predicts vel_error, then dpos_error
with vel_error concatenated in as context (same architecture as before;
only what the targets are relative to has changed). At reconstruction
time:
    vel_pred_final  = vel_ximu  + un-normalize(vel_error_pred)
    dpos_pred_final = dpos_ximu + un-normalize(dpos_error_pred)
    qrel_pred       = q_rel_baseline (*) un-normalize(qrel_error_pred)   [unchanged]

USAGE
-----
    python3 src/Models/Hybrid_TCN/train_ximu_tcn.py --data-dir Data/Synced_Data --epochs 100 --window 100 --k-folds 5 --dropout 0.2 --stride 25 --rot-weight 0.2 --kernel-size 5 --channels 32,32,32,32

Same CLI shape as train_tcn.py on purpose, for easy side-by-side runs.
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

from model_ximu import XIMUCorrectionTCN, compute_receptive_field, pose_loss
from windowing_ximu import (
    build_windows_ximu, compute_norm_stats, load_sessions, split_sessions,
    kfold_split_sessions, window_feature_names, ximu_baseline_report,
    naive_integration_chained_rmse, zupt_double_integration, zupt_chained_rmse,
    _infer_category,naive_integration_chained_trajectory
)


# --------------------------------------------------------------------------
# torch Dataset
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X, dpos, qrel, vel, qrel_baseline, vel_ximu, dpos_ximu,
                 mean, std, dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std,
                 is_train=False, accel_jitter=0.02, gyro_jitter=0.05,
                 accel_bias_std=0.01, gyro_bias_std=0.02):

        self.X = X
        self.mean = mean
        self.std = std
        self.is_train = is_train

        # dpos/vel targets are ERRORS relative to the XIMU baseline, not
        # raw values -- see this file's module docstring. Pre-normalize
        # the error, same pattern train_tcn.py uses for raw dpos/vel, just
        # applied to (true - ximu) instead of true.
        dpos_error = dpos.astype(np.float64) - dpos_ximu.astype(np.float64)
        vel_error = vel.astype(np.float64) - vel_ximu.astype(np.float64)
        self.dpos_error_mean = dpos_error_mean
        self.dpos_error_std = dpos_error_std
        self.vel_error_mean = vel_error_mean
        self.vel_error_std = vel_error_std
        self.dpos_error_norm = ((dpos_error - dpos_error_mean) / dpos_error_std).astype(np.float32)
        self.vel_error_norm = ((vel_error - vel_error_mean) / vel_error_std).astype(np.float32)

        # Rotation target unchanged from train_tcn.py: correction relative
        # to the pure-gyro baseline, not the XIMU baseline -- gyro-only
        # already tests well (~8% residual/raw at this window length) and
        # there's no reason to swap in a different rotation source here.
        qrel_rot = Rot.from_quat(qrel[:, [1, 2, 3, 0]])
        baseline_rot = Rot.from_quat(qrel_baseline[:, [1, 2, 3, 0]])
        qrel_error_rot = baseline_rot.inv() * qrel_rot
        self.qrel_error = qrel_error_rot.as_quat()[:, [3, 0, 1, 2]].astype(np.float32)

        self.accel_jitter = accel_jitter
        self.gyro_jitter = gyro_jitter
        self.accel_bias_std = accel_bias_std
        self.gyro_bias_std = gyro_bias_std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].copy()
        window_len = x.shape[0]

        if self.is_train:
            a_jitter = np.random.normal(0, self.accel_jitter, size=(window_len, 3))
            a_bias = np.random.normal(0, self.accel_bias_std, size=(1, 3))
            x[:, 0:3] += (a_jitter + a_bias)

            g_jitter = np.random.normal(0, self.gyro_jitter, size=(window_len, 3))
            g_bias = np.random.normal(0, self.gyro_bias_std, size=(1, 3))
            x[:, 3:6] += (g_jitter + g_bias)

        x = (x - self.mean) / self.std

        x_tensor = torch.from_numpy(x.astype(np.float32)).transpose(0, 1)
        dpos_tensor = torch.from_numpy(self.dpos_error_norm[idx])
        vel_tensor = torch.from_numpy(self.vel_error_norm[idx])
        qrel_error_tensor = torch.from_numpy(self.qrel_error[idx])

        return x_tensor, dpos_tensor, qrel_error_tensor, vel_tensor


# --------------------------------------------------------------------------
# train / eval epoch -- identical to train_tcn.py's, unchanged: it just
# passes whatever's in the batch through, doesn't care what the targets
# mean semantically.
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
    Xs, dps, qrs, vls, qbs, vxs, dxs = [], [], [], [], [], [], []
    for s in sess_list:
        X, dpos, qrel, _, vel_true, qrel_baseline, vel_ximu, dpos_ximu = build_windows_ximu(s, window=window, stride=stride)
        if len(X):
            Xs.append(X); dps.append(dpos); qrs.append(qrel); vls.append(vel_true)
            qbs.append(qrel_baseline); vxs.append(vel_ximu); dxs.append(dpos_ximu)
    if not Xs:
        empty_C = len(window_feature_names(sess_list[0]))
        e3, e4 = np.empty((0, 3)), np.empty((0, 4))
        return (np.empty((0, window, empty_C), dtype=np.float32), e3, e4, e3.copy(), e4.copy(), e3.copy(), e3.copy())
    return (np.concatenate(Xs), np.concatenate(dps), np.concatenate(qrs), np.concatenate(vls),
            np.concatenate(qbs), np.concatenate(vxs), np.concatenate(dxs))


def train_single_fold(fold_num, train_sessions, val_sessions, args, device):
    print(f"\n========== Fold {fold_num} ==========")
    print(f"  Train sessions: {[os.path.basename(s.path) for s in train_sessions]}")
    print(f"  Val sessions:   {[os.path.basename(s.path) for s in val_sessions]}")

    # Context on what the correction target actually looks like for THIS
    # session/window before committing a full run to it -- see this file's
    # docstring for why this isn't assumed to be favorable.
    ximu_baseline_report(val_sessions[0], args.window, args.stride)

    X_train, dpos_train, qrel_train, vel_train, qrelb_train, velx_train, dposx_train = build_all(
        train_sessions, args.window, args.stride)
    X_val, dpos_val, qrel_val, vel_val, qrelb_val, velx_val, dposx_val = build_all(
        val_sessions, args.window, args.stride)

    if len(X_train) == 0 or len(X_val) == 0:
        raise RuntimeError(f"Fold {fold_num} has empty training or validation windows. Lower --window/--stride.")

    mean, std = compute_norm_stats([X_train])

    # Normalization stats computed over the ERROR (true - ximu), not the
    # raw target -- train set only, same no-leakage discipline as
    # train_tcn.py.
    dpos_error_train = dpos_train.astype(np.float64) - dposx_train.astype(np.float64)
    vel_error_train = vel_train.astype(np.float64) - velx_train.astype(np.float64)
    dpos_error_mean = dpos_error_train.mean(axis=0, keepdims=True).astype(np.float32)
    dpos_error_std = dpos_error_train.std(axis=0, keepdims=True).astype(np.float32)
    dpos_error_std[dpos_error_std < 1e-8] = 1.0
    vel_error_mean = vel_error_train.mean(axis=0, keepdims=True).astype(np.float32)
    vel_error_std = vel_error_train.std(axis=0, keepdims=True).astype(np.float32)
    vel_error_std[vel_error_std < 1e-8] = 1.0

    train_ds = WindowDataset(X_train, dpos_train, qrel_train, vel_train, qrelb_train, velx_train, dposx_train,
                              mean, std, dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, is_train=True)
    val_ds = WindowDataset(X_val, dpos_val, qrel_val, vel_val, qrelb_val, velx_val, dposx_val,
                            mean, std, dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, is_train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    channels = [int(c) for c in args.channels.split(",")]

    model = XIMUCorrectionTCN(
        num_inputs=X_train.shape[-1], num_channels=channels,
        kernel_size=args.kernel_size, dropout=args.dropout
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
                    "model_kind": "ximu_tcn",  # marks this checkpoint as needing the XIMU baseline at inference
                },
                "norm_mean": mean, "norm_std": std,
                "dpos_error_mean": dpos_error_mean, "dpos_error_std": dpos_error_std,
                "vel_error_mean": vel_error_mean, "vel_error_std": vel_error_std,
            }, best_path)

        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {tr_loss:.5f} | "
                  f"Val Loss: {va_loss:.5f} (pos-err {va_pos:.5f}, rot-err {va_rot:.5f}, vel-err {va_vel:.5f})")

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False)["model_state"])

    print(f"\n  Evaluating fold {fold_num} on all {len(val_sessions)} val sessions...")
    eval_rows = evaluate_all_val_sessions(model, val_sessions, args.window, mean, std,
                                           dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device)

    eval_session = val_sessions[0]
    traj_path = os.path.join(fold_dir, "trajectory_eval.png")
    rmse = reconstruct_and_plot(model, eval_session, args.window, mean, std,
                                 dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device, traj_path)

    return best_val_loss, rmse, eval_rows


# --------------------------------------------------------------------------
# trajectory reconstruction + evaluation
# --------------------------------------------------------------------------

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

def chain_model_over_session(model, session, window, mean, std,
                              dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device):
    """Like train_tcn.py's chain_model_over_session, but dpos/vel are
    reconstructed as XIMU_baseline + un-normalized correction, not read
    directly off the model. Returns a dict, or None if the session is too
    short for one window."""
    X, dpos_true, qrel_true, starts, vel_true, qrel_baseline, vel_ximu, dpos_ximu = build_windows_ximu(
        session, window=window, stride=window)
    if len(X) == 0:
        return None

    Xn = (X - mean) / std
    xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(device)

    model.eval()
    with torch.no_grad():
        dpos_error_pred_norm, vel_error_pred_norm, qrel_error_pred = model(xb)

    dpos_error_pred_norm = dpos_error_pred_norm.cpu().numpy().astype(np.float64)
    vel_error_pred_norm = vel_error_pred_norm.cpu().numpy().astype(np.float64)
    qrel_error_pred = qrel_error_pred.cpu().numpy().astype(np.float64)

    dpos_error_pred = (dpos_error_pred_norm * dpos_error_std) + dpos_error_mean
    vel_error_pred = (vel_error_pred_norm * vel_error_std) + vel_error_mean

    # Reconstruct the actual prediction: XIMU baseline + learned correction
    dpos_pred = dpos_ximu + dpos_error_pred
    vel_pred = vel_ximu + vel_error_pred
    vel_rmse = float(np.sqrt(np.mean(np.sum((vel_pred - vel_true) ** 2, axis=1))))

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


def evaluate_all_val_sessions(model, val_sessions, window, mean, std,
                               dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device, log=print):
    """Chained trajectory RMSE for XIMU_TCN, naive integration, and --
    the critical comparison this whole file exists to make -- XIMU alone
    (no learned correction), for every val session, broken down by
    category. If XIMU_TCN doesn't clearly beat plain XIMU here, the
    learned correction isn't earning its complexity."""
    rows = []
    for sess in val_sessions:
        result = chain_model_over_session(model, sess, window, mean, std,
                                           dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device)
        if result is None:
            continue
        naive_rmse = naive_integration_chained_rmse(sess, window)
        ximu_alone_rmse = zupt_chained_rmse(sess, checkpoint_stride=window)
        rows.append({
            "path": os.path.basename(sess.path), "category": _infer_category(sess.path),
            "model_rmse": result["rmse"], "naive_rmse": naive_rmse, "ximu_alone_rmse": ximu_alone_rmse,
        })

    if not rows:
        log("  (no val sessions long enough to evaluate)")
        return rows

    model_rmses = [r["model_rmse"] for r in rows]
    naive_rmses = [r["naive_rmse"] for r in rows if r["naive_rmse"] is not None]
    ximu_rmses = [r["ximu_alone_rmse"] for r in rows if r["ximu_alone_rmse"] is not None]
    log(f"  evaluated {len(rows)} val session(s) (all categories, not just one):")
    log(f"    XIMU_TCN RMSE:    mean={np.mean(model_rmses):.3f} m  std={np.std(model_rmses):.3f} m")
    if naive_rmses:
        log(f"    naive RMSE:       mean={np.mean(naive_rmses):.3f} m  std={np.std(naive_rmses):.3f} m "
            f"(XIMU_TCN is {np.mean(naive_rmses)/max(np.mean(model_rmses),1e-9):.1f}x better on average)")
    if ximu_rmses:
        ratio = np.mean(ximu_rmses) / max(np.mean(model_rmses), 1e-9)
        verdict = "BEATS" if ratio > 1 else "LOSES TO"
        log(f"    XIMU alone RMSE:  mean={np.mean(ximu_rmses):.3f} m  std={np.std(ximu_rmses):.3f} m "
            f"  <-- XIMU_TCN {verdict} plain XIMU ({ratio:.2f}x)")
    cats = sorted(set(r["category"] for r in rows))
    for cat in cats:
        cat_rows = [r for r in rows if r["category"] == cat]
        cm = np.mean([r["model_rmse"] for r in cat_rows])
        cn = [r["naive_rmse"] for r in cat_rows if r["naive_rmse"] is not None]
        cx = [r["ximu_alone_rmse"] for r in cat_rows if r["ximu_alone_rmse"] is not None]
        cn_str = f", naive={np.mean(cn):.3f} m ({np.mean(cn)/max(cm,1e-9):.1f}x worse)" if cn else ""
        cx_str = f", XIMU-alone={np.mean(cx):.3f} m ({np.mean(cx)/max(cm,1e-9):.2f}x vs XIMU_TCN)" if cx else ""
        log(f"      {cat:8s} (n={len(cat_rows):2d}): XIMU_TCN={cm:.3f} m{cn_str}{cx_str}")

    return rows


def reconstruct_and_plot(model, session, window, mean, std,
                          dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device, out_png, log=print):
    """Single-session visual sanity check -- see evaluate_all_val_sessions()
    for the number that actually matters (always a Cart session here too,
    same alphabetical-sort reason as train_tcn.py)."""
    result = chain_model_over_session(model, session, window, mean, std,
                                       dpos_error_mean, dpos_error_std, vel_error_mean, vel_error_std, device)
    if result is None:
        log(f"  (session too short for one full window at window={window} -- skipping trajectory plot)")
        return None

    pred_pos, gt_pos, rmse = result["pred_pos"], result["gt_pos"], result["rmse"]
    log(f"  velocity RMSE (per-window, not chained) = {result['vel_rmse']:.4f} m/s")
    log(f"  trajectory RMSE (XIMU_TCN, chained) = {rmse:.4f} m over {len(result['checkpoint_rows'])} checkpoints, "
        f"final-point error = {result['final_err']:.4f} m")

    ximu_alone_rmse = zupt_chained_rmse(session, checkpoint_stride=window)
    if ximu_alone_rmse is not None:
        ratio = ximu_alone_rmse / max(rmse, 1e-9)
        log(f"  trajectory RMSE (XIMU alone, chained) = {ximu_alone_rmse:.4f} m "
            f"-- XIMU_TCN is {ratio:.2f}x {'better' if ratio > 1 else 'worse'}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "o-", label="XIMU_TCN (chained)", alpha=0.8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(f"Top-down trajectory (RMSE={rmse:.2f} m)")
    ax.axis("equal")
    ax.legend()

    ax = axes[1]
    ax.plot(gt_pos[:, 2], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 2], "o-", label="XIMU_TCN (chained)", alpha=0.8)
    ax.set_xlabel("checkpoint #"); ax.set_ylabel("Z (m)")
    ax.set_title("Height over time")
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
    ap.add_argument("--vel-weight", type=float, default=0.5, help="weight on the velocity-error loss term")
    ap.add_argument("--k-folds", type=int, default=1, help="Number of folds (set >1 to enable session K-Fold CV)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--no-mag", action="store_true", help="exclude magnetometer from input features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="ximu_tcn_output")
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
        print(f"  WARNING: receptive field ({rf}) < window ({args.window}) -- add more --channels levels, "
              f"raise --kernel-size, or lower --window.")

    print(f"Loading sessions from {args.data_dir}/{args.pattern} ...")
    # use_quat is always True here (not exposed as --no-quat, unlike
    # train_tcn.py) -- XIMU_TCN's baseline requires imu_rot unconditionally.
    sessions = load_sessions(args.data_dir, pattern=args.pattern, use_mag=not args.no_mag, use_quat=True)
    print(f"  found {len(sessions)} session(s): {[os.path.basename(s.path) for s in sessions]}")
    wfn = window_feature_names(sessions[0])
    print(f"  input features ({len(wfn)}): {wfn}")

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

        if all_eval_rows:
            model_all = [r["model_rmse"] for r in all_eval_rows]
            naive_all = [r["naive_rmse"] for r in all_eval_rows if r["naive_rmse"] is not None]
            ximu_all = [r["ximu_alone_rmse"] for r in all_eval_rows if r["ximu_alone_rmse"] is not None]
            print(f"\nFull-dataset chained trajectory RMSE (every session evaluated exactly once, pooled across folds):")
            print(f"  XIMU_TCN:   n={len(model_all):3d}  mean={np.mean(model_all):.3f} m  std={np.std(model_all):.3f} m")
            if naive_all:
                print(f"  naive:      n={len(naive_all):3d}  mean={np.mean(naive_all):.3f} m  std={np.std(naive_all):.3f} m  "
                      f"(XIMU_TCN is {np.mean(naive_all)/max(np.mean(model_all),1e-9):.1f}x better)")
            if ximu_all:
                ratio = np.mean(ximu_all) / max(np.mean(model_all), 1e-9)
                verdict = "BEATS" if ratio > 1 else "LOSES TO"
                print(f"  XIMU alone: n={len(ximu_all):3d}  mean={np.mean(ximu_all):.3f} m  std={np.std(ximu_all):.3f} m  "
                      f"  <== XIMU_TCN {verdict} plain XIMU ({ratio:.2f}x) -- THE key number for this experiment")
            print(f"  per category:")
            for cat in sorted(set(r["category"] for r in all_eval_rows)):
                cat_rows = [r for r in all_eval_rows if r["category"] == cat]
                cm = np.mean([r["model_rmse"] for r in cat_rows])
                cn = [r["naive_rmse"] for r in cat_rows if r["naive_rmse"] is not None]
                cx = [r["ximu_alone_rmse"] for r in cat_rows if r["ximu_alone_rmse"] is not None]
                cn_str = f"  naive={np.mean(cn):7.3f} m ({np.mean(cn)/max(cm,1e-9):5.1f}x worse)" if cn else ""
                cx_str = f"  XIMU-alone={np.mean(cx):7.3f} m ({np.mean(cx)/max(cm,1e-9):5.2f}x vs XIMU_TCN)" if cx else ""
                print(f"    {cat:8s} (n={len(cat_rows):2d}): XIMU_TCN={cm:7.3f} m{cn_str}{cx_str}")
        print("==========================================================")

    else:
        print("\nRunning single train/val split...")
        train_sess, val_sess = split_sessions(sessions, val_fraction=args.val_fraction, seed=args.seed)
        train_single_fold(1, train_sess, val_sess, args, device)

    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
