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

USAGE
-----
    python3 src/Models/TCN/train_tcn.py --data-dir Data/Synced_Data --epochs 100 --window 100 --k-folds 5 --dropout 0.2 --stride 25 --rot-weight 0.2 --kernel-size 5 --channels 32,32,32,32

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
from windowing import build_windows, compute_norm_stats, load_sessions, split_sessions, kfold_split_sessions


# --------------------------------------------------------------------------
# torch Dataset -- thin wrapper around the (already-verified) numpy arrays
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X, dpos, qrel, mean, std, dpos_mean, dpos_std, is_train=False,
                 accel_jitter=0.02, gyro_jitter=0.05,
                 accel_bias_std=0.01, gyro_bias_std=0.02):
        
        self.X = X
        self.dpos = dpos.astype(np.float32)
        self.qrel = qrel.astype(np.float32)
        self.mean = mean
        self.std = std
        self.is_train = is_train

        # Target position scaling stats
        self.dpos_mean = dpos_mean
        self.dpos_std = dpos_std

        # Pre-normalize target position deltas
        self.dpos_norm = (self.dpos - self.dpos_mean) / self.dpos_std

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

        # 3. Apply input feature normalization AFTER adding noise
        x = (x - self.mean) / self.std

        # 4. Convert to PyTorch tensors (return normalized dpos)
        x_tensor = torch.from_numpy(x.astype(np.float32)).transpose(0, 1)
        dpos_tensor = torch.from_numpy(self.dpos_norm[idx])
        qrel_tensor = torch.from_numpy(self.qrel[idx])

        return x_tensor, dpos_tensor, qrel_tensor


# --------------------------------------------------------------------------
# train / eval epoch
# --------------------------------------------------------------------------

def run_epoch(model, loader, device, rot_weight, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total = pos_total = rot_total = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, dpos, qrel in loader:
            x, dpos, qrel = x.to(device), dpos.to(device), qrel.to(device)
            if train:
                optimizer.zero_grad()
            dpos_pred, qrel_pred = model(x)
            loss, pos_l, rot_l = pose_loss(dpos_pred, dpos, qrel_pred, qrel, rot_weight=rot_weight)
            if train:
                loss.backward()
                optimizer.step()
            bs = x.size(0)
            total += loss.item() * bs
            pos_total += pos_l.item() * bs
            rot_total += rot_l.item() * bs
            n += bs
    if n == 0:
        return None, None, None
    return total / n, pos_total / n, rot_total / n


def build_all(sess_list, window, stride):
    Xs, dps, qrs = [], [], []
    for s in sess_list:
        X, dpos, qrel, _ = build_windows(s, window=window, stride=stride)
        if len(X):
            Xs.append(X)
            dps.append(dpos)
            qrs.append(qrel)
    if not Xs:
        return (np.empty((0, window, sess_list[0].feat.shape[1]), dtype=np.float32),
                np.empty((0, 3)), np.empty((0, 4)))
    return np.concatenate(Xs), np.concatenate(dps), np.concatenate(qrs)

def compute_model_metrics(session, window, pred_pos, gt_pos, dpos_pred, dpos_true, out_png=None):
    """
    Computes trajectory and per-window error metrics for the model alone.
    
    Args:
        session: Synced Session object containing time `session.t`
        window (int): Window size in samples
        pred_pos (np.ndarray): Predicted positions, shape (N+1, 3)
        gt_pos (np.ndarray): Ground truth positions, shape (N+1, 3)
        dpos_pred (np.ndarray): Model predicted position deltas, shape (N, 3)
        dpos_true (np.ndarray): True position deltas, shape (N, 3)
        out_png (str, optional): Path to save the error propagation plot
    """
    # 1. Estimate sampling time delta (dt)
    dt = float(np.median(np.diff(session.t)))

    def _rmse_mae(errs):
        errs = np.asarray(errs)
        return float(np.sqrt(np.mean(errs ** 2))), float(np.mean(errs))

    # 2. Compute Euclidean distances for trajectory and window deltas
    traj_errs = np.linalg.norm(pred_pos - gt_pos, axis=1)        # Position error at checkpoints
    window_errs = np.linalg.norm(dpos_pred - dpos_true, axis=1)   # Local window step error

    # 3. Time elapsed for each checkpoint
    elapsed_t = np.arange(len(traj_errs)) * window * dt

    # 4. Calculate RMSE, MAE, and Linear Drift Rate
    traj_rmse, traj_mae = _rmse_mae(traj_errs)
    window_rmse, window_mae = _rmse_mae(window_errs)
    drift_rate = float(np.polyfit(elapsed_t, traj_errs, 1)[0]) if len(elapsed_t) >= 2 else 0.0

    # 5. Print formatted summary
    print("\n  ================ TCN Model Performance ================")
    print(f"  {'Metric':<20} | {'Value':>10}")
    print(f"  {'-'*35}")
    print(f"  {'Traj RMSE (m)':<20} | {traj_rmse:10.4f}")
    print(f"  {'Traj MAE (m)':<20} | {traj_mae:10.4f}")
    print(f"  {'Window RMSE (m)':<20} | {window_rmse:10.4f}")
    print(f"  {'Window MAE (m)':<20} | {window_mae:10.4f}")
    print(f"  {'Drift Rate (m/s)':<20} | {drift_rate:10.4f}")
    print(f"  =======================================================\n")

    # 6. Optional error over time plot
    if out_png is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(elapsed_t, traj_errs, "o-", label="Model Trajectory Error", color="tab:blue", alpha=0.85)
        ax.set_xlabel("Elapsed Time (s)")
        ax.set_ylabel("Position Error (m)")
        ax.set_title("Model Error Propagation Over Time")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
        print(f"  Saved error plot to: {out_png}")

    return {
        "traj_rmse": traj_rmse,
        "traj_mae": traj_mae,
        "window_rmse": window_rmse,
        "window_mae": window_mae,
        "drift_rate_m_per_s": drift_rate,
        "traj_errs": traj_errs,
        "window_errs": window_errs,
        "elapsed_t": elapsed_t
    }

def train_single_fold(fold_num, train_sessions, val_sessions, args, device):
    print(f"\n========== Fold {fold_num} ==========")
    print(f"  Train sessions: {[os.path.basename(s.path) for s in train_sessions]}")
    print(f"  Val sessions:   {[os.path.basename(s.path) for s in val_sessions]}")

    # Build windows independently for train/val
    X_train, dpos_train, qrel_train = build_all(train_sessions, args.window, args.stride)
    X_val, dpos_val, qrel_val = build_all(val_sessions, args.window, args.stride)

    if len(X_train) == 0 or len(X_val) == 0:
        raise RuntimeError(f"Fold {fold_num} has empty training or validation windows. Lower --window/--stride.")

    # Input feature normalization stats (computed ONLY on training set)
    mean, std = compute_norm_stats([X_train])

    # Position target normalization stats (computed ONLY on training set)
    dpos_mean = dpos_train.mean(axis=0, keepdims=True).astype(np.float32)
    dpos_std = dpos_train.std(axis=0, keepdims=True).astype(np.float32)
    dpos_std[dpos_std < 1e-8] = 1.0

    # Data loaders
    train_ds = WindowDataset(X_train, dpos_train, qrel_train, mean, std, dpos_mean, dpos_std, is_train=True)
    val_ds = WindowDataset(X_val, dpos_val, qrel_val, mean, std, dpos_mean, dpos_std, is_train=False)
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
        tr_loss, tr_pos, tr_rot = run_epoch(model, train_loader, device, args.rot_weight, optimizer=optimizer)
        va_loss, va_pos, va_rot = run_epoch(model, val_loader, device, args.rot_weight, optimizer=None)

        scheduler.step(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save({
                "model_state": model.state_dict(),
                "config": {
                    "num_inputs": X_train.shape[-1], "channels": channels,
                    "kernel_size": args.kernel_size, "dropout": args.dropout,
                    "window": args.window, "feature_names": train_sessions[0].feature_names,
                },
                "norm_mean": mean, "norm_std": std,
                "dpos_mean": dpos_mean, "dpos_std": dpos_std,  # Save target stats for inference
            }, best_path)

        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:3d}/{args.epochs} | Train Loss: {tr_loss:.5f} | Val Loss: {va_loss:.5f} (pos {va_pos:.5f}, rot {va_rot:.5f})")

    # Evaluate trajectory on first validation session of this fold
    eval_session = val_sessions[0]
    traj_path = os.path.join(fold_dir, "trajectory_eval.png")
    
    # Pass dpos_mean and dpos_std so trajectory reconstruction can un-scale predictions
    rmse = reconstruct_and_plot(model, eval_session, args.window, mean, std, dpos_mean, dpos_std, device, traj_path)

    return best_val_loss, rmse


# --------------------------------------------------------------------------
# trajectory reconstruction + evaluation plot
# --------------------------------------------------------------------------

def reconstruct_and_plot(model, session, window, mean, std, dpos_mean, dpos_std, device, out_png, log=print):
    """Roll the model over one session, chain deltas, compute metrics, and plot."""
    X, dpos_true, qrel_true, starts = build_windows(session, window=window, stride=window)
    if len(X) == 0:
        log(f"  (session too short for one full window at window={window} -- skipping trajectory plot)")
        return None

    # 1. Normalize input features using training set stats
    Xn = (X - mean) / std
    xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(device)

    model.eval()
    with torch.no_grad():
        dpos_pred_norm, qrel_pred = model(xb)
        
    dpos_pred_norm = dpos_pred_norm.cpu().numpy().astype(np.float64)
    qrel_pred = qrel_pred.cpu().numpy().astype(np.float64)

    # 2. Un-scale position predictions back to meters
    dpos_pred = (dpos_pred_norm * dpos_std) + dpos_mean

    # 3. Chain position and rotation deltas from initial ground truth pose
    p = session.gt_pos[starts[0]].copy()
    q = session.gt_rot[starts[0]]
    pred_pos = [p.copy()]
    checkpoint_rows = [starts[0]]
    
    for k in range(len(starts)):
        p = p + q.apply(dpos_pred[k])
        q = q * Rot.from_quat(qrel_pred[k][[1, 2, 3, 0]])  # wxyz -> xyzw
        pred_pos.append(p.copy())
        checkpoint_rows.append(starts[k] + window - 1)
        
    pred_pos = np.array(pred_pos)
    gt_pos = session.gt_pos[checkpoint_rows]

    # --- Compute model error metrics ---
    err_plot_path = out_png.replace(".png", "_error_propagation.png")
    metrics = compute_model_metrics(
        session=session,
        window=window,
        pred_pos=pred_pos,
        gt_pos=gt_pos,
        dpos_pred=dpos_pred,
        dpos_true=dpos_true,
        out_png=err_plot_path
    )

    # 4. Save top-down trajectory plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "o-", label="TCN (chained)", color="tab:blue", alpha=0.8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Top-down trajectory")
    ax.axis("equal")
    ax.legend()

    ax = axes[1]
    ax.plot(gt_pos[:, 2], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 2], "o-", label="TCN (chained)", color="tab:blue", alpha=0.8)
    ax.set_xlabel("checkpoint #"); ax.set_ylabel("Z (m)")
    ax.set_title("Height over time")
    ax.legend()

    fig.suptitle(f"{os.path.basename(session.path)} -- RMSE={metrics['traj_rmse']:.3f} m")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    log(f"  wrote trajectory plot to {out_png}")

    return metrics["traj_rmse"]


def double_integrate_baseline(session):
    """Naive world-frame double integration of bias-corrected accel, using
    the IMU's own onboard quaternion for orientation and GT for the initial
    position/velocity. This is the thing the TCN is trying to beat -- shown
    on the same plot for reference, not used in training."""
    accel_idx = [session.feature_names.index(c) for c in ("accel_x", "accel_y", "accel_z")]
    accel_body = session.feat[:, accel_idx].astype(np.float64)

    if "quat_w" in session.feature_names:
        quat_idx = [session.feature_names.index(c) for c in ("quat_w", "quat_x", "quat_y", "quat_z")]
        quat_wxyz = session.feat[:, quat_idx].astype(np.float64)
        rot = Rot.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
    else:
        rot = session.gt_rot  # fallback, not realistic but keeps this from crashing

    gravity = np.array([0.0, 0.0, 9.81])
    accel_world = rot.apply(accel_body) - gravity

    dt = np.diff(session.t, prepend=session.t[0])
    vel = np.cumsum(accel_world * dt[:, None], axis=0)
    pos = session.gt_pos[0] + np.cumsum(vel * dt[:, None], axis=0)
    return pos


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
    ap.add_argument("--rot-weight", type=float, default=1.0, help="weight on the rotation loss term")
    ap.add_argument("--k-folds", type=int, default=1, help="Number of folds (set >1 to enable session K-Fold CV)")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--no-mag", action="store_true", help="exclude magnetometer from input features")
    ap.add_argument("--no-quat", action="store_true", help="exclude onboard IMU quaternion from input features")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="tcn_output")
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
    print(f"  input features ({len(sessions[0].feature_names)}): {sessions[0].feature_names}")

    # --------------------------------------------------------------------------
    # K-Fold Execution or Single Split Execution
    # --------------------------------------------------------------------------
    if args.k_folds > 1:
        val_losses, rmses = [], []
        print(f"\nStarting {args.k_folds}-fold session-level cross-validation...")
        
        for fold_num, train_sess, val_sess in kfold_split_sessions(sessions, k_folds=args.k_folds, seed=args.seed):
            best_val_loss, rmse = train_single_fold(fold_num, train_sess, val_sess, args, device)
            val_losses.append(best_val_loss)
            if rmse is not None:
                rmses.append(rmse)

        print("\n================ Cross Validation Summary ================")
        print(f"Mean Val Loss:        {np.mean(val_losses):.5f} +/- {np.std(val_losses):.5f}")
        if rmses:
            print(f"Mean Trajectory RMSE: {np.mean(rmses):.4f} +/- {np.std(rmses):.4f} m")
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