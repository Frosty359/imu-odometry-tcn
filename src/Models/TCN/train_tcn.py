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
    python3 src/Models/TCN/train_tcn.py --data-dir Data/Synced_Data --epochs 50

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

from Models.TCN.model import PoseTCN, compute_receptive_field, pose_loss
from Models.TCN.windowing import build_windows, compute_norm_stats, load_sessions, split_sessions


# --------------------------------------------------------------------------
# torch Dataset -- thin wrapper around the (already-verified) numpy arrays
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X, dpos, qrel, mean, std):
        self.X = X
        self.dpos = dpos.astype(np.float32)
        self.qrel = qrel.astype(np.float32)
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = (self.X[idx] - self.mean) / self.std          # (window, C)
        x = torch.from_numpy(x.astype(np.float32)).transpose(0, 1)  # (C, window)
        return x, torch.from_numpy(self.dpos[idx]), torch.from_numpy(self.qrel[idx])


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


# --------------------------------------------------------------------------
# trajectory reconstruction + evaluation plot
# --------------------------------------------------------------------------

def reconstruct_and_plot(model, session, window, mean, std, device, out_png, log=print):
    """Roll the model over one session using NON-overlapping windows
    (stride=window), chaining predicted deltas from the session's TRUE
    starting pose, and plot the reconstructed trajectory against GT."""
    X, dpos_true, qrel_true, starts = build_windows(session, window=window, stride=window)
    if len(X) == 0:
        log(f"  (session too short for one full window at window={window} -- skipping trajectory plot)")
        return None

    Xn = (X - mean) / std
    xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(device)  # (M, C, window)

    model.eval()
    with torch.no_grad():
        dpos_pred, qrel_pred = model(xb)
    dpos_pred = dpos_pred.cpu().numpy().astype(np.float64)
    qrel_pred = qrel_pred.cpu().numpy().astype(np.float64)

    p = session.gt_pos[starts[0]].copy()
    q = session.gt_rot[starts[0]]
    pred_pos = [p.copy()]
    checkpoint_rows = [starts[0]]
    for k in range(len(starts)):
        p = p + q.apply(dpos_pred[k])
        q = q * Rot.from_quat(qrel_pred[k][[1, 2, 3, 0]])  # wxyz -> xyzw for scipy
        pred_pos.append(p.copy())
        checkpoint_rows.append(starts[k] + window - 1)
    pred_pos = np.array(pred_pos)
    gt_pos = session.gt_pos[checkpoint_rows]

    rmse = float(np.sqrt(np.mean(np.sum((pred_pos - gt_pos) ** 2, axis=1))))
    final_err = float(np.linalg.norm(pred_pos[-1] - gt_pos[-1]))
    log(f"  trajectory RMSE (model, chained) = {rmse:.4f} m over {len(checkpoint_rows)} checkpoints, "
        f"final-point error = {final_err:.4f} m")

    # naive double-integration baseline over the SAME session, for comparison
    dbl_int_pos = double_integrate_baseline(session)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "o-", label="TCN (chained)", alpha=0.8)
    ax.plot(dbl_int_pos[:, 0], dbl_int_pos[:, 1], "-", label="Double integration", alpha=0.5)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Top-down trajectory")
    ax.axis("equal")
    ax.legend()

    ax = axes[1]
    ax.plot(gt_pos[:, 2], "o-", label="Ground truth", color="black")
    ax.plot(pred_pos[:, 2], "o-", label="TCN (chained)", alpha=0.8)
    ax.set_xlabel("checkpoint #"); ax.set_ylabel("Z (m)")
    ax.set_title("Height over time")
    ax.legend()

    fig.suptitle(f"{os.path.basename(session.path)} -- RMSE={rmse:.3f} m")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    log(f"  wrote {out_png}")
    return rmse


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

    train_sessions, val_sessions = split_sessions(sessions, val_fraction=args.val_fraction, seed=args.seed)
    print(f"  train sessions: {[os.path.basename(s.path) for s in train_sessions]}")
    print(f"  val sessions:   {[os.path.basename(s.path) for s in val_sessions]}")

    def build_all(sess_list):
        Xs, dps, qrs = [], [], []
        for s in sess_list:
            X, dpos, qrel, _ = build_windows(s, window=args.window, stride=args.stride)
            if len(X):
                Xs.append(X); dps.append(dpos); qrs.append(qrel)
        if not Xs:
            return (np.empty((0, args.window, sessions[0].feat.shape[1]), dtype=np.float32),
                    np.empty((0, 3)), np.empty((0, 4)))
        return np.concatenate(Xs), np.concatenate(dps), np.concatenate(qrs)

    X_train, dpos_train, qrel_train = build_all(train_sessions)
    X_val, dpos_val, qrel_val = build_all(val_sessions)
    print(f"  training windows: {len(X_train)}, validation windows: {len(X_val)}")

    if len(X_train) == 0:
        raise RuntimeError(
            f"No training windows produced (window={args.window} may be larger than the "
            f"available training data). Use more data, or lower --window / --stride."
        )

    mean, std = compute_norm_stats([X_train])

    train_ds = WindowDataset(X_train, dpos_train, qrel_train, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if len(X_val) > 0:
        val_ds = WindowDataset(X_val, dpos_val, qrel_val, mean, std)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        print("  NOTE: zero validation windows at this window size -- training will proceed "
              "without validation. This is expected with very little data; get more sessions "
              "or lower --window before trusting results.")

    model = PoseTCN(num_inputs=X_train.shape[-1], num_channels=channels,
                     kernel_size=args.kernel_size, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_path = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_pos, tr_rot = run_epoch(model, train_loader, device, args.rot_weight, optimizer=optimizer)
        history["train_loss"].append(tr_loss)

        if val_loader is not None:
            va_loss, va_pos, va_rot = run_epoch(model, val_loader, device, args.rot_weight, optimizer=None)
            history["val_loss"].append(va_loss)
            msg = (f"epoch {epoch:4d}/{args.epochs}  train_loss={tr_loss:.5f} "
                   f"(pos={tr_pos:.5f} rot={tr_rot:.5f})  "
                   f"val_loss={va_loss:.5f} (pos={va_pos:.5f} rot={va_rot:.5f})")
            if va_loss < best_val:
                best_val = va_loss
                torch.save({
                    "model_state": model.state_dict(),
                    "config": {
                        "num_inputs": X_train.shape[-1], "channels": channels,
                        "kernel_size": args.kernel_size, "dropout": args.dropout,
                        "window": args.window, "feature_names": sessions[0].feature_names,
                        "use_mag": not args.no_mag, "use_quat": not args.no_quat,
                    },
                    "norm_mean": mean, "norm_std": std,
                }, best_path)
                msg += "  * saved best"
        else:
            history["val_loss"].append(None)
            msg = f"epoch {epoch:4d}/{args.epochs}  train_loss={tr_loss:.5f} (pos={tr_pos:.5f} rot={tr_rot:.5f})"

        if epoch == 1 or epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs:
            print(msg)

    # if we never had validation data, save the final model instead of "best"
    if val_loader is None:
        torch.save({
            "model_state": model.state_dict(),
            "config": {
                "num_inputs": X_train.shape[-1], "channels": channels,
                "kernel_size": args.kernel_size, "dropout": args.dropout,
                "window": args.window, "feature_names": sessions[0].feature_names,
                "use_mag": not args.no_mag, "use_quat": not args.no_quat,
            },
            "norm_mean": mean, "norm_std": std,
        }, best_path)
    print(f"Saved checkpoint: {best_path}")

    # training curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="train")
    if val_loader is not None:
        ax.plot(history["val_loss"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    ax.set_title("Training curve")
    fig.tight_layout()
    curve_path = os.path.join(args.out_dir, "training_curve.png")
    fig.savefig(curve_path, dpi=130)
    plt.close(fig)
    print(f"Wrote {curve_path}")

    # trajectory reconstruction on a held-out session, for a real check against GT
    eval_session = val_sessions[0] if len(val_sessions) else train_sessions[0]
    traj_path = os.path.join(args.out_dir, "trajectory_eval.png")
    print(f"Reconstructing trajectory on {os.path.basename(eval_session.path)} ...")
    reconstruct_and_plot(model, eval_session, args.window, mean, std, device, traj_path)

    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
