#!/usr/bin/env python3
"""
train_hybrid_tcn.py
====================
Trains a POSITION-ONLY hybrid TCN. Unlike train_tcn.py's PoseTCN (which
predicts both position and rotation change), this model predicts position
change only -- rotation comes directly from the IMU's onboard fused
quaternion at inference time, since testing showed that already outperforms
a from-scratch learned rotation head. Gyroscope and the onboard quaternion
are still fed in as INPUT features (they help the network reason about
motion), they just aren't prediction targets anymore.

WHY THE TRAINING TARGET'S REFERENCE FRAME CHANGED
---------------------------------------------------
train_tcn.py's position target (dpos_local) is the position change over a
window, expressed in the body frame defined by GT ORIENTATION at the
window's start. That's the right choice when a model is also learning to
predict rotation (chaining GT-frame targets with GT-frame rotation deltas is
self-consistent).

This model has no learned rotation at all -- at inference the only
orientation available is the ONBOARD quaternion. If we still trained the
position target in the GT frame, there'd be a train/inference mismatch:
every window's target would be defined in a frame slightly different from
the one actually used to un-rotate the prediction back to world coordinates
at inference time, and that gap would leak straight into position error.

So this script builds windows with frame_source="imu" (see windowing.py):
the position target is expressed in the body frame defined by the ONBOARD
quaternion at the window's start -- exactly the frame that's actually
available when this model runs live. The displacement itself is still 100%
ground truth; only the frame it's expressed in changed.

ZERO-VELOCITY UPDATE (ZUPT)
----------------------------
At reconstruction/evaluation time, each window's raw accel/gyro is run
through zupt.is_stationary_window() BEFORE the predicted delta is
accumulated. Windows flagged stationary get their predicted delta zeroed via
zupt.apply_zupt(), rather than trusting whatever small nonzero value the
network guessed. This directly targets the "slow phantom drift while
sitting still" failure mode. A no-ZUPT comparison plot is generated
alongside the normal one so you can see its effect directly.

USAGE
-----
    python3 src/Models/Hybrid_TCN/train_hybrid_tcn.py --data-dir ./synced_sessions --epochs 50 --window 30 --dropout 0.4 --stride 10 --kernel-size 5 --channels 16,16,32,32
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import PositionTCN, compute_receptive_field, position_loss
from windowing import build_windows, compute_norm_stats, load_sessions, split_sessions
from zupt import (DEFAULT_ACCEL_MAG_BAND, DEFAULT_ACCEL_STD_THRESH, DEFAULT_GYRO_MAG_THRESH,
                   apply_zupt, is_stationary_window)


# --------------------------------------------------------------------------
# torch Dataset
# --------------------------------------------------------------------------

class WindowDataset(Dataset):
    def __init__(self, X, dpos, mean, std):
        self.X = X
        self.dpos = dpos.astype(np.float32)
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = (self.X[idx] - self.mean) / self.std
        x = torch.from_numpy(x.astype(np.float32)).transpose(0, 1)  # (C, window)
        return x, torch.from_numpy(self.dpos[idx])


def run_epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, dpos in loader:
            x, dpos = x.to(device), dpos.to(device)
            if train:
                optimizer.zero_grad()
            dpos_pred = model(x)
            loss, _ = position_loss(dpos_pred, dpos)
            if train:
                loss.backward()
                optimizer.step()
            bs = x.size(0)
            total += loss.item() * bs
            n += bs
    if n == 0:
        return None
    return total / n


# --------------------------------------------------------------------------
# trajectory reconstruction + evaluation plot
# --------------------------------------------------------------------------

def reconstruct_and_plot(model, session, window, mean, std, device, out_png,
                          use_zupt=True, zupt_kwargs=None, log=print):
    """Roll the model over one session using non-overlapping windows,
    chaining predicted position deltas via the ONBOARD quaternion (there's
    no learned rotation to chain with instead), with optional ZUPT clamping."""
    zupt_kwargs = zupt_kwargs or {}
    X, dpos_true, _, starts = build_windows(session, window=window, stride=window, frame_source="imu")
    if len(X) == 0:
        log(f"  (session too short for one full window at window={window} -- skipping trajectory plot)")
        return None

    Xn = (X - mean) / std
    xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(device)  # (M, C, window)

    model.eval()
    with torch.no_grad():
        dpos_pred = model(xb)
    dpos_pred = dpos_pred.cpu().numpy().astype(np.float64)

    accel_idx = [session.feature_names.index(c) for c in ("accel_x", "accel_y", "accel_z")]
    gyro_idx = [session.feature_names.index(c) for c in ("gyro_x", "gyro_y", "gyro_z")]

    n_clamped = 0
    if use_zupt:
        for k, s in enumerate(starts):
            accel_w = session.feat[s:s + window, accel_idx]
            gyro_w = session.feat[s:s + window, gyro_idx]
            still = is_stationary_window(accel_w, gyro_w, **zupt_kwargs)
            n_clamped += int(still)
            dpos_pred[k] = apply_zupt(dpos_pred[k], still)
        log(f"  ZUPT clamped {n_clamped}/{len(starts)} windows ({100 * n_clamped / len(starts):.1f}%)")

    p = session.gt_pos[starts[0]].copy()
    checkpoint_pos = [p.copy()]
    checkpoint_rows = [starts[0]]
    for k in range(len(starts)):
        q_frame = session.imu_rot[starts[k]]  # onboard quaternion at THIS window's start
        p = p + q_frame.apply(dpos_pred[k])
        checkpoint_pos.append(p.copy())
        checkpoint_rows.append(starts[k] + window - 1)
    checkpoint_pos = np.array(checkpoint_pos)
    gt_pos = session.gt_pos[checkpoint_rows]

    rmse = float(np.sqrt(np.mean(np.sum((checkpoint_pos - gt_pos) ** 2, axis=1))))
    final_err = float(np.linalg.norm(checkpoint_pos[-1] - gt_pos[-1]))
    log(f"  trajectory RMSE (hybrid, chained) = {rmse:.4f} m over {len(checkpoint_rows)} checkpoints, "
        f"final-point error = {final_err:.4f} m")

    # diagnostic: how good is the onboard quaternion vs GT over this session? This is
    # what the "get rotation from the onboard quat instead of learning it" bet relies on.
    angle_err_deg = np.degrees((session.gt_rot.inv() * session.imu_rot).magnitude())
    log(f"  onboard-vs-GT orientation error over this session: "
        f"mean={angle_err_deg.mean():.2f} deg, max={angle_err_deg.max():.2f} deg")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "o-", label="Ground truth", color="black")
    ax.plot(checkpoint_pos[:, 0], checkpoint_pos[:, 1], "o-", label="Hybrid TCN (chained)", alpha=0.8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title("Top-down trajectory")
    ax.axis("equal")
    ax.legend()

    ax = axes[1]
    ax.plot(gt_pos[:, 2], "o-", label="Ground truth", color="black")
    ax.plot(checkpoint_pos[:, 2], "o-", label="Hybrid TCN (chained)", alpha=0.8)
    ax.set_xlabel("checkpoint #"); ax.set_ylabel("Z (m)")
    ax.set_title("Height over time")
    ax.legend()

    fig.suptitle(f"{os.path.basename(session.path)} -- RMSE={rmse:.3f} m"
                 f"{' (ZUPT on)' if use_zupt else ' (ZUPT off)'}")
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
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--pattern", default="synced_*.csv")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", default="32,32,64,64,64")
    ap.add_argument("--kernel-size", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--no-mag", action="store_true")
    ap.add_argument("--no-quat", action="store_true",
                     help="exclude the onboard quaternion from INPUT features (rotation is never "
                          "a prediction target in this script regardless of this flag)")
    ap.add_argument("--no-zupt", action="store_true", help="disable ZUPT clamping during evaluation")
    ap.add_argument("--zupt-accel-band", type=float, nargs=2, default=list(DEFAULT_ACCEL_MAG_BAND))
    ap.add_argument("--zupt-accel-std", type=float, default=DEFAULT_ACCEL_STD_THRESH)
    ap.add_argument("--zupt-gyro-thresh", type=float, default=DEFAULT_GYRO_MAG_THRESH)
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
        print(f"  WARNING: receptive field ({rf}) < window ({args.window}) -- part of every window "
              f"is never seen by the model. Add --channels levels, raise --kernel-size, or lower --window.")

    zupt_kwargs = dict(accel_mag_band=tuple(args.zupt_accel_band),
                        accel_std_thresh=args.zupt_accel_std,
                        gyro_mag_thresh=args.zupt_gyro_thresh)

    print(f"Loading sessions from Data/Synced_Data ...")
    sessions = load_sessions("Data/Synced_Data", pattern=args.pattern,
                              use_mag=not args.no_mag, use_quat=not args.no_quat)
    print(f"  found {len(sessions)} session(s): {[os.path.basename(s.path) for s in sessions]}")
    print(f"  input features ({len(sessions[0].feature_names)}): {sessions[0].feature_names}")

    missing_imu_rot = [os.path.basename(s.path) for s in sessions if s.imu_rot is None]
    if missing_imu_rot:
        raise RuntimeError(f"These sessions have no onboard quaternion (imu_quat_*) columns, "
                            f"required for this script: {missing_imu_rot}")

    train_sessions, val_sessions = split_sessions(sessions, val_fraction=args.val_fraction, seed=args.seed)
    print(f"  train sessions: {[os.path.basename(s.path) for s in train_sessions]}")
    print(f"  val sessions:   {[os.path.basename(s.path) for s in val_sessions]}")

    def build_all(sess_list):
        Xs, dps = [], []
        for s in sess_list:
            X, dpos, _, _ = build_windows(s, window=args.window, stride=args.stride, frame_source="imu")
            if len(X):
                Xs.append(X); dps.append(dpos)
        if not Xs:
            return (np.empty((0, args.window, sessions[0].feat.shape[1]), dtype=np.float32),
                    np.empty((0, 3)))
        return np.concatenate(Xs), np.concatenate(dps)

    X_train, dpos_train = build_all(train_sessions)
    X_val, dpos_val = build_all(val_sessions)
    print(f"  training windows: {len(X_train)}, validation windows: {len(X_val)}")

    if len(X_train) == 0:
        raise RuntimeError(f"No training windows produced (window={args.window} may be too large "
                            f"for the available data). Use more data, or lower --window/--stride.")

    mean, std = compute_norm_stats([X_train])

    train_ds = WindowDataset(X_train, dpos_train, mean, std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    val_loader = None
    if len(X_val) > 0:
        val_ds = WindowDataset(X_val, dpos_val, mean, std)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        print("  NOTE: zero validation windows at this window size -- training without validation.")

    model = PositionTCN(num_inputs=X_train.shape[-1], num_channels=channels,
                         kernel_size=args.kernel_size, dropout=args.dropout).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def make_ckpt():
        return {
            "model_state": model.state_dict(),
            "config": {
                "model_type": "position_only",  # lets downstream code (visualizer) tell this
                "frame_source": "imu",          # apart from the original PoseTCN checkpoint format
                "num_inputs": X_train.shape[-1], "channels": channels,
                "kernel_size": args.kernel_size, "dropout": args.dropout,
                "window": args.window, "feature_names": sessions[0].feature_names,
                "use_mag": not args.no_mag, "use_quat": not args.no_quat,
                "zupt": zupt_kwargs,
            },
            "norm_mean": mean, "norm_std": std,
        }

    history = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_path = os.path.join(args.out_dir, "best_model.pt")

    for epoch in range(1, args.epochs + 1):
        tr_loss = run_epoch(model, train_loader, device, optimizer=optimizer)
        history["train_loss"].append(tr_loss)

        if val_loader is not None:
            va_loss = run_epoch(model, val_loader, device, optimizer=None)
            history["val_loss"].append(va_loss)
            msg = f"epoch {epoch:4d}/{args.epochs}  train_loss={tr_loss:.5f}  val_loss={va_loss:.5f}"
            if va_loss < best_val:
                best_val = va_loss
                torch.save(make_ckpt(), best_path)
                msg += "  * saved best"
        else:
            history["val_loss"].append(None)
            msg = f"epoch {epoch:4d}/{args.epochs}  train_loss={tr_loss:.5f}"

        if epoch == 1 or epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs:
            print(msg)

    if val_loader is None:
        torch.save(make_ckpt(), best_path)
    print(f"Saved checkpoint: {best_path}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="train")
    if val_loader is not None:
        ax.plot(history["val_loss"], label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("position MSE loss"); ax.legend()
    ax.set_title("Training curve (hybrid, position-only)")
    fig.tight_layout()
    curve_path = os.path.join(args.out_dir, "training_curve.png")
    fig.savefig(curve_path, dpi=130)
    plt.close(fig)
    print(f"Wrote {curve_path}")

    eval_session = val_sessions[0] if len(val_sessions) else train_sessions[0]
    print(f"Reconstructing trajectory on {os.path.basename(eval_session.path)} ...")
    traj_path = os.path.join(args.out_dir, "trajectory_eval.png")
    reconstruct_and_plot(model, eval_session, args.window, mean, std, device, traj_path,
                          use_zupt=not args.no_zupt, zupt_kwargs=zupt_kwargs)

    if not args.no_zupt:
        # cheap, directly useful: shows ZUPT's effect side by side rather than taking it on faith
        traj_path_nozupt = os.path.join(args.out_dir, "trajectory_eval_no_zupt.png")
        print("Reconstructing the same session WITHOUT ZUPT, for comparison ...")
        reconstruct_and_plot(model, eval_session, args.window, mean, std, device, traj_path_nozupt,
                              use_zupt=False)

    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
