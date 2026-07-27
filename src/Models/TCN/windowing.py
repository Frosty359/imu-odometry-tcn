"""
windowing.py
============
Torch-free data pipeline: loads synced session CSVs (the format produced by
sync_core.py), builds sliding-window (input, target) pairs, and provides
trajectory reconstruction for evaluation. Kept separate from any PyTorch
code so it can be tested/used independently.

TARGET FORMULATION (important -- see note in train_tcn.py docstring):
For a window spanning GT samples [i, j] (j = i + window - 1), the targets
are NOT the absolute position/orientation at j. They are the position and
orientation CHANGE over the window, expressed in the body frame at the
START of the window (using the ground-truth orientation at i to define that
frame):

    dpos_local = R(q_i)^-1 @ (p_j - p_i)
    q_rel      = q_i^-1 * q_j        (so that q_j = q_i * q_rel)

This is necessary because absolute position isn't recoverable from an
isolated window of IMU data -- only the change over that window is. See
train_tcn.py for the full explanation.
"""

import glob
import os

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

FEATURE_GROUPS = {
    "accel": ["imu_accel_x", "imu_accel_y", "imu_accel_z"],
    "gyro":  ["imu_gyro_x", "imu_gyro_y", "imu_gyro_z"],
    "mag":   ["imu_mag_x", "imu_mag_y", "imu_mag_z"],
    "quat":  ["imu_quat_w", "imu_quat_x", "imu_quat_y", "imu_quat_z"],
}
ACCEL_BIAS = ["imu_accel_bias_x", "imu_accel_bias_y", "imu_accel_bias_z"]
GYRO_BIAS = ["imu_gyro_bias_x", "imu_gyro_bias_y", "imu_gyro_bias_z"]
MAG_BIAS = ["imu_mag_bias_x", "imu_mag_bias_y", "imu_mag_bias_z"]


class Session:
    """One synced recording: bias-corrected IMU features + GT pose arrays."""

    def __init__(self, path, use_mag=True, use_quat=True):
        df = pd.read_csv(path)
        required = {"time", "gt_pos_x", "gt_pos_y", "gt_pos_z",
                    "gt_quat_w", "gt_quat_x", "gt_quat_y", "gt_quat_z"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")

        accel = df[FEATURE_GROUPS["accel"]].to_numpy() - df[ACCEL_BIAS].to_numpy()
        gyro = df[FEATURE_GROUPS["gyro"]].to_numpy() - df[GYRO_BIAS].to_numpy()
        feats = [accel, gyro]
        names = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]

        if use_mag:
            if all(c in df.columns for c in FEATURE_GROUPS["mag"]):
                mag = df[FEATURE_GROUPS["mag"]].to_numpy() - df[MAG_BIAS].to_numpy()
                feats.append(mag)
                names += ["mag_x", "mag_y", "mag_z"]
            else:
                use_mag = False  # file doesn't have it; silently skip

        if use_quat and all(c in df.columns for c in FEATURE_GROUPS["quat"]):
            quat_wxyz = df[FEATURE_GROUPS["quat"]].to_numpy()
            
            # Convert to scipy Rotation (xyzw order)
            rots = Rot.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
            
            # World gravity vector [0, 0, 1] rotated into body frame
            # g_body = R^-1 * g_world
            g_world = np.array([0.0, 0.0, 1.0])
            g_body = rots.inv().apply(g_world)  # Shape: (N, 3)
            
            feats.append(g_body.astype(np.float32))
            names += ["g_body_x", "g_body_y", "g_body_z"]

        self.path = path
        self.feat = np.concatenate(feats, axis=1).astype(np.float32)  # (N, C)
        self.feature_names = names
        self.t = df["time"].to_numpy()
        self.gt_pos = df[["gt_pos_x", "gt_pos_y", "gt_pos_z"]].to_numpy().astype(np.float64)
        gt_quat_wxyz = df[["gt_quat_w", "gt_quat_x", "gt_quat_y", "gt_quat_z"]].to_numpy()
        self.gt_rot = Rot.from_quat(gt_quat_wxyz[:, [1, 2, 3, 0]])  # scipy wants xyzw

        if np.isnan(self.feat).any():
            raise ValueError(f"{path}: NaNs in feature columns -- check the synced file")

    def __len__(self):
        return len(self.t)


def load_sessions(data_dir, pattern="synced_*.csv", use_mag=True, use_quat=True):
    paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} in {data_dir}")
    
    sessions = []
    expected_features = None
    
    for p in paths:
        sess = Session(p, use_mag=use_mag, use_quat=use_quat)
        
        # Enforce that every file has the exact same feature configuration
        if expected_features is None:
            expected_features = sess.feature_names
        elif sess.feature_names != expected_features:
            raise ValueError(
                f"\n[Feature Mismatch Error]\n"
                f"File: {p}\n"
                f"Expected features ({len(expected_features)}): {expected_features}\n"
                f"Found features ({len(sess.feature_names)}): {sess.feature_names}\n"
                f"Check if this file is missing magnetometer (mag) or quaternion (quat) columns!"
            )
            
        sessions.append(sess)
        
    return sessions


def build_windows(session, window, stride):
    """Build (input, target) pairs for one session.

    Returns:
        X          (M, window, C)  float32 -- raw (unnormalized) IMU features
        dpos_local (M, 3)          float64 -- position delta in start-frame
        q_rel      (M, 4)          float64 -- relative rotation, wxyz order
        starts     (M,)            int     -- GT row index of each window start
    """
    n = len(session)
    if n <= window:
        return (np.empty((0, window, session.feat.shape[1]), dtype=np.float32),
                np.empty((0, 3)), np.empty((0, 4)), np.empty((0,), dtype=int))

    starts = np.arange(0, n - window, stride)
    X = np.stack([session.feat[s:s + window] for s in starts])

    dpos_local = np.empty((len(starts), 3))
    q_rel = np.empty((len(starts), 4))
    for k, s in enumerate(starts):
        e = s + window - 1
        q0 = session.gt_rot[s]
        q1 = session.gt_rot[e]
        dpos_local[k] = q0.inv().apply(session.gt_pos[e] - session.gt_pos[s])
        rel = q0.inv() * q1
        xyzw = rel.as_quat()
        q_rel[k] = xyzw[[3, 0, 1, 2]]  # store as wxyz for consistency with rest of pipeline

    return X.astype(np.float32), dpos_local, q_rel, starts


class SessionView:
    """A contiguous row-slice of a Session, exposing the same attributes
    build_windows() needs. Used to split one session into a train part and
    a val part by time without creating windows that straddle the cut."""

    def __init__(self, parent, lo, hi):
        self.path = f"{parent.path}[{lo}:{hi}]"
        self.feat = parent.feat[lo:hi]
        self.t = parent.t[lo:hi]
        self.gt_pos = parent.gt_pos[lo:hi]
        self.gt_rot = parent.gt_rot[lo:hi]
        self.feature_names = parent.feature_names

    def __len__(self):
        return len(self.t)


def split_session_by_time(session, val_fraction=0.2):
    n = len(session)
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val
    return SessionView(session, 0, n_train), SessionView(session, n_train, n)


def split_sessions(sessions, val_fraction=0.2, seed=0):
    """Returns (train_sessions, val_sessions).

    With >=2 sessions: holds out whole session(s) for validation -- the
    safest option, since it guarantees no overlapping window leaks between
    train and val.
    With exactly 1 session: falls back to a contiguous time-based split
    (train = first portion, val = last portion) so at least the two halves
    don't share any windows either.
    """
    if len(sessions) >= 2:
        rng = np.random.RandomState(seed)
        order = rng.permutation(len(sessions))
        n_val = max(1, int(round(len(sessions) * val_fraction)))
        val_idx = set(order[:n_val].tolist())
        train_sessions = [s for i, s in enumerate(sessions) if i not in val_idx]
        val_sessions = [s for i, s in enumerate(sessions) if i in val_idx]
        return train_sessions, val_sessions
    else:
        train, val = split_session_by_time(sessions[0], val_fraction=val_fraction)
        return [train], [val]


def kfold_split_sessions(sessions, k_folds=5, seed=0):
    """
    Yields (train_sessions, val_sessions) for K folds, splitting at the
    whole-session level to prevent window leakage across folds.
    """
    if len(sessions) < k_folds:
        raise ValueError(
            f"Cannot perform {k_folds}-fold CV with only {len(sessions)} sessions. "
            f"Set --k-folds <= {len(sessions)}."
        )

    rng = np.random.RandomState(seed)
    permuted_indices = rng.permutation(len(sessions))
    folds = np.array_split(permuted_indices, k_folds)

    for fold_idx, val_indices_arr in enumerate(folds):
        val_idx_set = set(val_indices_arr)
        train_sessions = [s for i, s in enumerate(sessions) if i not in val_idx_set]
        val_sessions = [s for i, s in enumerate(sessions) if i in val_idx_set]
        yield fold_idx + 1, train_sessions, val_sessions

def compute_norm_stats(X_list):
    """Per-channel mean/std computed over a list of (M,window,C) arrays (train sessions only)."""
    all_flat = np.concatenate([X.reshape(-1, X.shape[-1]) for X in X_list if len(X)], axis=0)
    mean = all_flat.mean(axis=0)
    std = all_flat.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)
