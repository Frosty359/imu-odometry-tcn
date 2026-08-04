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
import re

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot
from scipy import signal

FEATURE_GROUPS = {
    "accel": ["imu_accel_x", "imu_accel_y", "imu_accel_z"],
    "gyro":  ["imu_gyro_x", "imu_gyro_y", "imu_gyro_z"],
    "mag":   ["imu_mag_x", "imu_mag_y", "imu_mag_z"],
    "quat":  ["imu_quat_w", "imu_quat_x", "imu_quat_y", "imu_quat_z"],
}
ACCEL_BIAS = ["imu_accel_bias_x", "imu_accel_bias_y", "imu_accel_bias_z"]
GYRO_BIAS = ["imu_gyro_bias_x", "imu_gyro_bias_y", "imu_gyro_bias_z"]
MAG_BIAS = ["imu_mag_bias_x", "imu_mag_bias_y", "imu_mag_bias_z"]

# The synced CSVs store imu_accel_* in g (bias-corrected |a| ~= 1.0 at rest,
# not ~9.81) and imu_gyro_* in deg/s (bias-corrected |gyro| reaches several
# hundred during swing phase, not O(1-10) rad/s). Verified empirically against
# synced_Walk_7.csv: stationary-ish accel norm ~1.0, peak gyro norm ~630.
# Everything downstream (train_tcn.py's double_integrate_baseline, which
# subtracts a literal 9.81 m/s^2, and its WindowDataset augmentation, whose
# accel_jitter/gyro_jitter docstrings are stated in m/s^2 and rad/s) already
# assumes SI units, so we convert once here at the source rather than
# special-casing every consumer.
G_MPS2 = 9.80665


def _gyro_integrate(gyro, dt):
    """Pure gyro integration from an arbitrary identity reference at row 0
    -- NOT tied to GT or to the IMU's own (yaw-unreliable) AHRS, self
    -contained in the sense that it only needs this session's own gyro
    stream, exactly like what's available in real deployment. r[t].apply(v)
    re-expresses a vector v (given in the body frame at row t) in the body
    frame at row 0. This is what train_tcn.py's rotation-correction head
    treats as its baseline, and what windowing uses to give every timestep's
    lin_accel a single common reference frame within a window (see
    build_windows). Runs once per session at load time (~0.5s per 9k
    samples) -- cheap relative to everything else, so it isn't optimized
    further, but it's cached on the Session rather than recomputed per call.
    """
    n = len(gyro)
    quats = np.empty((n, 4))
    quats[0] = [0.0, 0.0, 0.0, 1.0]
    cur = Rot.identity()
    for t in range(1, n):
        cur = cur * Rot.from_rotvec(gyro[t] * dt)
        quats[t] = cur.as_quat()
    return Rot.from_quat(quats)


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
        accel = accel * G_MPS2          # g -> m/s^2
        gyro = np.radians(gyro)         # deg/s -> rad/s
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
            self.imu_rot = rots
            
            # World gravity vector [0, 0, 1] rotated into body frame
            # g_body = R^-1 * g_world
            g_world = np.array([0.0, 0.0, 1.0])
            g_body = rots.inv().apply(g_world)  # Shape: (N, 3)
            
            feats.append(g_body.astype(np.float32))
            names += ["g_body_x", "g_body_y", "g_body_z"]

            # Gravity-compensated linear acceleration, still in the
            # (time-varying) body frame: accel is specific force, i.e.
            # gravity + true linear acceleration. g_body*G_MPS2 is gravity's
            # contribution, so subtracting it leaves (approximately) just the
            # motion-caused part -- the part that's actually informative
            # for dpos. Both terms are already in m/s^2 at this point.
            lin_accel = accel - g_body * G_MPS2
            feats.append(lin_accel.astype(np.float32))
            names += ["lin_accel_x", "lin_accel_y", "lin_accel_z"]
        else:
            self.imu_rot = None

        self.path = path
        self.feat = np.concatenate(feats, axis=1).astype(np.float32)  # (N, C)
        self.feature_names = names
        self.t = df["time"].to_numpy()
        self.gt_pos = df[["gt_pos_x", "gt_pos_y", "gt_pos_z"]].to_numpy().astype(np.float64)
        gt_quat_wxyz = df[["gt_quat_w", "gt_quat_x", "gt_quat_y", "gt_quat_z"]].to_numpy()
        self.gt_rot = Rot.from_quat(gt_quat_wxyz[:, [1, 2, 3, 0]])  # scipy wants xyzw
        # self.imu_rot: the onboard AHRS's own rotation estimate (e.g.
        # BNO055), as opposed to r_cum (our pure-gyro integration) or
        # gt_rot (ground truth). apply()/inv() convention matches gt_rot:
        # imu_rot.apply(v_body) == v in the onboard-AHRS-defined world
        # frame. Used by zupt_double_integration(). Set above; None if
        # use_quat=False or the file lacks quaternion columns.

        if np.isnan(self.feat).any():
            raise ValueError(f"{path}: NaNs in feature columns -- check the synced file")

        dt = float(np.median(np.diff(self.t)))
        self.r_cum = _gyro_integrate(gyro, dt)
        self.lin_accel_session = self.r_cum.apply(lin_accel) if use_quat and "lin_accel_x" in names else None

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


def window_feature_names(session):
    """session.feature_names describes session.feat's columns; build_windows
    appends 3 more (lin_accel_win0_*) when available, so this is what X's
    channels actually are. Use this for logging/printing, not
    session.feature_names, if you want an accurate channel count/list."""
    if session.lin_accel_session is not None:
        return session.feature_names + ["lin_accel_win0_x", "lin_accel_win0_y", "lin_accel_win0_z"]
    return list(session.feature_names)


def build_windows(session, window, stride):
    """Build (input, target) pairs for one session.

    Returns:
        X              (M, window, C)  float32 -- input IMU features. When
                       the session has lin_accel_* (use_quat=True), C is 3
                       larger than len(session.feature_names): the trailing
                       3 channels are lin_accel_win0_{x,y,z}, the
                       gravity-compensated body-frame acceleration
                       re-expressed in THIS WINDOW's own starting frame at
                       every timestep (via this window's own gyro stream --
                       self-contained, no GT). This hands the network a
                       signal that's already in one consistent frame across
                       the window, instead of making it discover "track my
                       own rotation since window-start and re-project" on
                       its own. See window_feature_names() for the matching
                       channel names.
        dpos_local     (M, 3)  float64 -- position delta in start-frame (target)
        q_rel          (M, 4)  float64 -- relative rotation, wxyz (target)
        starts         (M,)    int     -- GT row index of each window start
        vel_true       (M, 3)  float64 -- true velocity AT THE WINDOW END, in
                       the window-start frame (finite-differenced GT
                       position). Auxiliary target for the velocity head.
        q_rel_baseline (M, 4)  float64 -- GYRO-ONLY relative rotation
                       estimate, wxyz -- a self-contained (GT-free) physics
                       baseline. Empirically this alone already gets within
                       ~8% of the true rotation magnitude over a 1s/100-
                       sample window (checked against synced_Walk_7.csv), so
                       the rotation head predicts a small CORRECTION to this
                       rather than the raw rotation. There is deliberately
                       no equivalent dpos_baseline/vel_baseline here: the
                       same check for position found the double-integration
                       residual is already LARGER than the raw target by 10
                       samples (0.1s) in -- even using ground-truth
                       orientation -- so treating it as a correction target
                       would make position harder to learn, not easier. See
                       the note above WindowDataset in train_tcn.py.
    """
    n = len(session)
    if n <= window:
        empty_C = session.feat.shape[1] + (3 if session.lin_accel_session is not None else 0)
        return (np.empty((0, window, empty_C), dtype=np.float32),
                np.empty((0, 3)), np.empty((0, 4)), np.empty((0,), dtype=int),
                np.empty((0, 3)), np.empty((0, 4)))

    starts = np.arange(0, n - window, stride)
    dt = float(np.median(np.diff(session.t)))
    world_vel = np.gradient(session.gt_pos, dt, axis=0)

    M = len(starts)
    dpos_local = np.empty((M, 3))
    q_rel = np.empty((M, 4))
    vel_true = np.empty((M, 3))
    q_rel_baseline = np.empty((M, 4))
    has_lin_accel = session.lin_accel_session is not None
    lin_accel_win0 = np.empty((M, window, 3), dtype=np.float32) if has_lin_accel else None

    for k, s in enumerate(starts):
        e = s + window - 1
        q0 = session.gt_rot[s]
        q1 = session.gt_rot[e]
        dpos_local[k] = q0.inv().apply(session.gt_pos[e] - session.gt_pos[s])
        rel = q0.inv() * q1
        xyzw = rel.as_quat()
        q_rel[k] = xyzw[[3, 0, 1, 2]]  # store as wxyz for consistency with rest of pipeline

        vel_true[k] = q0.inv().apply(world_vel[e])

        r_s_inv = session.r_cum[s].inv()
        rel_baseline = r_s_inv * session.r_cum[e]
        q_rel_baseline[k] = rel_baseline.as_quat()[[3, 0, 1, 2]]

        if has_lin_accel:
            lin_accel_win0[k] = r_s_inv.apply(session.lin_accel_session[s:s + window])

    X = np.stack([session.feat[s:s + window] for s in starts]).astype(np.float32)
    if has_lin_accel:
        X = np.concatenate([X, lin_accel_win0], axis=2)

    return X, dpos_local, q_rel, starts, vel_true, q_rel_baseline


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
        self.r_cum = parent.r_cum[lo:hi]
        self.lin_accel_session = parent.lin_accel_session[lo:hi] if parent.lin_accel_session is not None else None
        self.imu_rot = parent.imu_rot[lo:hi] if parent.imu_rot is not None else None

    def __len__(self):
        return len(self.t)


def split_session_by_time(session, val_fraction=0.2):
    n = len(session)
    n_val = max(1, int(round(n * val_fraction)))
    n_train = n - n_val
    return SessionView(session, 0, n_train), SessionView(session, n_train, n)


def _infer_category(path):
    """Best-effort activity-type label from a filename like
    'synced_Drop 12.csv' -> 'Drop', 'synced_Walk_7.csv' -> 'Walk'. Used only
    to stratify train/val splits so every fold gets a proportional slice of
    every activity type, not just of the pooled total. If a filename
    doesn't match the '<name><sep><number>' pattern, it falls back to
    treating the whole stem as its own one-off category -- stratification
    then degrades gracefully to roughly the old unstratified behavior for
    those files rather than erroring."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r'^synced_', '', stem)
    m = re.match(r'^(.*?)[\s_]*\d+$', stem)
    return m.group(1).strip() if m else stem


def _stratified_folds(sessions, k_folds, seed):
    """Group session indices by inferred category, shuffle within each
    category, then round-robin each category's shuffled indices across
    k_folds buckets. A category with fewer sessions than k_folds simply
    leaves some folds without any of it (unavoidable -- there aren't
    enough sessions to go around), but every fold still gets as even a
    share as the category sizes allow, instead of leaving it to chance."""
    rng = np.random.RandomState(seed)
    groups = {}
    for i, s in enumerate(sessions):
        groups.setdefault(_infer_category(s.path), []).append(i)

    folds = [[] for _ in range(k_folds)]
    for idxs in groups.values():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        for f, chunk in enumerate(np.array_split(idxs, k_folds)):
            folds[f].extend(int(i) for i in chunk)
    return folds


def split_sessions(sessions, val_fraction=0.2, seed=0, stratify=True):
    """Returns (train_sessions, val_sessions).

    With >=2 sessions: holds out whole session(s) for validation -- the
    safest option, since it guarantees no overlapping window leaks between
    train and val. When stratify=True (default) and sessions span more
    than one inferred activity category (see _infer_category), the held
    -out sessions are drawn proportionally from every category instead of
    from a single unstratified pool -- otherwise an unlucky draw can hold
    out all-or-nothing of a minority category.
    With exactly 1 session: falls back to a contiguous time-based split
    (train = first portion, val = last portion) so at least the two halves
    don't share any windows either.
    """
    if len(sessions) >= 2:
        n_val = max(1, int(round(len(sessions) * val_fraction)))
        if stratify:
            rng = np.random.RandomState(seed)
            groups = {}
            for i, s in enumerate(sessions):
                groups.setdefault(_infer_category(s.path), []).append(i)
            val_idx = set()
            # proportional share per category, rounded, then top up/trim to hit n_val exactly
            quotas = {cat: max(1, round(len(idxs) * val_fraction)) for cat, idxs in groups.items()}
            for cat, idxs in groups.items():
                idxs = np.array(idxs)
                rng.shuffle(idxs)
                val_idx.update(int(i) for i in idxs[:quotas[cat]])
            val_idx = list(val_idx)
            rng.shuffle(val_idx)
            if len(val_idx) > n_val:
                val_idx = val_idx[:n_val]
            val_idx = set(val_idx)
        else:
            rng = np.random.RandomState(seed)
            order = rng.permutation(len(sessions))
            val_idx = set(order[:n_val].tolist())
        train_sessions = [s for i, s in enumerate(sessions) if i not in val_idx]
        val_sessions = [s for i, s in enumerate(sessions) if i in val_idx]
        return train_sessions, val_sessions
    else:
        train, val = split_session_by_time(sessions[0], val_fraction=val_fraction)
        return [train], [val]


def kfold_split_sessions(sessions, k_folds=5, seed=0, stratify=True):
    """
    Yields (fold_idx, train_sessions, val_sessions) for K folds, splitting
    at the whole-session level to prevent window leakage across folds.

    stratify=True (default): folds are balanced by inferred activity
    category (see _infer_category) rather than drawn from one pooled
    random shuffle. Matters most when categories are unevenly sized --
    e.g. 52 'Drop' sessions next to 10 'Still' ones -- where a plain random
    split can (and, checked against this repo's actual file list, did)
    leave a fold with only 1 session of a whole category. That makes that
    fold's val loss noisy almost by definition (one session's quirks swing
    the whole number) independent of how well the model is actually
    generalizing. Pass stratify=False to get the previous behavior back.
    """
    if len(sessions) < k_folds:
        raise ValueError(
            f"Cannot perform {k_folds}-fold CV with only {len(sessions)} sessions. "
            f"Set --k-folds <= {len(sessions)}."
        )

    if stratify:
        folds = _stratified_folds(sessions, k_folds, seed)
    else:
        rng = np.random.RandomState(seed)
        permuted_indices = rng.permutation(len(sessions))
        folds = [f.tolist() for f in np.array_split(permuted_indices, k_folds)]

    for fold_idx, val_indices in enumerate(folds):
        val_idx_set = set(val_indices)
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


def naive_integration_chained_trajectory(session, window):
    """Chain the naive double-integration baseline (the same dpos_baseline
    /q_rel_baseline build_windows() computes, at non-overlapping
    stride=window) into a full trajectory exactly the way train_tcn.py's
    reconstruct_and_plot() chains MODEL predictions. Self-contained: only
    uses this session's own gyro/accel (via session.r_cum/lin_accel_session),
    no ground truth involved except for the known starting pose, same as
    the model's own chaining. Returns (pred_pos, gt_pos, checkpoint_rows)
    or None if the session is too short for one window or lacks
    lin_accel_* (use_quat=True required).
    """
    n = len(session)
    if n <= window or session.lin_accel_session is None:
        return None
    dt = float(np.median(np.diff(session.t)))
    vel_session = np.cumsum(session.lin_accel_session * dt, axis=0)
    pos_session = np.cumsum(vel_session * dt, axis=0)

    starts = np.arange(0, n - window, window)  # non-overlapping, matches reconstruct_and_plot
    p = session.gt_pos[starts[0]].copy()
    q = session.gt_rot[starts[0]]
    pred_pos = [p.copy()]
    checkpoint_rows = [starts[0]]
    for s in starts:
        e = s + window - 1
        n_steps = e - s
        r_s_inv = session.r_cum[s].inv()
        dpos_b = r_s_inv.apply((pos_session[e] - pos_session[s]) - vel_session[s] * (n_steps * dt))
        qrel_b = session.r_cum[s].inv() * session.r_cum[e]
        p = p + q.apply(dpos_b)
        q = q * qrel_b
        pred_pos.append(p.copy())
        checkpoint_rows.append(e)

    return np.array(pred_pos), session.gt_pos[checkpoint_rows], checkpoint_rows


def naive_integration_chained_rmse(session, window):
    """RMSE-only convenience wrapper around naive_integration_chained_trajectory
    -- without this, a model's chained trajectory RMSE has no baseline to be
    judged against; "3.8m RMSE" means nothing on its own. Returns None if
    the session is too short/missing lin_accel_* (see
    naive_integration_chained_trajectory)."""
    result = naive_integration_chained_trajectory(session, window)
    if result is None:
        return None
    pred_pos, gt_pos, _ = result
    return float(np.sqrt(np.mean(np.sum((pred_pos - gt_pos) ** 2, axis=1))))


def zupt_double_integration(session, hp_cutoff_hz=0.1, hp_order=1,
                             stationary_accel_thresh=0.02, stationary_gyro_thresh_deg=3.0,
                             zupt_window=10, gravity=9.81, max_duration_s=60.0):
    """Re-implementation of a ZUPT (zero-velocity update) + high-pass
    -filtered double integration algorithm, adapted from a more advanced
    estimator than naive_integration_*: rotate accel to a world-ish frame
    using the onboard AHRS quaternion (imu_rot), remove gravity, zero-phase
    high-pass filter to strip slow drift, integrate to velocity while
    resetting to zero whenever accel+gyro both stay below threshold for
    zupt_window consecutive samples (the "it's not moving" detector), high
    -pass filter velocity too, then integrate to position. Defaults are the
    algorithm's real tuned constants (HP_FILTER_CUTOFF=0.1, HP_FILTER_ORDER=1,
    STATIONARY_ACCEL_THRESHOLD=0.02, STATIONARY_GYRO_THRESHOLD=3.0,
    ZUPT_WINDOW=10, GRAVITY=9.81), not guesses.

    max_duration_s=60 mirrors MAX_RECORD_DURATION: the original algorithm
    reinitializes vel=np.zeros(...)/pos=np.zeros(...) at the top of every
    call, and the real system never hands it more than 60s at once. So a
    92s session here is processed as two independent buffers (60s + 32s),
    each with its own fresh HP-filter/ZUPT/integration state, stitched
    together by carrying the ESTIMATED (not true) ending position of one
    buffer forward as the next buffer's starting point -- since that's
    what would actually happen in the field, with no GT to re-anchor to
    between recordings. Rotation is treated differently: the physical AHRS
    chip runs continuously regardless of how the host batches data for
    processing, so the frame alignment to GT happens ONCE at the true
    session start, not re-done per buffer. Pass max_duration_s=None to
    process the whole session as one unbroken buffer instead (e.g. to see
    how much the 60s cap itself costs).

    CAVEAT: zero-phase filtering (filtfilt) is non-causal -- fine for this
    offline comparison (matches how the original processes a completed
    buffer), not directly usable in a real-time streaming loop without a
    causal filter.

    Returns (pos, vel, stationary_mask) all length-N arrays aligned to the
    session, or None if imu_rot is unavailable (use_quat=False) or the
    session is too short to filter.
    """
    if session.imu_rot is None:
        return None
    n = len(session)
    min_len = max(20, zupt_window + 1)
    if n <= min_len:
        return None
    dt = float(np.median(np.diff(session.t)))

    idx = lambda *names: [session.feature_names.index(x) for x in names]
    accel_body = session.feat[:, idx("accel_x", "accel_y", "accel_z")].astype(np.float64)  # m/s^2, bias-corrected
    gyro = session.feat[:, idx("gyro_x", "gyro_y", "gyro_z")].astype(np.float64)  # rad/s, bias-corrected

    # Rotation alignment: once, at the true session start -- the physical
    # AHRS doesn't reset just because our (or the real system's) recording
    # buffer does. See docstring.
    r_align = session.gt_rot[0] * session.imu_rot[0].inv()
    aligned_rot = r_align * session.imu_rot
    acc_earth_full = aligned_rot.apply(accel_body)
    acc_earth_full[:, 2] -= gravity

    chunk_len = int(round(max_duration_s / dt)) if max_duration_s else n

    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    stationary = np.zeros(n, dtype=bool)
    cursor_pos = session.gt_pos[0].copy()  # only ever the TRUE position for the very first buffer

    lo = 0
    while lo < n:
        hi = min(lo + chunk_len, n)
        m = hi - lo
        if m <= min_len:
            # trailing remainder too short to filter/integrate meaningfully
            pos[lo:hi] = cursor_pos
            break

        acc_chunk = acc_earth_full[lo:hi].copy()
        gyro_chunk = gyro[lo:hi]

        try:
            sos = signal.butter(hp_order, hp_cutoff_hz / (0.5 / dt), 'highpass', output='sos')
            acc_chunk = signal.sosfiltfilt(sos, acc_chunk, axis=0)
            has_filter = True
        except ValueError:
            has_filter = False  # buffer too short relative to filter order/cutoff

        acc_mag = np.linalg.norm(acc_chunk, axis=1)
        gyro_mag = np.linalg.norm(gyro_chunk, axis=1)
        stat_chunk = (acc_mag < stationary_accel_thresh * gravity) & (gyro_mag < np.radians(stationary_gyro_thresh_deg))

        vel_chunk = np.zeros((m, 3))
        for i in range(1, m):
            vel_chunk[i] = vel_chunk[i - 1] + acc_chunk[i] * dt
            if i >= zupt_window and np.all(stat_chunk[i - zupt_window:i + 1]):
                vel_chunk[i] = 0.0
        if has_filter:
            vel_chunk = signal.sosfiltfilt(sos, vel_chunk, axis=0)

        pos_chunk = np.zeros((m, 3))
        for i in range(1, m):
            pos_chunk[i] = pos_chunk[i - 1] + vel_chunk[i] * dt
        pos_chunk = pos_chunk + cursor_pos  # carry forward the algorithm's OWN estimate, not GT

        pos[lo:hi] = pos_chunk
        vel[lo:hi] = vel_chunk
        stationary[lo:hi] = stat_chunk
        cursor_pos = pos_chunk[-1].copy()
        lo = hi

    return pos, vel, stationary


def zupt_chained_rmse(session, checkpoint_stride=100, max_duration_s=60.0):
    """RMSE of zupt_double_integration()'s trajectory against GT, sampled
    at every checkpoint_stride-th sample (so it's comparable to the model's
    and naive integration's chained RMSE, which both report error at
    window-spaced checkpoints rather than every single sample). Returns
    None if zupt_double_integration() can't run on this session."""
    result = zupt_double_integration(session, max_duration_s=max_duration_s)
    if result is None:
        return None
    pos, _, _ = result
    checkpoint_rows = np.arange(0, len(session), checkpoint_stride)
    return float(np.sqrt(np.mean(np.sum((pos[checkpoint_rows] - session.gt_pos[checkpoint_rows]) ** 2, axis=1))))


def naive_integration_baseline_report(session, window, stride):
    """Diagnostic only -- NOT used for training targets. Reports how a plain
    double integration of this session's accel (gravity-compensated,
    self-contained gyro-only rotation) compares to the true dpos, at the
    given window length. Confirms the dpos_baseline finding documented in
    build_windows()'s docstring, on whatever session/window you pass in, so
    you can sanity check it's not specific to one file before trusting it.
    Position/velocity residual are usually WORSE than the raw target itself
    (100%+) even at short horizons -- that's expected, not a bug; it's why
    this repo doesn't build a dpos correction target the way it does for
    rotation. Returns a dict of the summary numbers (also printed).
    """
    n = len(session)
    if n <= window:
        print("  (session too short for this window -- skipping baseline report)")
        return None

    dt = float(np.median(np.diff(session.t)))
    lin_accel_session = session.lin_accel_session
    if lin_accel_session is None:
        print("  (session has no lin_accel_* -- load with use_quat=True to get this report)")
        return None

    vel_session = np.cumsum(lin_accel_session * dt, axis=0)
    pos_session = np.cumsum(vel_session * dt, axis=0)
    world_vel = np.gradient(session.gt_pos, dt, axis=0)

    starts = np.arange(0, n - window, stride)
    dpos_err, dpos_raw, vel_err, vel_raw = [], [], [], []
    for s in starts:
        e = s + window - 1
        n_steps = e - s
        q0 = session.gt_rot[s]
        r_s_inv = session.r_cum[s].inv()

        dpos_true = q0.inv().apply(session.gt_pos[e] - session.gt_pos[s])
        dpos_baseline = r_s_inv.apply((pos_session[e] - pos_session[s]) - vel_session[s] * (n_steps * dt))
        dpos_err.append(np.linalg.norm(dpos_true - dpos_baseline))
        dpos_raw.append(np.linalg.norm(dpos_true))

        vel_true = q0.inv().apply(world_vel[e])
        vel_baseline = r_s_inv.apply(vel_session[e] - vel_session[s])
        vel_err.append(np.linalg.norm(vel_true - vel_baseline))
        vel_raw.append(np.linalg.norm(vel_true))

    dpos_err, dpos_raw = np.array(dpos_err), np.array(dpos_raw)
    vel_err, vel_raw = np.array(vel_err), np.array(vel_raw)
    result = {
        "dpos_raw_mean": float(dpos_raw.mean()), "dpos_resid_mean": float(dpos_err.mean()),
        "vel_raw_mean": float(vel_raw.mean()), "vel_resid_mean": float(vel_err.mean()),
    }
    print(f"  naive double-integration baseline @ window={window} ({window*dt:.2f}s), {os.path.basename(session.path)}:")
    print(f"    position: raw |dpos|={result['dpos_raw_mean']:.4f} m  vs  baseline residual={result['dpos_resid_mean']:.4f} m "
          f"({100*result['dpos_resid_mean']/result['dpos_raw_mean']:.0f}% of raw)")
    print(f"    velocity: raw |vel|={result['vel_raw_mean']:.4f} m/s vs  baseline residual={result['vel_resid_mean']:.4f} m/s "
          f"({100*result['vel_resid_mean']/result['vel_raw_mean']:.0f}% of raw)")
    return result