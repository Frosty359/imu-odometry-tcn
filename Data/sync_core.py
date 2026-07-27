"""
sync_core.py
============
Core logic for time-syncing a Vicon ground-truth (GT) recording with ESP32
IMU playback data and merging them into one aligned CSV.

This module has no UI code in it — sync_merge_cli.py and sync_merge_gui.py
both import from here so the actual sync/merge logic only exists in one
place. See the module docstring in sync_merge_cli.py for the full method
write-up.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_gt(path, fps=100.0, gap_fill_limit=5, log=print):
    """Load a Vicon 'Global Angle (Quaternion)' export.

    Expected layout: 5 header lines, then columns
    Frame, Sub Frame, RX, RY, RZ, RW, TX, TY, TZ  (quat is XYZW, pos in mm).
    """
    gt = pd.read_csv(path, skiprows=5,
                      names=["Frame", "SubFrame", "RX", "RY", "RZ", "RW",
                             "TX", "TY", "TZ"])
    gt["t"] = gt["Frame"] / fps

    cols = ["RX", "RY", "RZ", "RW", "TX", "TY", "TZ"]
    n_missing = gt[cols].isna().any(axis=1).sum()
    if n_missing:
        log(f"[GT] filling {n_missing} occluded frame(s) "
            f"(gaps up to {gap_fill_limit} frames get interpolated)")
    gt[cols] = gt[cols].interpolate(limit=gap_fill_limit, limit_area="inside")

    n_dropped = gt[cols].isna().any(axis=1).sum()
    if n_dropped:
        log(f"[GT] WARNING: dropping {n_dropped} frame(s) with gaps too "
            f"long to safely interpolate")
    gt = gt.dropna(subset=cols).reset_index(drop=True)

    # re-normalize quaternions (interpolation doesn't preserve unit norm)
    q = gt[["RX", "RY", "RZ", "RW"]].to_numpy()
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    gt[["RX", "RY", "RZ", "RW"]] = q

    # mm -> m
    gt[["TX", "TY", "TZ"]] = gt[["TX", "TY", "TZ"]] / 1000.0
    return gt


def load_imu(path):
    imu = pd.read_csv(path)
    required = {"timestamp", "accel_x", "accel_y", "accel_z",
                "gyro_x", "gyro_y", "gyro_z",
                "quat_w", "quat_x", "quat_y", "quat_z"}
    missing = required - set(imu.columns)
    if missing:
        raise ValueError(f"IMU file is missing expected columns: {missing}")
    return imu


# --------------------------------------------------------------------------
# Motion-magnitude signals used for syncing
# --------------------------------------------------------------------------

def gt_angular_speed_deg_s(gt):
    """Angular speed (deg/s) between consecutive GT frames, at midpoint times."""
    rots = Rot.from_quat(gt[["RX", "RY", "RZ", "RW"]].to_numpy())
    t = gt["t"].to_numpy()
    dt = np.diff(t)
    rel = rots[:-1].inv() * rots[1:]
    omega = np.degrees(rel.magnitude()) / dt
    t_mid = (t[:-1] + t[1:]) / 2.0
    return t_mid, omega


def imu_gyro_speed_deg_s(imu):
    t = imu["timestamp"].to_numpy()
    omega = np.linalg.norm(imu[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(), axis=1)
    return t, omega


# --------------------------------------------------------------------------
# Cross-correlation offset estimation
# --------------------------------------------------------------------------

def _resample_uniform(t, x, dt):
    tt = np.arange(t.min(), t.max(), dt)
    xx = np.interp(tt, t, x)
    return tt, xx


def estimate_offset(t_gt, sig_gt, t_imu, sig_imu, dt=0.002, search_region_s=None):
    """Return (offset_seconds, quality) such that:  gt_time = imu_time + offset

    quality is the peak normalized cross-correlation coefficient (0-1),
    useful as a rough confidence check on the alignment.

    search_region_s: if set, only the first `search_region_s` seconds of
    EACH recording's own timeline are used for correlation (i.e. "only look
    near where I know the sync spike is"). Restricting the search this way
    guards against a long, repetitive motion later in the recording (e.g.
    periodic bumps on a cart) out-correlating the one-time sync spike and
    pulling the estimate to the wrong lag. Default None = use the whole
    recording, same as before.
    """
    if search_region_s is not None:
        m_gt = t_gt <= (t_gt.min() + search_region_s)
        m_imu = t_imu <= (t_imu.min() + search_region_s)
        t_gt, sig_gt = t_gt[m_gt], sig_gt[m_gt]
        t_imu, sig_imu = t_imu[m_imu], sig_imu[m_imu]

    tt_g, sg = _resample_uniform(t_gt, sig_gt, dt)
    tt_i, si = _resample_uniform(t_imu, sig_imu, dt)

    a = sg - sg.mean()
    b = si - si.mean()
    corr = correlate(a, b, mode="full")
    lags = correlation_lags(len(a), len(b), mode="full")

    peak_idx = int(np.argmax(corr))
    best_lag = lags[peak_idx]

    # sub-sample refinement: parabolic interpolation around the peak
    if 0 < peak_idx < len(corr) - 1:
        y0, y1, y2 = corr[peak_idx - 1], corr[peak_idx], corr[peak_idx + 1]
        denom = (y0 - 2 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    else:
        delta = 0.0

    offset = (best_lag + delta) * dt

    norm = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    quality = float(corr[peak_idx] / norm) if norm > 0 else 0.0
    return offset, quality


def offset_quality_at(t_gt, sig_gt, t_imu, sig_imu, offset, dt=0.002):
    """Normalized correlation quality (0-1) of the two signals at one
    SPECIFIC offset, rather than searching for the best one. Used to report
    a quality score for a manually-specified offset."""
    t0 = max(t_gt.min(), t_imu.min() + offset)
    t1 = min(t_gt.max(), t_imu.max() + offset)
    if t1 <= t0:
        return 0.0
    tt = np.arange(t0, t1, dt)
    sg = np.interp(tt, t_gt, sig_gt)
    si = np.interp(tt, t_imu + offset, sig_imu)
    a = sg - sg.mean()
    b = si - si.mean()
    denom = np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    return float(np.sum(a * b) / denom) if denom > 0 else 0.0


def drift_check(t_gt, sig_gt, t_imu, sig_imu, dt=0.002):
    """Estimate the offset independently on the first vs second half of the
    overlapping window, to flag possible clock drift between devices."""
    t0 = max(t_gt.min(), t_imu.min())
    t1 = min(t_gt.max(), t_imu.max())
    mid = (t0 + t1) / 2.0

    def _slice(t, sig, lo, hi):
        m = (t >= lo) & (t <= hi)
        return t[m], sig[m]

    tg1, sg1 = _slice(t_gt, sig_gt, t0, mid)
    ti1, si1 = _slice(t_imu, sig_imu, t0, mid)
    tg2, sg2 = _slice(t_gt, sig_gt, mid, t1)
    ti2, si2 = _slice(t_imu, sig_imu, mid, t1)

    try:
        off1, q1 = estimate_offset(tg1, sg1, ti1, si1, dt=dt)
        off2, q2 = estimate_offset(tg2, sg2, ti2, si2, dt=dt)
        return off1, q1, off2, q2
    except Exception:
        return None, None, None, None


# --------------------------------------------------------------------------
# Resampling onto a common grid
# --------------------------------------------------------------------------

def slerp_resample(t_src, quat_wxyz, t_new):
    """quat_wxyz: (N,4) array in w,x,y,z order. Returns (M,4) in w,x,y,z order."""
    xyzw = quat_wxyz[:, [1, 2, 3, 0]]
    rots = Rot.from_quat(xyzw)
    slerp = Slerp(t_src, rots)
    t_new_clamped = np.clip(t_new, t_src.min(), t_src.max())
    out_xyzw = slerp(t_new_clamped).as_quat()
    return out_xyzw[:, [3, 0, 1, 2]]


def build_merged(gt, imu, offset, fps=100.0):
    """Shift IMU onto GT's timeline by `offset`, then resample both onto the
    GT 100Hz grid, trimmed to the overlapping region."""
    imu = imu.copy()
    imu["t_aligned"] = imu["timestamp"] + offset

    t0 = max(gt["t"].min(), imu["t_aligned"].min())
    t1 = min(gt["t"].max(), imu["t_aligned"].max())
    if t1 <= t0:
        raise RuntimeError("No time overlap between GT and IMU after alignment "
                            "-- check the offset / input files.")

    n = int(np.floor((t1 - t0) * fps)) + 1
    t_common = t0 + np.arange(n) / fps

    out = pd.DataFrame({"time": t_common - t0})  # relative time, starts at 0

    # --- ground truth ---
    out["gt_pos_x"] = np.interp(t_common, gt["t"], gt["TX"])
    out["gt_pos_y"] = np.interp(t_common, gt["t"], gt["TY"])
    out["gt_pos_z"] = np.interp(t_common, gt["t"], gt["TZ"])
    gt_quat_wxyz = gt[["RW", "RX", "RY", "RZ"]].to_numpy()
    gt_q = slerp_resample(gt["t"].to_numpy(), gt_quat_wxyz, t_common)
    out["gt_quat_w"], out["gt_quat_x"], out["gt_quat_y"], out["gt_quat_z"] = (
        gt_q[:, 0], gt_q[:, 1], gt_q[:, 2], gt_q[:, 3])

    # --- imu ---
    t_i = imu["t_aligned"].to_numpy()
    for col, out_name in [
        ("accel_x", "imu_accel_x"), ("accel_y", "imu_accel_y"), ("accel_z", "imu_accel_z"),
        ("gyro_x", "imu_gyro_x"), ("gyro_y", "imu_gyro_y"), ("gyro_z", "imu_gyro_z"),
        ("mag_x", "imu_mag_x"), ("mag_y", "imu_mag_y"), ("mag_z", "imu_mag_z"),
        ("gyro_bias_x", "imu_gyro_bias_x"), ("gyro_bias_y", "imu_gyro_bias_y"), ("gyro_bias_z", "imu_gyro_bias_z"),
        ("accel_bias_x", "imu_accel_bias_x"), ("accel_bias_y", "imu_accel_bias_y"), ("accel_bias_z", "imu_accel_bias_z"),
        ("mag_bias_x", "imu_mag_bias_x"), ("mag_bias_y", "imu_mag_bias_y"), ("mag_bias_z", "imu_mag_bias_z"),
    ]:
        if col in imu.columns:
            out[out_name] = np.interp(t_common, t_i, imu[col].to_numpy())

    imu_quat_wxyz = imu[["quat_w", "quat_x", "quat_y", "quat_z"]].to_numpy()
    imu_q = slerp_resample(t_i, imu_quat_wxyz, t_common)
    out["imu_quat_w"], out["imu_quat_x"], out["imu_quat_y"], out["imu_quat_z"] = (
        imu_q[:, 0], imu_q[:, 1], imu_q[:, 2], imu_q[:, 3])

    return out


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def make_diagnostic_plot(t_gt, sig_gt, t_imu, sig_imu, offset, out_path, zoom_seconds=8.0):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))

    zoom_end = min(zoom_seconds, t_gt.max())
    m_gt = t_gt <= zoom_end
    ax = axes[0]
    ax.plot(t_gt[m_gt], sig_gt[m_gt], label="GT angular speed (deg/s)")
    ax.plot(t_imu + offset, sig_imu, label="IMU gyro mag, shifted (deg/s)", alpha=0.7)
    ax.set_xlim(0, zoom_end)
    ax.set_title(f"Sync region check (offset = {offset:.4f} s)")
    ax.set_xlabel("time (s, GT frame)")
    ax.legend()

    ax = axes[1]
    ax.plot(t_gt, sig_gt, label="GT angular speed (deg/s)")
    ax.plot(t_imu + offset, sig_imu, label="IMU gyro mag, shifted (deg/s)", alpha=0.7)
    ax.set_title("Full recording, after alignment")
    ax.set_xlabel("time (s, GT frame)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Orchestrator — used by both the CLI and the GUI
# --------------------------------------------------------------------------

def run_sync(gt_path, imu_path, out_csv, out_json, out_png,
             fps=100.0, xcorr_dt=0.002, search_region_s=None, manual_offset=None, log=print):
    """Run the full sync + merge pipeline and write the three output files.

    search_region_s: restrict offset detection to the first N seconds of
    each recording's own timeline (see estimate_offset docstring). Use this
    if a session's auto-detected offset looks visibly wrong on the
    diagnostic plot but you can see the sync spikes really do line up --
    that usually means a repetitive later motion out-correlated the sync
    spike over the full recording.

    manual_offset: skip auto-detection entirely and use this offset (in
    seconds) directly. Use this if you've read the correct value off a
    diagnostic plot by eye and just want to force it.

    Returns a dict summary (also written to out_json).
    """
    log(f"Loading GT:  {gt_path}")
    gt = load_gt(gt_path, fps=fps, log=log)
    log(f"Loading IMU: {imu_path}")
    imu = load_imu(imu_path)

    t_gt, sig_gt = gt_angular_speed_deg_s(gt)
    t_imu, sig_imu = imu_gyro_speed_deg_s(imu)

    if manual_offset is not None:
        offset = manual_offset
        quality = offset_quality_at(t_gt, sig_gt, t_imu, sig_imu, offset, dt=xcorr_dt)
        log(f"  using manually-specified offset = {offset:.4f} s (skipping auto-detection)")
        log(f"  quality at this offset = {quality:.3f}  (1.0 = perfect match)")
    else:
        log("Estimating time offset via cross-correlation..."
            + (f" (restricted to first {search_region_s}s of each recording)" if search_region_s else ""))
        offset, quality = estimate_offset(t_gt, sig_gt, t_imu, sig_imu, dt=xcorr_dt,
                                           search_region_s=search_region_s)
        log(f"  offset = {offset:.4f} s   (gt_time = imu_time + offset)")
    log(f"  correlation quality = {quality:.3f}  (1.0 = perfect match)")

    off1, q1, off2, q2 = drift_check(t_gt, sig_gt, t_imu, sig_imu, dt=xcorr_dt)
    drift_flag = False
    min_reliable_quality = 0.4
    if off1 is not None and off2 is not None:
        drift = abs(off2 - off1)
        both_reliable = (q1 is not None and q2 is not None
                          and q1 >= min_reliable_quality and q2 >= min_reliable_quality)
        drift_flag = bool(both_reliable and drift > (1.0 / fps))
        log(f"  drift check: first-half offset={off1:.4f}s (q={q1:.2f}), "
            f"second-half offset={off2:.4f}s (q={q2:.2f}), "
            f"difference={drift*1000:.1f} ms")
        if not both_reliable:
            log("    (one half had low correlation quality -- likely because "
                "that portion doesn't contain a strong, distinctive motion "
                "feature to lock onto, not necessarily real clock drift. "
                "Treat this drift estimate with caution.)")
        elif drift_flag:
            log("    <-- exceeds one frame period with good quality on both "
                "halves -- this looks like real clock drift, consider a "
                "linear (offset + rate) correction instead of a constant one.")

    if quality < 0.3:
        log("  WARNING: low correlation quality -- double check the sync "
            "spike is visible in both signals (see diagnostic plot) before "
            "trusting this offset.")

    merged = build_merged(gt, imu, offset, fps=fps)
    merged.to_csv(out_csv, index=False)
    log(f"Wrote {out_csv}  ({len(merged)} rows)")

    meta = {
        "gt_path": str(gt_path),
        "imu_path": str(imu_path),
        "fps": fps,
        "offset_seconds": offset,
        "offset_convention": "gt_time = imu_time + offset",
        "offset_source": "manual" if manual_offset is not None else "auto",
        "search_region_s": search_region_s,
        "correlation_quality": quality,
        "drift_check": {
            "first_half_offset_s": None if off1 is None else float(off1),
            "second_half_offset_s": None if off2 is None else float(off2),
            "first_half_quality": None if q1 is None else float(q1),
            "second_half_quality": None if q2 is None else float(q2),
            "difference_ms": None if off1 is None else float(abs(off2 - off1) * 1000),
            "flagged_as_real_drift": drift_flag,
        },
        "n_rows_merged": len(merged),
        "time_range_s": [float(merged["time"].min()), float(merged["time"].max())],
    }
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)
    log(f"Wrote {out_json}")

    zoom = search_region_s if search_region_s else 8.0
    make_diagnostic_plot(t_gt, sig_gt, t_imu, sig_imu, offset, out_png, zoom_seconds=zoom)
    log(f"Wrote {out_png}")

    return meta