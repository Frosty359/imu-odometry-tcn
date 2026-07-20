"""
zupt.py
=======
Zero-velocity update (ZUPT) detection: identifies windows where the device
is genuinely stationary (not translating), so a position-estimation model's
predicted displacement can be clamped to zero for that window instead of
trusted. This is the classical fix for "slow phantom drift while sitting
still," which affects any dead-reckoning approach (learned or classical) that
never sees an explicit zero-motion signal.

IMPORTANT -- freefall vs. stillness:
A naive "low accelerometer variance" detector (the common approach for
foot-mounted pedestrian IMUs) is NOT safe here, because a device in freefall
ALSO produces low-variance accelerometer readings -- constant and near-zero,
since there's no reaction force. Stillness and freefall look identical under
a variance-only test. This module additionally checks the MEAN MAGNITUDE of
the accelerometer reading: true stillness reads ~1g (gravity's reaction
force), freefall reads ~0g. That distinction is what keeps this from
clamping out the exact motion (a drop) this project cares about most.

Units: accel is expected in the same units used throughout this pipeline
(g's, ~1.0 magnitude at rest -- matching sync_core.py / windowing.py's
convention, NOT m/s^2). gyro is expected in deg/s. Both bias-corrected
already (same convention as windowing.py's Session.feat).
"""

import numpy as np

# Defaults are a starting point, NOT calibrated to your specific hardware's
# noise floor. Tune against a real stationary recording and a real drop
# recording side by side before trusting this live -- see diagnose() below.
DEFAULT_ACCEL_MAG_BAND = (0.9, 1.1)   # g's; excludes freefall (~0g) and impacts/high-g (>1.1g)
DEFAULT_ACCEL_STD_THRESH = 0.06       # g's; rules out vibration/motion that happens to average ~1g
DEFAULT_GYRO_MAG_THRESH = 8.0         # deg/s; rules out in-place rotation


def is_stationary_window(accel_window, gyro_window,
                          accel_mag_band=DEFAULT_ACCEL_MAG_BAND,
                          accel_std_thresh=DEFAULT_ACCEL_STD_THRESH,
                          gyro_mag_thresh=DEFAULT_GYRO_MAG_THRESH):
    """
    accel_window: (T,3) bias-corrected accelerometer readings, in g's
    gyro_window:  (T,3) bias-corrected gyro readings, in deg/s

    Returns True if this window looks like genuine stillness:
      - mean accel magnitude within accel_mag_band of 1g
      - accel magnitude standard deviation below accel_std_thresh
      - mean gyro magnitude below gyro_mag_thresh (in-place rotation can
        still induce real centripetal/tangential acceleration at the sensor
        and isn't "not moving", so this is checked even though gyro isn't
        part of the accel-based freefall/stillness distinction itself)
    """
    accel_window = np.asarray(accel_window, dtype=np.float64)
    gyro_window = np.asarray(gyro_window, dtype=np.float64)

    accel_mag = np.linalg.norm(accel_window, axis=1)
    mean_mag = accel_mag.mean()
    std_mag = accel_mag.std()
    gyro_mag = np.linalg.norm(gyro_window, axis=1).mean()

    in_band = accel_mag_band[0] <= mean_mag <= accel_mag_band[1]
    low_variance = std_mag < accel_std_thresh
    low_rotation = gyro_mag < gyro_mag_thresh

    return bool(in_band and low_variance and low_rotation)


def stationary_mask(accel, gyro, window, stride, **kwargs):
    """Apply is_stationary_window over a full accel/gyro sequence at the
    given window/stride. Returns (starts, flags) -- starts is the window
    start index array (same convention as windowing.build_windows), flags
    is a matching bool array. Useful for offline diagnostics, e.g. checking
    what fraction of a cart-test session gets (correctly) flagged as
    stationary before wiring this into anything live.
    """
    accel = np.asarray(accel)
    gyro = np.asarray(gyro)
    n = len(accel)
    starts = np.arange(0, max(n - window, 0), stride)
    flags = np.array([
        is_stationary_window(accel[s:s + window], gyro[s:s + window], **kwargs)
        for s in starts
    ], dtype=bool)
    return starts, flags


def apply_zupt(dpos_pred, is_stationary):
    """Zero out predicted position delta(s) on windows flagged as stationary.

    dpos_pred: (3,) for a single window, or (M,3) for a batch
    is_stationary: bool (for a single window) or (M,) bool array (for a batch)
    """
    dpos_pred = np.array(dpos_pred, dtype=np.float64, copy=True)
    if dpos_pred.ndim == 1:
        return np.zeros_like(dpos_pred) if bool(is_stationary) else dpos_pred
    mask = np.asarray(is_stationary, dtype=bool)
    dpos_pred[mask] = 0.0
    return dpos_pred


def diagnose(accel, gyro, window, stride, **kwargs):
    """Print summary stats to help pick thresholds for your specific
    hardware: run this on a known-stationary recording AND a known-moving
    (e.g. drop) recording, and check the fraction flagged stationary in each
    -- should be close to 1.0 for the stationary one and close to 0.0 for
    the drop, especially during the freefall portion."""
    starts, flags = stationary_mask(accel, gyro, window, stride, **kwargs)
    accel_mag = np.linalg.norm(accel, axis=1)
    print(f"{len(starts)} windows, {flags.sum()} flagged stationary "
          f"({100*flags.mean() if len(flags) else 0:.1f}%)")
    print(f"accel magnitude over whole recording: min={accel_mag.min():.3f}g "
          f"max={accel_mag.max():.3f}g mean={accel_mag.mean():.3f}g")
    return starts, flags
