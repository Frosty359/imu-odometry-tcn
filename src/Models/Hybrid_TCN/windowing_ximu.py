"""
windowing_ximu.py
==================
Data pipeline for XIMU_TCN. Does NOT modify windowing.py -- imports
Session/load_sessions/splits/compute_norm_stats/etc. from it directly, and
reuses zupt_double_integration() (the tested re-implementation of the x-IMU
ZUPT + high-pass-filtered double integration algorithm) as the physics
baseline this model corrects, instead of the gyro-only rotation-only
baseline the main pipeline uses for dpos/vel.

TARGET FORMULATION
-------------------
Like the main pipeline, dpos_local/q_rel/vel_true are the TRUE window
-relative deltas (see windowing.py's docstring for why deltas, not
absolutes). NEW here: dpos_ximu and vel_ximu, the XIMU algorithm's own
(self-contained, GT-free) estimate of those same window-relative deltas.
XIMU_TCN's job (built in train_ximu_tcn.py / model_ximu.py) is to predict
the ERROR between the two:

    dpos_error_true = dpos_local - dpos_ximu
    vel_error_true  = vel_true   - vel_ximu

exactly the "correct the physics estimate's error" idea, but with the
ZUPT-aided XIMU algorithm as the physics estimate instead of naive double
integration. Whether this is actually easier to learn than the raw target
is an empirical question answered in train_ximu_tcn.py's printed
diagnostics -- it is NOT assumed. (For context: naive double integration
was tested many turns earlier and rejected as a baseline -- its residual
was already larger than the raw target within 0.1s. Per-window ZUPT was
also tested and found not clearly favorable AT WINDOW=100 specifically
-- this file doesn't re-litigate that, it exists so the cascaded version
described by the user, where position is corrected using the
velocity-corrected estimate rather than the raw ZUPT position, can
actually be measured instead of reasoned about.)

Rotation is UNCHANGED from the main pipeline -- q_rel_baseline (pure gyro
integration, from windowing.build_windows) already tests well (~8%
residual over a 1s window) and there's no reason to touch what already
works; only dpos/vel get the new XIMU-relative treatment.
"""

import numpy as np

from windowing import (  # noqa: F401 -- re-exported for train_ximu_tcn.py's convenience
    Session, SessionView, load_sessions, split_sessions, split_session_by_time,
    kfold_split_sessions, compute_norm_stats, window_feature_names, _infer_category,
    naive_integration_chained_rmse, naive_integration_chained_trajectory,
    zupt_double_integration, zupt_chained_rmse, build_windows, 
)


def build_windows_ximu(session, window, stride):
    """Everything windowing.build_windows() returns, PLUS the XIMU
    algorithm's own per-window velocity/position deltas.

    Returns:
        X, dpos_local, q_rel, starts, vel_true, q_rel_baseline
            -- identical in meaning to windowing.build_windows()
        vel_ximu   (M, 3) -- XIMU's own velocity estimate at window end,
                   in the window-start frame (self-contained, GT-free)
        dpos_ximu  (M, 3) -- XIMU's own position delta over the window,
                   same frame (self-contained, GT-free)

    Raises ValueError if the session lacks imu_rot (use_quat=False) --
    XIMU_TCN has no fallback baseline, unlike the main pipeline where
    lin_accel/g_body are merely optional extra input channels.
    """
    X, dpos_local, q_rel, starts, vel_true, q_rel_baseline = build_windows(session, window=window, stride=stride)
    if len(starts) == 0:
        empty3 = np.empty((0, 3))
        return X, dpos_local, q_rel, starts, vel_true, q_rel_baseline, empty3, empty3.copy()

    ximu = zupt_double_integration(session)
    if ximu is None:
        raise ValueError(
            f"{session.path}: zupt_double_integration() unavailable (needs imu_rot -- "
            f"load the session with use_quat=True). XIMU_TCN requires this baseline to build targets."
        )
    ximu_pos, ximu_vel, _stationary = ximu

    M = len(starts)
    vel_ximu = np.empty((M, 3))
    dpos_ximu = np.empty((M, 3))
    for k, s in enumerate(starts):
        e = s + window - 1
        q0 = session.gt_rot[s]
        # ximu_pos/ximu_vel are in a fixed frame aligned to GT at sample 0
        # of the whole SESSION (see zupt_double_integration) -- same
        # situation as session.gt_pos itself, so the same q0.inv().apply(..)
        # pattern used for dpos_local/vel_true re-expresses these
        # session-frame quantities into the window-start frame correctly,
        # regardless of the session frame's own absolute alignment.
        vel_ximu[k] = q0.inv().apply(ximu_vel[e])
        dpos_ximu[k] = q0.inv().apply(ximu_pos[e] - ximu_pos[s])

    return X, dpos_local, q_rel, starts, vel_true, q_rel_baseline, vel_ximu, dpos_ximu


def ximu_baseline_report(session, window, stride):
    """Diagnostic only -- NOT used for training targets. Reports how the
    XIMU algorithm's own estimate compares to the true dpos/vel at the
    given window length, mirroring windowing.naive_integration_baseline_report's
    role. Unlike that function's naive baseline (which is worse than
    useless per-window), XIMU's per-window residual is much closer to --
    though, per the window-length sweep tested earlier, generally still
    not below -- the raw target magnitude; this just reports the actual
    number for whatever session/window you're about to train on, so you
    have real context instead of relying on numbers from a different
    session before committing a full run to it.
    """
    X, dpos, qrel, starts, vel_true, qrel_baseline, vel_ximu, dpos_ximu = build_windows_ximu(session, window, stride)
    if len(starts) == 0:
        print("  (session too short for XIMU baseline report)")
        return None

    dpos_err = np.linalg.norm(dpos - dpos_ximu, axis=1)
    dpos_raw = np.linalg.norm(dpos, axis=1)
    vel_err = np.linalg.norm(vel_true - vel_ximu, axis=1)
    vel_raw = np.linalg.norm(vel_true, axis=1)

    result = {
        "dpos_raw_mean": float(dpos_raw.mean()), "dpos_resid_mean": float(dpos_err.mean()),
        "vel_raw_mean": float(vel_raw.mean()), "vel_resid_mean": float(vel_err.mean()),
    }
    print(f"  XIMU baseline @ window={window} ({window/100:.2f}s), {session.path.split('/')[-1]}:")
    print(f"    position: raw |dpos|={result['dpos_raw_mean']:.4f} m  vs  XIMU residual={result['dpos_resid_mean']:.4f} m "
          f"({100*result['dpos_resid_mean']/result['dpos_raw_mean']:.0f}% of raw)")
    print(f"    velocity: raw |vel|={result['vel_raw_mean']:.4f} m/s vs  XIMU residual={result['vel_resid_mean']:.4f} m/s "
          f"({100*result['vel_resid_mean']/result['vel_raw_mean']:.0f}% of raw)")
    return result
