"""x-IMU Offline Motion Tracking - MATLAB Algorithm Implementation

Press 'R' to start recording
Press 'T' to stop and process with the current estimator
Press 'M' to switch between XIMU and TCN estimators (reprocesses the current buffer immediately)
Press 'C' to clear
Press 'J' to save raw ESP32 data to JSON
Press 'N' to load a file via dialog and replay
Press 'Z' to toggle comparison mode (if a synced file is loaded)
"""

import matplotlib
matplotlib.use('TkAgg')

import tkinter as tk
from tkinter import filedialog

import serial
import socket
import re
import json
import csv
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Polygon as MplPolygon
from threading import Thread, Lock
import time
from scipy import signal
from scipy.spatial import ConvexHull
from abc import ABC, abstractmethod
from dataclasses import dataclass

# ==========================================
# CONFIGURATION
# ==========================================
SERIAL_PORT = "/dev/cu.usbserial-0001"  # Set to None for auto-detection, or specify port like 'COM3' or '/dev/ttyUSB0'
BAUD_RATE = 115200
UDP_IP = "0.0.0.0"
UDP_PORT = 5000
BUFFER_SIZE = 1024

# JSON DATA PATH
JSON_SAVE_DIR = "."          # Directory where JSON files are saved/loaded
JSON_FILENAME  = "esp32_raw_data.json"

# PHYSICS
GRAVITY = 9.81
SAMPLE_RATE = 100.0
DT = 1.0 / SAMPLE_RATE

# X-IMU ALGORITHM PARAMETERS (MATLAB)
HP_FILTER_CUTOFF = 0.1
HP_FILTER_ORDER = 1
CALIBRATION_SAMPLES = 200
MAX_RECORD_DURATION = 60
MAX_RECORD_SAMPLES = int(MAX_RECORD_DURATION * SAMPLE_RATE)

# ZUPT PARAMETERS
STATIONARY_ACCEL_THRESHOLD = 0.02  # g
STATIONARY_GYRO_THRESHOLD = 3.0     # deg/s
ZUPT_WINDOW = 10

# ANIMATION
ANIMATION_INTERVAL = 50
ANIMATION_SPEED = 3.4  # Increased from 3.0 for faster playback

# TCN MODEL
# Folder containing model.py / windowing.py (from the training scripts), and
# the checkpoint produced by train_tcn.py. Adjust these if your layout differs.
MODEL_DIR = "/src/Models"
TCN_CHECKPOINT_PATH = "tcn_output/fold_5/best_model.pt"
HYBRID_TCN_CHECKPOINT_PATH = "hybrid_tcn_output/fold_5/best_model.pt"

# ==========================================
# GLOBAL STATE
# ==========================================
is_recording = False
is_calibrating = True
is_animating = False
animation_frame = 0
recording_buffer = []
calibration_buffer_accel = []
calibration_buffer_gyro = []
calibration_buffer_mag = []
gyro_bias = np.zeros(3)
accel_bias = np.zeros(3)
mag_bias = np.zeros(3)
processed_trajectory = None
processed_quaternions = None
data_lock = Lock()
status_text = None

# recording_buffer holds tuples of: (accel, gyro, mag, quat, timestamp)
#   accel, gyro, mag : np.ndarray shape (3,) -- raw (NOT bias-corrected) sensor readings
#   quat             : np.ndarray shape (4,) -- onboard fused quaternion [w, x, y, z]
#   timestamp        : float -- time.time() when the sample was read
# This is the one format used everywhere (live recording, CSV save/load, JSON
# save/load) -- keep every producer/consumer of recording_buffer in sync with it.

# COMPARISON MODE STATE
is_comparison_mode = False
view_mode = 0  # 0: 3D, 1: 2D XY, 2: Z vs Time, 3: Error vs Time, 4: Metric Table
view_modes_names = ["3D Trajectory", 
                    "Combined 3D Trajectory",
                    "2D Top-Down (XY)", 
                    "Combined 2D Top-Down (XY)",
                    "Z Height vs Time", 
                    "Euclidean Positional Drift vs Time", 
                    "Metric Table"]
comparison_results = {}
comparison_axes = {}
comparison_lines = {}
comparison_quivers = {}

@dataclass
class IMUSample:

    accel: np.ndarray
    gyro: np.ndarray
    mag: np.ndarray
    quat: np.ndarray

    timestamp: float

    accel_bias: np.ndarray | None = None
    gyro_bias: np.ndarray | None = None
    mag_bias: np.ndarray | None = None

class PositionEstimator(ABC):

    @abstractmethod
    def estimate(self, recording_buffer):
        """
        Parameters
        ----------
        recording_buffer : list
            Raw IMU samples.

        Returns
        -------
        trajectory : ndarray (N,3)
        quaternions : ndarray (N,4)
        """
        pass

class XIMUEstimator(PositionEstimator):

    def estimate(self, recording_buffer):

        """x-IMU MATLAB offline processing algorithm."""
        global processed_trajectory, processed_quaternions, is_animating, animation_frame
        
        with data_lock:
            if len(recording_buffer) < 50:
                print("⚠ Not enough data to map spatial tracking parameters.")
                return
            data = recording_buffer.copy()
        
        print(f"\n{'='*60}")
        print(f"x-IMU Processing: {len(data)} samples ({len(data)/SAMPLE_RATE:.1f}s)")
        print(f"{'='*60}")
        
        # Extract and calibrate
        # recording_buffer entries are (accel, gyro, mag, quat, timestamp) -- see the
        # format comment near the global declarations. mag isn't used by this estimator.
        accel_array = np.array([s[0] for s in data])
        gyro_array = np.array([s[1] for s in data])
        quat_array = np.array([s[3] for s in data])  # BNO055 quaternions [w, x, y, z]
        N = len(data)
        
        accel = (accel_array - accel_bias) * GRAVITY
        gyro = np.radians(gyro_array - gyro_bias)
        
        # STEP 1: Use BNO055 quaternions directly
        print("1/7 Using BNO055 quaternions...")
        quat = quat_array  
        
        # STEP 2: Rotate to Earth frame
        print("2/7 Earth frame rotation...")
        acc_earth = np.zeros((N, 3))
        for i in range(N):
            acc_earth[i] = quaternion_rotate(accel[i], quat[i])
        acc_earth[:, 0] = -acc_earth[:, 0]  # Correct x-axis direction
        acc_earth[:, 1] = -acc_earth[:, 1]  # Correct y-axis direction
        acc_earth[:, 2] -= GRAVITY
        
        # STEP 3: HP filter acceleration
        print("3/7 HP filter acceleration...")
        if N > 20:
            sos = signal.butter(HP_FILTER_ORDER, HP_FILTER_CUTOFF / (0.5 * SAMPLE_RATE),
                                'highpass', output='sos')
            acc_earth = signal.sosfiltfilt(sos, acc_earth, axis=0)
        
        # STEP 4: ZUPT detection
        print("4/7 Stationary detection...")
        acc_mag = np.linalg.norm(acc_earth, axis=1)
        gyro_mag = np.linalg.norm(gyro, axis=1)
        stat = (acc_mag < STATIONARY_ACCEL_THRESHOLD * GRAVITY) & \
            (gyro_mag < np.radians(STATIONARY_GYRO_THRESHOLD))
        
        # STEP 5: Velocity integration
        print("5/7 Velocity integration...")
        vel = np.zeros((N, 3))
        for i in range(1, N):
            vel[i] = vel[i-1] + acc_earth[i] * DT
            if i >= ZUPT_WINDOW and np.all(stat[i-ZUPT_WINDOW:i+1]):
                vel[i] = 0
        
        # STEP 6: HP filter velocity
        print("6/7 HP filter velocity...")
        if N > 20:
            vel = signal.sosfiltfilt(sos, vel, axis=0)
        
        # STEP 7: Position integration
        print("7/7 Position integration...")
        pos = np.zeros((N, 3))
        for i in range(1, N):
            pos[i] = pos[i-1] + vel[i] * DT

        return pos, quat

class TCNEstimator(PositionEstimator):
    """Runs a trained TCN / PoseTCN over the recording buffer.

    Loaded lazily on first use. Dynamically detects whether the checkpoint
    was trained with the 2-head or 3-head PoseTCN architecture, applies target
    un-normalization (dpos_mean, dpos_std), and reconstructs local trajectory.

    For 3-head checkpoints, the third output is a rotation CORRECTION
    relative to a self-contained gyro-only baseline, not a raw rotation
    (see HybridTCNEstimator's docstring) -- composed with that baseline
    before use. 2-head checkpoints' second output already is the final
    rotation, so it's used as-is, same as before.
    """

    def __init__(self, checkpoint_path=TCN_CHECKPOINT_PATH):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.config = None
        self.mean = None
        self.std = None
        self.dpos_mean = None
        self.dpos_std = None
        self.device = None
        self._torch = None
        self.has_vel_head = None

    def _ensure_loaded(self):
        if self.model is not None:
            return True

        model_dir_abs = os.path.abspath(MODEL_DIR)
        print(f"Looking for model.py in: {model_dir_abs}  (exists: {os.path.isdir(model_dir_abs)})")
        if not os.path.exists(self.checkpoint_path):
            print(f"TCN checkpoint not found: {self.checkpoint_path}")
            print("   Train one with train_tcn.py first, or update TCN_CHECKPOINT_PATH.")
            return False

        try:
            if model_dir_abs not in sys.path:
                sys.path.insert(0, model_dir_abs)
            import torch
            self._torch = torch
        except Exception as e:
            print(f"TCN unavailable -- couldn't import torch: {e}")
            return False

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        state_dict = ckpt["model_state"]

        # Check if checkpoint was saved with a 3-head architecture (has vel_head)
        has_vel_head = any("vel_head" in key for key in state_dict.keys())
        self.has_vel_head = has_vel_head

        try:
            if has_vel_head:
                from Models.Hybrid_TCN.model import PoseTCN
            else:
                try:
                    from Models.TCN.model import PoseTCN
                except ImportError:
                    from Models.Hybrid_TCN.model import PoseTCN
        except Exception as e:
            print(f"Could not import PoseTCN architecture: {e}")
            return False

        model = PoseTCN(
            num_inputs=cfg["num_inputs"],
            num_channels=cfg["channels"],
            kernel_size=cfg["kernel_size"],
            dropout=cfg.get("dropout", 0.2)
        ).to(device)

        try:
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"Failed loading state_dict for PoseTCN: {e}")
            return False

        model.eval()

        self.model = model
        self.config = cfg
        self.mean = ckpt["norm_mean"]
        self.std = ckpt["norm_std"]
        self.dpos_mean = ckpt.get("dpos_mean", np.zeros((1, 3)))
        self.dpos_std = ckpt.get("dpos_std", np.ones((1, 3)))
        self.device = device

        print(f"✓ TCN loaded from {self.checkpoint_path}")
        print(f"  window={cfg['window']}, features={cfg['feature_names']}, has_vel_head={has_vel_head}")
        return True

    def _build_features(self, data):
        """data: list of (accel, gyro, mag, quat, ts) tuples."""
        from scipy.spatial.transform import Rotation as Rot

        # Unit conversion: accel_bias/gyro_bias-corrected raw samples are in
        # g and deg/s, but the model was trained on m/s^2 and rad/s
        # (windowing.py converts at load time). Was missing here.
        accel = (np.array([s[0] for s in data]) - accel_bias) * GRAVITY   # g -> m/s^2
        gyro  = np.radians(np.array([s[1] for s in data]) - gyro_bias)    # deg/s -> rad/s
        mag   = np.array([s[2] for s in data]) - mag_bias
        quat  = np.array([s[3] for s in data])  # expected wxyz

        channel_map = {
            "accel_x": accel[:, 0], "accel_y": accel[:, 1], "accel_z": accel[:, 2],
            "gyro_x":  gyro[:, 0],  "gyro_y":  gyro[:, 1],  "gyro_z":  gyro[:, 2],
            "mag_x":   mag[:, 0],   "mag_y":   mag[:, 1],   "mag_z":   mag[:, 2],
            "quat_w":  quat[:, 0],  "quat_x":  quat[:, 1],  "quat_y":  quat[:, 2],  "quat_z": quat[:, 3],
        }

        feature_names = self.config["feature_names"]

        # Dynamically calculate gravity vector / linear acceleration if required
        if any(name.startswith(("g_body", "lin_accel")) for name in feature_names):
            rots = Rot.from_quat(quat[:, [1, 2, 3, 0]])  # xyzw order for scipy
            g_body = rots.inv().apply(np.array([0.0, 0.0, 1.0]))

            channel_map["g_body_x"], channel_map["g_body_y"], channel_map["g_body_z"] = (
                g_body[:, 0], g_body[:, 1], g_body[:, 2]
            )

            lin_accel = accel - g_body * GRAVITY  # both now correctly in m/s^2
            channel_map["lin_accel_x"], channel_map["lin_accel_y"], channel_map["lin_accel_z"] = (
                lin_accel[:, 0], lin_accel[:, 1], lin_accel[:, 2]
            )

        missing = [n for n in feature_names if n not in channel_map and not n.startswith("lin_accel_win0")]
        if missing:
            raise ValueError(f"Model expects features not available live: {missing}")

        base_cols = [channel_map[name] for name in feature_names if not name.startswith("lin_accel_win0")]
        feat_base = np.stack(base_cols, axis=1).astype(np.float32)

        return feat_base, quat, gyro

    @staticmethod
    def _gyro_integrate(gyro, dt):
        """Pure gyro integration from identity at row 0 -- only needed for
        3-head checkpoints, whose third output is a rotation correction
        relative to this baseline rather than a raw rotation."""
        from scipy.spatial.transform import Rotation as Rot
        n = len(gyro)
        quats = np.empty((n, 4))
        quats[0] = [0.0, 0.0, 0.0, 1.0]
        cur = Rot.identity()
        for i in range(1, n):
            cur = cur * Rot.from_rotvec(gyro[i] * dt)
            quats[i] = cur.as_quat()
        return Rot.from_quat(quats)

    def estimate(self, recording_buffer):
        if not self._ensure_loaded():
            return None, None

        window = self.config["window"]
        with data_lock:
            if len(recording_buffer) < window + 1:
                print(f"⚠ Not enough data for the TCN (need > {window} samples, "
                      f"have {len(recording_buffer)}).")
                return None, None
            data = recording_buffer.copy()

        from scipy.spatial.transform import Rotation as Rot, Slerp
        torch = self._torch

        t = np.array([s[4] for s in data])
        t = t - t[0]

        feat_base, quat_all, gyro_all = self._build_features(data)

        N = len(feat_base)
        starts = np.arange(0, N - window, window)

        feature_names = self.config["feature_names"]
        has_win0 = any(n.startswith("lin_accel_win0") for n in feature_names)

        # Assemble sliding windows
        windows = []
        for s in starts:
            w_feat = feat_base[s:s + window]
            if has_win0:
                accel_idx = [feature_names.index(f"lin_accel_{c}") for c in ['x', 'y', 'z']]
                lin_accel_w = w_feat[:, accel_idx]
                rots_w = Rot.from_quat(quat_all[s:s + window][:, [1, 2, 3, 0]])
                r_s_inv = Rot.from_quat(quat_all[s][[1, 2, 3, 0]]).inv()

                lin_accel_win0 = r_s_inv.apply(rots_w.apply(lin_accel_w))
                w_feat = np.concatenate([w_feat, lin_accel_win0], axis=1)
            windows.append(w_feat)

        X = np.stack(windows)
        Xn = (X - self.mean) / self.std
        xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(self.device)

        with torch.no_grad():
            out = self.model(xb)
            is_3head = len(out) == 3
            if is_3head:
                dpos_pred_norm, _, drot_pred = out
            else:
                dpos_pred_norm, drot_pred = out

        dpos_pred_norm = dpos_pred_norm.cpu().numpy().astype(np.float64)
        drot_pred = drot_pred.cpu().numpy().astype(np.float64)

        # Un-normalize predicted position deltas back to physical meters
        dpos_pred = (dpos_pred_norm * self.dpos_std) + self.dpos_mean

        if is_3head:
            # drot_pred is a CORRECTION relative to a self-contained
            # gyro-only baseline (see model.py / train_tcn.py), not a raw
            # rotation -- compose them, same as HybridTCNEstimator.
            dt = float(np.median(np.diff(t))) if len(t) > 1 else DT
            r_cum = self._gyro_integrate(gyro_all, dt)
            qrel_pred = np.empty((len(starts), 4))
            for k, s in enumerate(starts):
                e = s + window - 1
                baseline = r_cum[s].inv() * r_cum[e]
                error = Rot.from_quat(drot_pred[k][[1, 2, 3, 0]])
                qrel_pred[k] = (baseline * error).as_quat()[[3, 0, 1, 2]]
        else:
            # 2-head checkpoint: this output already IS the final rotation
            qrel_pred = drot_pred

        quat0 = data[starts[0]][3]  # [w, x, y, z]
        p = np.zeros(3)
        q = Rot.from_quat(quat0[[1, 2, 3, 0]])

        checkpoint_t = [t[starts[0]]]
        checkpoint_pos = [p.copy()]
        checkpoint_quat = [quat0.copy()]
        for k in range(len(starts)):
            p = p + q.apply(dpos_pred[k])
            q = q * Rot.from_quat(qrel_pred[k][[1, 2, 3, 0]])
            end_idx = starts[k] + window - 1
            checkpoint_t.append(t[end_idx])
            checkpoint_pos.append(p.copy())
            checkpoint_quat.append(q.as_quat()[[3, 0, 1, 2]])  # xyzw -> wxyz

        checkpoint_t = np.array(checkpoint_t)
        checkpoint_pos = np.array(checkpoint_pos)
        checkpoint_quat = np.array(checkpoint_quat)

        # Interpolate position chain across all sample timestamps
        traj = np.column_stack([np.interp(t, checkpoint_t, checkpoint_pos[:, i]) for i in range(3)])
        rots_ckpt = Rot.from_quat(checkpoint_quat[:, [1, 2, 3, 0]])
        slerp = Slerp(checkpoint_t, rots_ckpt)
        t_clamped = np.clip(t, checkpoint_t.min(), checkpoint_t.max())
        quats = slerp(t_clamped).as_quat()[:, [3, 0, 1, 2]]  # xyzw -> wxyz

        print(f"✓ TCN estimate: {len(checkpoint_t) - 1} window(s) chained over {N} samples "
              f"(rotation {'= gyro baseline + learned correction' if is_3head else '= raw model output'})")
        return traj, quats

class HybridTCNEstimator(PositionEstimator):
    """Position+rotation TCN estimator for the current PoseTCN (3-head:
    dpos, vel, drot_error) backbone.

    Un-normalizes dpos using checkpoint target statistics (dpos_mean,
    dpos_std). Rotation is NOT read from the onboard quaternion directly --
    drot_error is a CORRECTION relative to a self-contained gyro-only
    integration (q_rel_baseline), exactly mirroring how train_tcn.py builds
    targets and chains predictions (see chain_model_over_session there).
    Composing baseline (*) correction is what actually uses the rot_head's
    learned output; using the onboard quat directly, or using drot_error as
    if it were a raw rotation, both silently throw that away.
    """

    def __init__(self, checkpoint_path=HYBRID_TCN_CHECKPOINT_PATH):
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.config = None
        self.mean = None
        self.std = None
        self.dpos_mean = None
        self.dpos_std = None
        self.vel_mean = None
        self.vel_std = None
        self.device = None
        self._torch = None

    def _ensure_loaded(self):
        if self.model is not None:
            return True

        model_dir_abs = os.path.abspath(MODEL_DIR)
        print(f"Looking for model.py in: {model_dir_abs}  (exists: {os.path.isdir(model_dir_abs)})")
        if os.path.isdir(model_dir_abs):
            has_model = os.path.isfile(os.path.join(model_dir_abs, "model.py"))
            print(f"  model.py present: {has_model}")
            if not has_model:
                present = sorted(os.listdir(model_dir_abs))[:15]
                print(f"  files actually in that folder: {present}")
        else:
            print(f"  MODEL_DIR doesn't exist -- update MODEL_DIR near the top of this file.")

        try:
            if model_dir_abs not in sys.path:
                sys.path.insert(0, model_dir_abs)
            import torch
            from Models.Hybrid_TCN.model import PoseTCN
        except Exception as e:
            print(f"Hybrid TCN unavailable -- couldn't import torch/model.py: {e}")
            return False

        if not os.path.exists(self.checkpoint_path):
            print(f"Hybrid TCN checkpoint not found: {self.checkpoint_path}")
            print("   Train one with train_hybrid_tcn.py first, or update HYBRID_TCN_CHECKPOINT_PATH.")
            return False

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]

        model = PoseTCN(
            num_inputs=cfg["num_inputs"],
            num_channels=cfg["channels"],
            kernel_size=cfg["kernel_size"],
            dropout=cfg.get("dropout", 0.2)
        ).to(device)

        model.load_state_dict(ckpt["model_state"])
        model.eval()

        self.model = model
        self.config = cfg
        self.mean = ckpt["norm_mean"]
        self.std = ckpt["norm_std"]
        self.dpos_mean = ckpt.get("dpos_mean", np.zeros((1, 3)))
        self.dpos_std = ckpt.get("dpos_std", np.ones((1, 3)))
        self.vel_mean = ckpt.get("vel_mean", np.zeros((1, 3)))
        self.vel_std = ckpt.get("vel_std", np.ones((1, 3)))
        self.device = device
        self._torch = torch

        print(f"Hybrid TCN loaded from {self.checkpoint_path}")
        print(f"  window={cfg['window']}, features={cfg['feature_names']}")
        return True

    def _build_features(self, data):
        from scipy.spatial.transform import Rotation as Rot

        # Unit conversion: accel_bias/gyro_bias-corrected raw samples are in
        # g and deg/s (confirmed against the synced training CSVs many
        # turns ago), but the model was trained on m/s^2 and rad/s
        # (windowing.py converts at load time). This conversion was
        # missing here -- without it, every downstream feature (this
        # channel_map, g_body, lin_accel, lin_accel_win0, and the gyro
        # integration in estimate() below) is on the wrong scale, silently.
        accel = (np.array([s[0] for s in data]) - accel_bias) * GRAVITY   # g -> m/s^2
        gyro  = np.radians(np.array([s[1] for s in data]) - gyro_bias)    # deg/s -> rad/s
        mag   = np.array([s[2] for s in data]) - mag_bias
        quat  = np.array([s[3] for s in data])  # expected wxyz

        channel_map = {
            "accel_x": accel[:, 0], "accel_y": accel[:, 1], "accel_z": accel[:, 2],
            "gyro_x":  gyro[:, 0],  "gyro_y":  gyro[:, 1],  "gyro_z":  gyro[:, 2],
            "mag_x":   mag[:, 0],   "mag_y":   mag[:, 1],   "mag_z":   mag[:, 2],
            "quat_w":  quat[:, 0],  "quat_x":  quat[:, 1],  "quat_y":  quat[:, 2],  "quat_z": quat[:, 3],
        }

        feature_names = self.config["feature_names"]

        # Derive g_body and lin_accel if required by checkpoint feature config
        if any(name.startswith(("g_body", "lin_accel")) for name in feature_names):
            rots = Rot.from_quat(quat[:, [1, 2, 3, 0]])  # xyzw order for scipy
            g_body = rots.inv().apply(np.array([0.0, 0.0, 1.0]))

            channel_map["g_body_x"], channel_map["g_body_y"], channel_map["g_body_z"] = (
                g_body[:, 0], g_body[:, 1], g_body[:, 2]
            )

            lin_accel = accel - g_body * GRAVITY  # both now correctly in m/s^2
            channel_map["lin_accel_x"], channel_map["lin_accel_y"], channel_map["lin_accel_z"] = (
                lin_accel[:, 0], lin_accel[:, 1], lin_accel[:, 2]
            )

        missing = [n for n in feature_names if n not in channel_map and not n.startswith("lin_accel_win0")]
        if missing:
            raise ValueError(f"Model expects features not available live: {missing}")

        base_cols = [channel_map[name] for name in feature_names if not name.startswith("lin_accel_win0")]
        feat_base = np.stack(base_cols, axis=1).astype(np.float32)

        return feat_base, quat, gyro

    @staticmethod
    def _gyro_integrate(gyro, dt):
        """Pure gyro integration from identity at row 0 -- live counterpart
        of windowing._gyro_integrate. This is what the model's rot_head
        predicts a CORRECTION to (q_rel_baseline in training), not the raw
        rotation -- see the class docstring."""
        from scipy.spatial.transform import Rotation as Rot
        n = len(gyro)
        quats = np.empty((n, 4))
        quats[0] = [0.0, 0.0, 0.0, 1.0]
        cur = Rot.identity()
        for i in range(1, n):
            cur = cur * Rot.from_rotvec(gyro[i] * dt)
            quats[i] = cur.as_quat()
        return Rot.from_quat(quats)

    def estimate(self, recording_buffer):
        if not self._ensure_loaded():
            return None, None

        window = self.config["window"]
        with data_lock:
            if len(recording_buffer) < window + 1:
                print(f"⚠ Not enough data for the hybrid TCN (need > {window} samples, "
                      f"have {len(recording_buffer)}).")
                return None, None
            data = recording_buffer.copy()

        torch = self._torch
        from scipy.spatial.transform import Rotation as Rot, Slerp

        t = np.array([s[4] for s in data])
        t = t - t[0]

        feat_base, quat_all, gyro_all = self._build_features(data)

        N = len(feat_base)
        starts = np.arange(0, N - window, window)

        feature_names = self.config["feature_names"]
        has_win0 = any(n.startswith("lin_accel_win0") for n in feature_names)

        # Assemble per-window feature arrays
        windows = []
        for s in starts:
            w_feat = feat_base[s:s + window]
            if has_win0:
                # Re-project lin_accel into window's initial start frame
                accel_idx = [feature_names.index(f"lin_accel_{c}") for c in ['x', 'y', 'z']]
                lin_accel_w = w_feat[:, accel_idx]
                rots_w = Rot.from_quat(quat_all[s:s + window][:, [1, 2, 3, 0]])
                r_s_inv = Rot.from_quat(quat_all[s][[1, 2, 3, 0]]).inv()

                lin_accel_win0 = r_s_inv.apply(rots_w.apply(lin_accel_w))
                w_feat = np.concatenate([w_feat, lin_accel_win0], axis=1)
            windows.append(w_feat)

        X = np.stack(windows)
        Xn = (X - self.mean) / self.std
        xb = torch.from_numpy(Xn.astype(np.float32)).transpose(1, 2).to(self.device)

        with torch.no_grad():
            dpos_pred_norm, vel_pred_norm, drot_error_pred = self.model(xb)

        dpos_pred_norm = dpos_pred_norm.cpu().numpy().astype(np.float64)
        drot_error_pred = drot_error_pred.cpu().numpy().astype(np.float64)

        # Un-normalize delta position using saved target scaling stats
        dpos_pred = (dpos_pred_norm * self.dpos_std) + self.dpos_mean

        # Self-contained (no GT, no onboard-quat-yaw-dependence) rotation
        # baseline built once over the whole buffer's gyro stream, exactly
        # like windowing.build_windows() does per-session -- then composed
        # with the model's predicted correction per window.
        dt = float(np.median(np.diff(t))) if len(t) > 1 else DT
        r_cum = self._gyro_integrate(gyro_all, dt)

        qrel_pred = np.empty((len(starts), 4))
        for k, s in enumerate(starts):
            e = s + window - 1
            baseline = r_cum[s].inv() * r_cum[e]
            error = Rot.from_quat(drot_error_pred[k][[1, 2, 3, 0]])
            qrel_pred[k] = (baseline * error).as_quat()[[3, 0, 1, 2]]  # xyzw -> wxyz

        # Best available initial pose at inference time (no GT): the
        # onboard AHRS quaternion at the first window's start.
        quat0 = quat_all[starts[0]]
        p = np.zeros(3)
        q = Rot.from_quat(quat0[[1, 2, 3, 0]])

        checkpoint_t = [t[starts[0]]]
        checkpoint_pos = [p.copy()]
        checkpoint_quat = [quat0.copy()]
        for k in range(len(starts)):
            p = p + q.apply(dpos_pred[k])
            q = q * Rot.from_quat(qrel_pred[k][[1, 2, 3, 0]])
            end_idx = starts[k] + window - 1
            checkpoint_t.append(t[end_idx])
            checkpoint_pos.append(p.copy())
            checkpoint_quat.append(q.as_quat()[[3, 0, 1, 2]])  # xyzw -> wxyz

        checkpoint_t = np.array(checkpoint_t)
        checkpoint_pos = np.array(checkpoint_pos)
        checkpoint_quat = np.array(checkpoint_quat)

        # Interpolate position chain + SLERP the rotation chain across all
        # sample timestamps, same convention as TCNEstimator
        traj = np.column_stack([np.interp(t, checkpoint_t, checkpoint_pos[:, i]) for i in range(3)])
        rots_ckpt = Rot.from_quat(checkpoint_quat[:, [1, 2, 3, 0]])
        slerp = Slerp(checkpoint_t, rots_ckpt)
        t_clamped = np.clip(t, checkpoint_t.min(), checkpoint_t.max())
        quats = slerp(t_clamped).as_quat()[:, [3, 0, 1, 2]]  # xyzw -> wxyz

        print(f"✓ Hybrid TCN estimate: {len(starts)} window(s) chained, "
              f"rotation = gyro-only baseline + learned correction")
        return traj, quats

estimators = {
    "ximu": XIMUEstimator(),
    "tcn": TCNEstimator(),
    "hybrid_tcn": HybridTCNEstimator(),
}

current = "ximu"

comparison_models = {
    "Ground Truth": None,
    "Double Integration (XIMU)": estimators["ximu"],
    "TCN Estimator": estimators["tcn"],
    "Hybrid TCN Estimator": estimators["hybrid_tcn"],
    
}

def get_model_color(name):
    colors = {
        "Ground Truth": "black",
        "Double Integration (XIMU)": "#e74c3c",
        "TCN Estimator": "#3498db",
        "Hybrid TCN Estimator": "#2ecc71",
    }
    return colors.get(name, "#9b59b6")

# ==========================================
# PACKET PARSING
# ==========================================
def parse_packet(line):
    pattern = re.compile(r"Accel\[(.*?)\] Gyro\[(.*?)\] Mag\[(.*?)\] Quat\[(.*?)\]")
    match = pattern.search(line)
    if not match:
        return None
    accel = np.array([float(x) for x in match.group(1).split(',')], dtype=float)
    gyro = np.array([float(x) for x in match.group(2).split(',')], dtype=float)
    mag = np.array([float(x) for x in match.group(3).split(',')], dtype=float)
    quat = np.array([float(x) for x in match.group(4).split(',')], dtype=float)
    return accel, gyro, mag, quat


# ==========================================
# QUATERNION MATH
# ==========================================
def quaternion_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quaternion_multiply(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def quaternion_rotate(v, q):
    qv = np.array([0, v[0], v[1], v[2]])
    return quaternion_multiply(quaternion_multiply(q, qv), quaternion_conjugate(q))[1:]

def quaternion_to_rotation_matrix(q):
    """Convert quaternion to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])


# ==========================================
# JSON SAVE / LOAD
# ==========================================

def update_fig_status(message, success=True):
    """Helper to display a temporary notification box at the top of the Matplotlib figure."""
    global status_text
    if 'fig' not in globals():
        return  # Safeguard if fig is not yet initialized
        
    # 1. Initialize the text object once if it doesn't exist yet
    if status_text is None:
        # Places text near top-center (x=0.5, y=0.95)
        status_text = fig.text(0.5, 0.95, "", ha='center', va='center', 
                               fontsize=11, fontweight='bold')
        
    # 2. Set style properties based on success or failure
    color = "#2ecc71" if success else "#e74c3c"  # Clean green or red
    status_text.set_text(message)
    status_text.set_color(color)
    status_text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='#ffffff', alpha=0.9, edgecolor=color))
    
    # 3. Cancel any existing active clear-timer to reset the 3-second countdown
    if hasattr(fig, '_status_timer') and fig._status_timer is not None:
        try:
            fig._status_timer.stop()
        except Exception:
            pass
            
    fig.canvas.draw_idle()  # Request UI redraw
    
    # 4. Define the callback function to wipe the text out
    def clear_text():
        status_text.set_text("")
        status_text.set_bbox(dict(alpha=0.0))  # Fully hide bounding box
        fig.canvas.draw_idle()
        fig._status_timer = None

    # 5. Create and start a 3000ms (3 seconds) timer
    # Attaching the timer instance to 'fig' prevents Python from garbage-collecting it early
    fig._status_timer = fig.canvas.new_timer(interval=3000)
    fig._status_timer.add_callback(clear_text)
    fig._status_timer.start()


def save_raw_data_to_file(filename=None):
    """Save the current recording_buffer to a JSON or CSV file based on the file extension."""
    global recording_buffer, gyro_bias, accel_bias, mag_bias

    with data_lock:
        if len(recording_buffer) == 0:
            print("⚠ No data to save (recording buffer is empty)")
            update_fig_status("⚠ No data to save!", success=False)
            return

        data_copy = list(recording_buffer)

    # 1. Determine dynamic naming if none is provided
    if filename is None:
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        # Defaulting to JSON if not specified, but this logic catches either
        filename = f"esp32_raw_{timestamp_str}.json"

    filepath = os.path.join(JSON_SAVE_DIR, filename)
    is_csv = filename.lower().endswith('.csv')

    try:
        if is_csv:
            # --- 2. Save as CSV with static bias columns appended ---
            
            headers = [
                "timestamp", 
                "accel_x", "accel_y", "accel_z", 
                "gyro_x", "gyro_y", "gyro_z", 
                "mag_x", "mag_y", "mag_z",
                "quat_w", "quat_x", "quat_y", "quat_z",
                "gyro_bias_x", "gyro_bias_y", "gyro_bias_z",
                "accel_bias_x", "accel_bias_y", "accel_bias_z",
                "mag_bias_x", "mag_bias_y", "mag_bias_z"
            ]

            # Convert numpy bias vectors to flat lists (defaulting to zero if unassigned)
            gb = gyro_bias.tolist() if hasattr(gyro_bias, 'tolist') else [0.0, 0.0, 0.0]
            ab = accel_bias.tolist() if hasattr(accel_bias, 'tolist') else [0.0, 0.0, 0.0]
            mb = mag_bias.tolist() if hasattr(mag_bias, 'tolist') else [0.0, 0.0, 0.0]

            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                
                for entry in data_copy:
                    accel, gyro, mag, quat, ts = entry
                    
                    row = [
                        float(ts),
                        float(accel[0]), float(accel[1]), float(accel[2]),
                        float(gyro[0]), float(gyro[1]), float(gyro[2]),
                        float(mag[0]), float(mag[1]), float(mag[2]),
                        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
                        gb[0], gb[1], gb[2],
                        ab[0], ab[1], ab[2],
                        mb[0], mb[1], mb[2]
                    ]
                    writer.writerow(row)
                    
        else:
            # --- 3. Save as JSON (Original Logic) ---
            serialisable = []
            for entry in data_copy:
                accel, gyro, mag, quat, ts = entry
                serialisable.append({
                    "timestamp": float(ts),
                    "accel":     accel.tolist(),   
                    "gyro":      gyro.tolist(),
                    "mag":       mag.tolist(),
                    "quat":      quat.tolist(),    
                })

            payload = {
                "meta": {
                    "saved_at":       time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "sample_rate":    SAMPLE_RATE,
                    "num_samples":    len(serialisable),
                    "duration_s":     round(len(serialisable) / SAMPLE_RATE, 3),
                    "gyro_bias":      gyro_bias.tolist() if hasattr(gyro_bias, 'tolist') else gyro_bias,
                    "accel_bias":     accel_bias.tolist() if hasattr(accel_bias, 'tolist') else accel_bias,
                    "mag_bias":       mag_bias.tolist() if hasattr(mag_bias, 'tolist') else mag_bias,
                },
                "samples": serialisable,
            }

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

        print(f"\nSaved {len(data_copy)} samples → {filepath}")
        update_fig_status(f"Successfully saved to {filename}!", success=True)
        
    except Exception as e:
        print(f"Save failed: {e}")
        update_fig_status(f"Save failed: {e}", success=False)

def load_raw_data_from_file():
    """Prompt user via Tkinter popup for a file, load data (JSON or CSV) into recording_buffer, then auto-process."""
    global recording_buffer, gyro_bias, accel_bias, mag_bias
    global is_recording, is_calibrating, is_animating, animation_frame
    global processed_trajectory, processed_quaternions

    # 1. Visual Feedback: Direct the user to look for the popup window
    update_fig_status("--> Select file in popup window...", success=True)
    
    # Force Matplotlib to instantly paint this message box before Tkinter blocks execution
    if 'fig' in globals():
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    # 2. Launch Tkinter File Dialog Box
    try:
        # Create a hidden Tkinter root window to house the dialog box cleanly
        root = tk.Tk()
        root.withdraw()
        
        # Force the popup window to the front of the screen
        root.wm_attributes('-topmost', 1) 
        
        # Verify default directory exists
        if not os.path.exists(JSON_SAVE_DIR):
            os.makedirs(JSON_SAVE_DIR)

        # Open the GUI file chooser dialog
        filepath = filedialog.askopenfilename(
            initialdir=JSON_SAVE_DIR,
            title="Select Data JSON/CSV File",
            filetypes=[("JSON files", "*.json"), ("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        # Properly destroy the hidden root to release memory/window assets
        root.destroy()
        
        # Handle user cancelling the dialogue frame
        if not filepath:
            print("⏹ Load process cancelled.")
            update_fig_status("⚠ Load cancelled", success=False)
            return
            
        selected_filename = os.path.basename(filepath)
        
    except Exception as e:
        print(f"Graphical interface error: {e}")
        update_fig_status("Popup window error", success=False)
        return

    # 3. Handle Parsing Based on File Extension
    new_buffer = []
    meta = {}

    if filepath.lower().endswith('.csv'):
        # --- Parse CSV File ---
        try:
            import csv
            
            # Peek at the very first line to determine the layout type
            with open(filepath, "r", encoding="utf-8-sig") as f:
                first_line = f.readline().strip()

            if first_line.startswith("Objects"):
                print(f"Detected Vicon Ground Truth File: {selected_filename}")
                if is_comparison_mode:
                    rebuild_standard_layout()
                parse_and_prepare_vicon_data(filepath)
                update_fig_status(f"Loaded Vicon {selected_filename} successfully!", success=True)
                return  # 🚀 IMPORTANT: Return early so it doesn't process as an IMU file!
                
            # Examine columns to detect Ground Truth columns for synchronized comparison
            with open(filepath, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames

            # Find matching ground truth keys
            gt_x_col = next((h for h in headers if h.lower() in ["gt_x", "gt_pos_x", "vicon_x", "vicon_px", "ref_x", "pos_x_gt"]), None)
            gt_y_col = next((h for h in headers if h.lower() in ["gt_y", "gt_pos_y", "vicon_y", "vicon_py", "ref_y", "pos_y_gt"]), None)
            gt_z_col = next((h for h in headers if h.lower() in ["gt_z", "gt_pos_z", "vicon_z", "vicon_pz", "ref_z", "pos_z_gt"]), None)

            if gt_x_col and gt_y_col and gt_z_col:
                print(f"\n🎯 Detected Synced CSV with Ground Truth: {selected_filename}")
                new_buffer = []
                gt_positions = []
                
                with open(filepath, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        accel = np.array([float(row["imu_accel_x"]), float(row["imu_accel_y"]), float(row["imu_accel_z"])], dtype=float)
                        gyro  = np.array([float(row["imu_gyro_x"]), float(row["imu_gyro_y"]), float(row["imu_gyro_z"])], dtype=float)
                        quat  = np.array([float(row["imu_quat_w"]), float(row["imu_quat_x"]), float(row["imu_quat_y"]), float(row["imu_quat_z"])], dtype=float)
                        mag   = np.array([float(row.get("imu_mag_x", 0)), float(row.get("imu_mag_y", 0)), float(row.get("imu_mag_z", 0))], dtype=float)
                        ts    = float(row["time"])
                        
                        new_buffer.append((accel, gyro, mag, quat, ts))
                        gt_positions.append([float(row[gt_x_col]), float(row[gt_y_col]), float(row[gt_z_col])])
                
                if len(new_buffer) > 0:
                    with data_lock:
                        recording_buffer = new_buffer
                    run_multi_model_comparison(gt_positions)
                    return
                
            else:
                print(f"📦 Detected IMU telemetry file: {selected_filename}")
                if is_comparison_mode:
                    rebuild_standard_layout()
                
                # Open a fresh reader context so DictReader can scan headers from row index 0
                with open(filepath, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    
                    # Grab the first row to extract the static calibration biases
                    first_row = next(reader, None)
                    if first_row is not None:
                        # Restore biases globally from the CSV columns
                        gyro_bias = np.array([
                            float(first_row.get("gyro_bias_x", 0)), 
                            float(first_row.get("gyro_bias_y", 0)), 
                            float(first_row.get("gyro_bias_z", 0))
                        ], dtype=float)
                        
                        accel_bias = np.array([
                            float(first_row.get("accel_bias_x", 0)), 
                            float(first_row.get("accel_bias_y", 0)), 
                            float(first_row.get("accel_bias_z", 0))
                        ], dtype=float)

                        mag_bias = np.array([
                            float(first_row.get("mag_bias_x", 0)),
                            float(first_row.get("mag_bias_y", 0)),
                            float(first_row.get("mag_bias_z", 0))
                        ], dtype=float)
                        
                        # Helper lambda to process a row into the buffer
                        def parse_row(row):
                            accel = np.array([float(row["accel_x"]), float(row["accel_y"]), float(row["accel_z"])], dtype=float)
                            gyro  = np.array([float(row["gyro_x"]), float(row["gyro_y"]), float(row["gyro_z"])], dtype=float)
                            quat  = np.array([float(row["quat_w"]), float(row["quat_x"]), float(row["quat_y"]), float(row["quat_z"])], dtype=float)
                            mag   = np.array([float(row["mag_x"]), float(row["mag_y"]), float(row["mag_z"])], dtype=float)
                            ts    = float(row["timestamp"])
                            return (accel, gyro, mag, quat, ts)

                        # Process the first row we peeked at, then loop through the rest
                        new_buffer.append(parse_row(first_row))
                        for row in reader:
                            new_buffer.append(parse_row(row))
                
                if len(new_buffer) > 0:
                    duration = new_buffer[-1][4] - new_buffer[0][4]
                    meta = {"duration_s": round(duration, 2)}

        except Exception as e:
            print(f"CSV Load failed: {e}")
            update_fig_status("CSV Load failed: Corrupted file", success=False)
            return
        
    else:
        # --- Parse JSON File (Original Logic) ---
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"JSON Load failed: {e}")
            update_fig_status("JSON Load failed: Corrupted file", success=False)
            return

        samples = payload.get("samples", [])
        meta    = payload.get("meta", {})

        if len(samples) == 0:
            print("⚠ JSON file contains no samples")
            update_fig_status("⚠ File contains no data", success=False)
            return

        # Restore calibration biases from the saved session history
        if "gyro_bias" in meta:
            gyro_bias  = np.array(meta["gyro_bias"])
        if "accel_bias" in meta:
            accel_bias = np.array(meta["accel_bias"])
        if "mag_bias" in meta:
            mag_bias   = np.array(meta["mag_bias"])

        # Rebuild the main processing buffer array
        for s in samples:
            accel = np.array(s["accel"], dtype=float)
            gyro  = np.array(s["gyro"],  dtype=float)
            quat  = np.array(s["quat"],  dtype=float)
            mag   = np.array(s.get("mag", [0.0, 0.0, 0.0]), dtype=float)  # zero-fill for older files saved before mag support
            ts    = float(s["timestamp"])
            new_buffer.append((accel, gyro, mag, quat, ts))

    # 4. Update Global State
    if len(new_buffer) == 0:
        print("⚠ Selected file contains no readable data samples.")
        update_fig_status("⚠ File contains no data", success=False)
        return

    with data_lock:
        recording_buffer = new_buffer

    if is_comparison_mode:
            rebuild_standard_layout()

    # Clear state flags to allow clean data playback recalculation
    is_recording  = False
    is_calibrating = False
    is_animating  = False
    animation_frame = 0
    processed_trajectory  = None
    processed_quaternions = None

    print(f"\nLoaded {len(new_buffer)} samples ({meta.get('duration_s', '?')}s) from {selected_filename}")
    print("   Biases set. Running x-IMU filter algorithm...")
    
    # 5. Visual Feedback: Show clean confirmation text directly on the plot
    update_fig_status(f"Loaded {selected_filename} successfully!", success=True)
    
    # Kick off tracking equations calculation
    trajectory, quats = estimators[current].estimate(recording_buffer)

    processed_trajectory = trajectory
    processed_quaternions = quats

    animation_frame = 0
    is_animating = True

def parse_and_prepare_vicon_data(filepath):
    """
    Parses Vicon data recorded at 100Hz.
    Normalizes tracking positions to place the first frame at the origin (0,0,0).
    """
    global processed_trajectory, processed_quaternions, is_animating, animation_frame
    
    frames = []
    quaternions = []
    positions = []
    
    # Read row data out of the Vicon file structure
    with open(filepath, 'r', encoding='utf-8-sig') as f:
        lines = f.readlines()
        
    # Find where the data actually starts (skipping headers)
    data_start_idx = None
    for idx, line in enumerate(lines):
        if line.startswith("Frame,Sub Frame"):
            # The data rows generally begin 2 lines after this header row definition
            data_start_idx = idx + 2
            break
            
    if data_start_idx is None:
        print("Could not parse Vicon layout — columns header line missing.")
        return

    for line in lines[data_start_idx:]:
        tokens = line.strip().split(',')
        if len(tokens) < 9 or not tokens[0].strip():
            continue # Skip blank lines or short padding trailers
            
        try:
            # Vicon columns: Frame, Sub Frame, RX, RY, RZ, RW, TX, TY, TZ
            frame_num = int(tokens[0])
            rx = float(tokens[2])
            ry = float(tokens[3])
            rz = float(tokens[4])
            rw = float(tokens[5])
            tx = float(tokens[6])
            ty = float(tokens[7])
            tz = float(tokens[8])
            
            frames.append(frame_num)
            quaternions.append([rw, rx, ry, rz])  # Saved as standard [W, X, Y, Z] format
            positions.append([tx, ty, tz])
        except ValueError:
            continue # Safely skip remaining text description lines

    if not positions:
        print("No matching numeric telemetry fields found in file.")
        return

    # Convert to arrays for calculations
    pos_arr = np.array(positions)       # Shape: (N, 3)
    quat_arr = np.array(quaternions)     # Shape: (N, 4)

    # 1. Zero out position to make the initial capture sequence start at the origin
    initial_position = pos_arr[0, :]
    normalized_positions = pos_arr - initial_position

    # Optional: Convert mm measurements to meters if your visual environment prefers SI units
    normalized_positions = normalized_positions / 1000.0

    # 2. Derive 100Hz timestamps using sequential Vicon sample frame offsets (dt = 0.01s)
    # vicon_timestamps = np.array([f * 0.01 for f in range(len(frames))])

    # 3. Inject datasets safely into your global animation reference pipelines
    with data_lock:
        processed_trajectory = normalized_positions  # (N, 3) matrix mapping paths
        processed_quaternions = quat_arr             # (N, 4) orientation structures
        
        # Reset visual framework to point 0
        animation_frame = 0
        is_animating = True

    print(f"Successfully extracted {len(normalized_positions)} Vicon simulation ticks.")
    print("▶ Ready to play: press your standard playback buttons to start tracking viewer output.")

# ==========================================
# SERIAL RECEIVER 
# ==========================================
def serial_reader():
    global is_calibrating, is_recording, gyro_bias, accel_bias, mag_bias
    
    print(f"Attempting to open {SERIAL_PORT} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        ser.flushInput()
        print(f"✓ Connected to {SERIAL_PORT}")
    except Exception as e:
        print(f"Serial Error: Could not open port {SERIAL_PORT}. Is it in use? {e}")
        return

    print("Calibrating... keep device still")
    
    while True:
        try:
            if ser.in_waiting > 0:
                data = ser.readline()
                line = data.decode('utf-8', errors='ignore').strip()
                parsed = parse_packet(line)
                if parsed is None:
                    continue
                
                accel_g, gyro_dps, mag_raw, quat_raw = parsed
                timestamp = time.time()
                
                if is_calibrating:
                    calibration_buffer_accel.append(accel_g)
                    calibration_buffer_gyro.append(gyro_dps)
                    calibration_buffer_mag.append(mag_raw)
                    
                    if len(calibration_buffer_accel) >= CALIBRATION_SAMPLES:
                        avg_accel = np.mean(calibration_buffer_accel, axis=0)
                        avg_gyro = np.mean(calibration_buffer_gyro, axis=0)
                        avg_mag = np.mean(calibration_buffer_mag, axis=0)
                        gyro_bias = avg_gyro
                        accel_bias = avg_accel - np.array([0.0, 0.0, 1.0])
                        mag_bias = avg_mag  # simple hard-iron estimate from a stationary hold,
                                            # not a full rotate-through-all-orientations calibration
                        is_calibrating = False
                        print(f"\n{'='*60}")
                        print("✓ Calibration complete")
                        print(f"Accel: {avg_accel} | Bias: {accel_bias}")
                        print(f"Gyro bias: {avg_gyro} deg/s")
                        print(f"Mag bias: {avg_mag}")
                        print(f"{'='*60}\n")
                        
                        is_recording = True
                        print("Recording started automatically... Press 'T' to stop\n")
                    continue
                
                if is_recording:
                    with data_lock:
                        if len(recording_buffer) < MAX_RECORD_SAMPLES:
                            recording_buffer.append((accel_g, gyro_dps, mag_raw, quat_raw, timestamp))
            else:
                time.sleep(0.001)
        
        except Exception as e:
            print(f"Data Read Error: {e}")

def run_multi_model_comparison(gt_positions):
    """Processes loaded sensor data with all registered models & prepares benchmarking suite."""
    global is_comparison_mode, comparison_results, view_mode, animation_frame, is_animating
    
    print("\n" + "="*65)
    print("🏆 Initializing Multi-Model Benchmarking Evaluation...")
    print("="*65)
    
    is_comparison_mode = True
    view_mode = 0  # Default to 3D View
    comparison_results = {}
    
    gt_arr = np.array(gt_positions)
    gt_arr = gt_arr - gt_arr[0]
    
    # Store reference Ground Truth
    comparison_results["Ground Truth"] = {
        "pos": gt_arr,
        "quat": np.array([s[3] for s in recording_buffer]),
        "error": np.zeros(len(gt_arr))
    }
    
    # Run estimators
    for name, estimator in comparison_models.items():
        if name == "Ground Truth":
            continue
        if estimator is None:
            continue
            
        print(f"Executing: {name}...")
        pos, quat = estimator.estimate(recording_buffer)
        if pos is not None:
            pos = pos - pos[0]
        
        if pos is not None:
            # Match lengths if model predictions mismatch due to sliding windows
            if len(pos) < len(gt_arr):
                pad_len = len(gt_arr) - len(pos)
                pos = np.pad(pos, ((0, pad_len), (0, 0)), mode='edge')
                quat = np.pad(quat, ((0, pad_len), (0, 0)), mode='edge')
            elif len(pos) > len(gt_arr):
                pos = pos[:len(gt_arr)]
                quat = quat[:len(gt_arr)]
                
            # Calculate Euclidean Tracking Drift
            err = np.linalg.norm(pos - gt_arr, axis=1)
            comparison_results[name] = {
                "pos": pos,
                "quat": quat,
                "error": err
            }
            print(f"   ✓ Success! Mean ATE: {np.mean(err):.3f} m | Max Drift: {np.max(err):.3f} m")
        else:
            print(f"   Execution failed or PyTorch missing.")
            
    animation_frame = 0
    is_animating = True
    rebuild_comparison_layout()
    
    update_fig_status("🏆 Synced comparison suite generated!", success=True)

def rebuild_standard_layout():
    """Restores the original 4-view dashboard with a single model active."""
    global ax_3d, ax_top, ax_side, ax_front, line_3d_proc, imu_box_3d
    global line_top_proc, line_side_proc, line_front_proc
    global imu_patch_top, imu_patch_side, imu_patch_front
    global quiver_x, quiver_y, quiver_z, status_text, is_comparison_mode
    
    is_comparison_mode = False
    fig.clear()
    
    ax_3d = fig.add_subplot(221, projection='3d')
    ax_3d.set_xlabel('X (m)')
    ax_3d.set_ylabel('Y (m)')
    ax_3d.set_zlabel('Z (m)')
    ax_3d.set_title('3D Trajectory')
    ax_3d.grid(True, alpha=0.3)

    ax_top = fig.add_subplot(222)
    ax_top.set_xlabel('X (m)')
    ax_top.set_ylabel('Y (m)')
    ax_top.set_title('Top View (XY)')
    ax_top.grid(True, alpha=0.3)
    ax_top.set_aspect('equal')

    ax_side = fig.add_subplot(223)
    ax_side.set_xlabel('X (m)')
    ax_side.set_ylabel('Z (m)')
    ax_side.set_title('Side View (XZ)')
    ax_side.grid(True, alpha=0.3)
    ax_side.set_aspect('equal')

    ax_front = fig.add_subplot(224)
    ax_front.set_xlabel('Y (m)')
    ax_front.set_ylabel('Z (m)')
    ax_front.set_title('Front View (YZ)')
    ax_front.grid(True, alpha=0.3)
    ax_front.set_aspect('equal')

    line_3d_proc, = ax_3d.plot([], [], [], 'b-', linewidth=2, label='Trajectory')
    
    _dummy_verts = [np.zeros((4, 3))] * 6
    imu_box_3d = Poly3DCollection(_dummy_verts, alpha=0.85,
                                   facecolor=_FACE_COLORS, edgecolor='#220000', linewidth=0.8)
    ax_3d.add_collection3d(imu_box_3d)

    quiver_x = ax_3d.quiver([], [], [], [], [], [], color='red', arrow_length_ratio=0.3, linewidth=2)
    quiver_y = ax_3d.quiver([], [], [], [], [], [], color='green', arrow_length_ratio=0.3, linewidth=2)
    quiver_z = ax_3d.quiver([], [], [], [], [], [], color='blue', arrow_length_ratio=0.3, linewidth=2)

    line_top_proc, = ax_top.plot([], [], 'b-', linewidth=2)
    line_side_proc, = ax_side.plot([], [], 'b-', linewidth=2)
    line_front_proc, = ax_front.plot([], [], 'b-', linewidth=2)

    _rect_dummy = np.zeros((4, 2))
    imu_patch_top   = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
    imu_patch_side  = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
    imu_patch_front = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
    ax_top.add_patch(imu_patch_top)
    ax_side.add_patch(imu_patch_side)
    ax_front.add_patch(imu_patch_front)
    
    ax_3d.scatter([0], [0], [0], c='green', s=150, marker='*', label='Origin')
    ax_top.scatter([0], [0], c='green', s=150, marker='*')
    ax_side.scatter([0], [0], c='green', s=150, marker='*')
    ax_front.scatter([0], [0], c='green', s=150, marker='*')

    ax_3d.legend(loc='upper right', fontsize=8)
    status_text = None
    plt.tight_layout()
    fig.canvas.draw_idle()

def rebuild_comparison_layout():
    """Dynamically builds a grid of subplots for multi-model benchmark evaluation."""
    global comparison_axes, comparison_lines, comparison_quivers
    fig.clear()
    
    comparison_axes = {}
    comparison_lines = {}
    comparison_quivers = {name: [] for name in comparison_models}
    
    grid_locs = [221, 222, 223, 224]
    mode_text = view_modes_names[view_mode]
    fig.suptitle(f"Multi-Model Benchmarking ({mode_text})", fontsize=14, fontweight='bold', color='purple')
    
    # ---------------------------------------------------------
    # Mode 6: Metric Table View
    # ---------------------------------------------------------
    if view_mode == 6:
        ax = fig.add_subplot(111)
        ax.axis('off') 
        
        gt_data = comparison_results.get("Ground Truth")
        ximu_data = comparison_results.get("Double Integration (XIMU)")
        tcn_data = comparison_results.get("TCN Estimator")
        hybrid_tcn_data = comparison_results.get("Hybrid TCN Estimator")
        
        if gt_data is not None and ximu_data is not None and tcn_data is not None:
            ximu_errors = ximu_data["error"]
            tcn_errors = tcn_data["error"]
            hybrid_tcn_errors = hybrid_tcn_data["error"]
            
            table_data = [
                ["Root Mean Square Error (RMSE)", f"{np.sqrt(np.mean(ximu_errors**2)):.4f} m", f"{np.sqrt(np.mean(tcn_errors**2)):.4f} m", f"{np.sqrt(np.mean(hybrid_tcn_errors**2)):.4f} m"],
                ["Mean Absolute Error (MAE)", f"{np.mean(ximu_errors):.4f} m", f"{np.mean(tcn_errors):.4f} m", f"{np.mean(hybrid_tcn_errors):.4f} m"],
                ["Maximum Error (Worst Case)", f"{np.max(ximu_errors):.4f} m", f"{np.max(tcn_errors):.4f} m", f"{np.max(hybrid_tcn_errors):.4f} m"],
                ["Final Drift (Terminal Error)", f"{ximu_errors[-1]:.4f} m", f"{tcn_errors[-1]:.4f} m", f"{hybrid_tcn_errors[-1]:.4f} m"],
                ["Total Samples Evaluated", f"{len(ximu_errors)}", f"{len(tcn_errors)}", f"{len(hybrid_tcn_errors)}"]
            ]
        else:
            table_data = [["No Comparison Data Loaded", "-", "-", "-"]] * 5
            
        col_labels = ["Evaluation Metric", "Double Integration (XIMU)", "TCN Estimator", "Hybrid TCN Estimator"]
        
        metric_table = ax.table(
            cellText=table_data,
            colLabels=col_labels,
            loc='center',
            cellLoc='center',
            colWidths=[0.4, 0.30, 0.25, 0.25]
        )
        
        metric_table.auto_set_font_size(False)
        metric_table.set_fontsize(11)
        metric_table.scale(1.15, 2.6)

        ximu_color = get_model_color("Double Integration (XIMU)")
        tcn_color = get_model_color("TCN Estimator")
        hybrid_tcn_color = get_model_color("Hybrid TCN Estimator")

        for (row, col), cell in metric_table.get_celld().items():
            cell.set_edgecolor("#BFC9CA")
            cell.set_linewidth(0.8)
            if row == 0:
                cell.set_facecolor("#2C3E50")
                cell.set_text_props(weight='bold', fontsize=12)
                if col == 0: cell.get_text().set_color("white")
                elif col == 1: cell.get_text().set_color(ximu_color)
                elif col == 2: cell.get_text().set_color(tcn_color)
                elif col == 3: cell.get_text().set_color(hybrid_tcn_color)
            elif col == 0:
                cell.set_facecolor("#F4F6F6")
                cell.set_text_props(weight='bold', ha='left')
            else:
                if row % 2 == 0: cell.set_facecolor("#FBFCFC")
                else: cell.set_facecolor("white")
                
        ax.set_title("Trajectory Estimation Performance Comparison", fontsize=16, weight='bold', pad=20)
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.canvas.draw_idle()
        return
    
    # ---------------------------------------------------------
    # Mode 1: Combined 3D View (Single Full Window Axis)
    # ---------------------------------------------------------
    if view_mode == 1:
        ax = fig.add_subplot(111, projection='3d')
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.set_zlabel('Z (m)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.scatter([0], [0], [0], c='green', s=150, marker='*', label='Origin', zorder=10)
        
        for name in comparison_models:
            comparison_axes[name] = ax
            line, = ax.plot([], [], [], color=get_model_color(name), linewidth=2, label=name)
            comparison_lines[name] = line
            
        ax.legend(loc='upper right', fontsize=10)
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.canvas.draw_idle()
        return
    
    # ---------------------------------------------------------
    # Mode 3: Combined 2D Top-Down View (Single Full Window Axis)
    # ---------------------------------------------------------
    if view_mode == 3:
        ax = fig.add_subplot(111)
        ax.set_xlabel('X (m)', fontsize=10)
        ax.set_ylabel('Y (m)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        ax.scatter([0], [0], c='green', s=150, marker='*', label='Origin', zorder=10)
        
        for name in comparison_models:
            comparison_axes[name] = ax
            line, = ax.plot([], [], color=get_model_color(name), linewidth=2, label=name)
            comparison_lines[name] = line
            
        ax.legend(loc='upper right', fontsize=10)
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        fig.canvas.draw_idle()
        return
    
    # ---------------------------------------------------------
    # Grid Layout Panel Loop: Modes 0 (3D), 2 (2D XY), 4 (Z vs T), 5 (Err vs T)
    # ---------------------------------------------------------
    for idx, (name, estimator) in enumerate(comparison_models.items()):
        loc = grid_locs[idx]
        
        if view_mode == 0:  # Individual 3D Layout Panel Grid
            ax = fig.add_subplot(loc, projection='3d')
            ax.set_xlabel('X (m)', fontsize=8)
            ax.set_ylabel('Y (m)', fontsize=8)
            ax.set_zlabel('Z (m)', fontsize=8)
        else:               # Individual 2D Panel Grid Options
            ax = fig.add_subplot(loc)
            if view_mode == 2:    # 2D Top-Down Grid Layout (XY)
                ax.set_xlabel('X (m)', fontsize=8)
                ax.set_ylabel('Y (m)', fontsize=8)
                ax.set_aspect('equal')
            elif view_mode == 4:  # Height Profile over Runtime Axis (Z vs Time)
                ax.set_xlabel('Time (s)', fontsize=8)
                ax.set_ylabel('Z Position (m)', fontsize=8)
            elif view_mode == 5:  # Drift Metrics over Runtime Axis (Error vs Time)
                ax.set_xlabel('Time (s)', fontsize=8)
                ax.set_ylabel('Error (m)', fontsize=8)
                
        ax.set_title(name, fontsize=10, fontweight='bold', color=get_model_color(name))
        ax.grid(True, alpha=0.3)
        comparison_axes[name] = ax
        
        if view_mode == 0:
            line, = ax.plot([], [], [], color=get_model_color(name), linewidth=2)
        else:
            line, = ax.plot([], [], color=get_model_color(name), linewidth=2)
        comparison_lines[name] = line
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.canvas.draw_idle()

# ==========================================
# VISUALIZATION SETUP
# ==========================================
fig = plt.figure(figsize=(14, 10))
fig.suptitle("x-IMU Motion Tracking", fontsize=16, fontweight='bold')

ax_3d = fig.add_subplot(221, projection='3d')
ax_3d.set_xlabel('X (m)')
ax_3d.set_ylabel('Y (m)')
ax_3d.set_zlabel('Z (m)')
ax_3d.set_title('3D Trajectory')
ax_3d.grid(True, alpha=0.3)

ax_top = fig.add_subplot(222)
ax_top.set_xlabel('X (m)')
ax_top.set_ylabel('Y (m)')
ax_top.set_title('Top View (XY)')
ax_top.grid(True, alpha=0.3)
ax_top.set_aspect('equal')

ax_side = fig.add_subplot(223)
ax_side.set_xlabel('X (m)')
ax_side.set_ylabel('Z (m)')
ax_side.set_title('Side View (XZ)')
ax_side.grid(True, alpha=0.3)
ax_side.set_aspect('equal')

ax_front = fig.add_subplot(224)
ax_front.set_xlabel('Y (m)')
ax_front.set_ylabel('Z (m)')
ax_front.set_title('Front View (YZ)')
ax_front.grid(True, alpha=0.3)
ax_front.set_aspect('equal')

line_3d_proc, = ax_3d.plot([], [], [], 'b-', linewidth=2, label='Trajectory')

IMU_L, IMU_W, IMU_H = 0.12, 0.06, 0.02

def _imu_box_corners():
    l, w, h = IMU_L / 2, IMU_W / 2, IMU_H / 2
    return np.array([
        [-l, -w, -h], [ l, -w, -h], [ l,  w, -h], [-l,  w, -h],
        [-l, -w,  h], [ l, -w,  h], [ l,  w,  h], [-l,  w,  h],
    ])

_BOX_FACES = [
    [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
    [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4],
]
_FACE_COLORS = ['#CC2222', '#FF4444', '#994444', '#BB3333', '#AA2222', '#DD3333']

_dummy_verts = [np.zeros((4, 3))] * 6
imu_box_3d = Poly3DCollection(_dummy_verts, alpha=0.85,
                               facecolor=_FACE_COLORS, edgecolor='#220000', linewidth=0.8)
ax_3d.add_collection3d(imu_box_3d)

quiver_x = ax_3d.quiver([], [], [], [], [], [], color='red', arrow_length_ratio=0.3, linewidth=2)
quiver_y = ax_3d.quiver([], [], [], [], [], [], color='green', arrow_length_ratio=0.3, linewidth=2)
quiver_z = ax_3d.quiver([], [], [], [], [], [], color='blue', arrow_length_ratio=0.3, linewidth=2)

line_top_proc, = ax_top.plot([], [], 'b-', linewidth=2)
line_side_proc, = ax_side.plot([], [], 'b-', linewidth=2)
line_front_proc, = ax_front.plot([], [], 'b-', linewidth=2)

_rect_dummy = np.zeros((4, 2))
imu_patch_top   = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
imu_patch_side  = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
imu_patch_front = MplPolygon(_rect_dummy, closed=True, facecolor='#CC2222', edgecolor='#220000', linewidth=1.2, alpha=0.85, zorder=5)
ax_top.add_patch(imu_patch_top)
ax_side.add_patch(imu_patch_side)
ax_front.add_patch(imu_patch_front)


def _update_imu_visuals(pos, quat):
    R = quaternion_to_rotation_matrix(quat)
    corners_local = _imu_box_corners()
    corners_world = (R @ corners_local.T).T + pos

    face_verts = [corners_world[face] for face in _BOX_FACES]
    imu_box_3d.set_verts(face_verts)

    def _hull_poly(pts2d):
        if len(pts2d) < 3: return pts2d
        try:
            hull = ConvexHull(pts2d)
            return pts2d[hull.vertices]
        except Exception:
            return pts2d

    top_pts   = _hull_poly(corners_world[:, [0, 1]])
    side_pts  = _hull_poly(corners_world[:, [0, 2]])
    front_pts = _hull_poly(corners_world[:, [1, 2]])

    imu_patch_top.set_xy(top_pts)
    imu_patch_side.set_xy(side_pts)
    imu_patch_front.set_xy(front_pts)

ax_3d.scatter([0], [0], [0], c='green', s=150, marker='*', label='Origin')
ax_top.scatter([0], [0], c='green', s=150, marker='*')
ax_side.scatter([0], [0], c='green', s=150, marker='*')
ax_front.scatter([0], [0], c='green', s=150, marker='*')

ax_3d.legend(loc='upper right', fontsize=8)
plt.tight_layout()


def update_plot(frame):
    global processed_trajectory, processed_quaternions, is_animating, animation_frame
    global quiver_x, quiver_y, quiver_z

    if is_comparison_mode:
        if len(comparison_results) == 0 or view_mode == 6:
            return []
        
        total_samples = len(comparison_results["Ground Truth"]["pos"])
        
        if is_animating:
            samples_per_frame = int((ANIMATION_INTERVAL / 1000.0) * SAMPLE_RATE * ANIMATION_SPEED)
            animation_frame += max(1, samples_per_frame)
            if animation_frame >= total_samples:
                animation_frame = total_samples - 1
                is_animating = False
                print("✓ Multi-Model Animation playback complete.")
                
        t_arr = np.array([s[4] for s in recording_buffer])
        t_arr = t_arr - t_arr[0]
        t_slice = t_arr[:animation_frame+1]
            
        # Redraw operational pipelines inside subplots synchronously
        for name, data in comparison_results.items():
            pos = data["pos"]
            quat = data["quat"]
            err = data["error"]
            
            slice_pos = pos[:animation_frame+1]
            slice_err = err[:animation_frame+1]
            
            line = comparison_lines[name]
            ax = comparison_axes[name]
            
            if view_mode in [0, 1]:  # Spatial 3D Calculations
                line.set_data(slice_pos[:, 0], slice_pos[:, 1])
                line.set_3d_properties(slice_pos[:, 2])
                
                for q_obj in comparison_quivers[name]:
                    try: q_obj.remove()
                    except: pass
                comparison_quivers[name].clear()
                
                if len(slice_pos) > 0:
                    cur_pos = slice_pos[-1]
                    cur_quat = quat[animation_frame]
                    R = quaternion_to_rotation_matrix(cur_quat)
                    axis_length = 0.15
                    qx = ax.quiver(cur_pos[0], cur_pos[1], cur_pos[2], R[0,0]*axis_length, R[1,0]*axis_length, R[2,0]*axis_length, color='red', linewidth=1.2)
                    qy = ax.quiver(cur_pos[0], cur_pos[1], cur_pos[2], R[0,1]*axis_length, R[1,1]*axis_length, R[2,1]*axis_length, color='green', linewidth=1.2)
                    qz = ax.quiver(cur_pos[0], cur_pos[1], cur_pos[2], R[0,2]*axis_length, R[1,2]*axis_length, R[2,2]*axis_length, color='blue', linewidth=1.2)
                    comparison_quivers[name].extend([qx, qy, qz])
                    
            elif view_mode in [2, 3]:  # Top-Down 2D Paths
                line.set_data(slice_pos[:, 0], slice_pos[:, 1])
            elif view_mode == 4:     # Altitude Tracking View
                line.set_data(t_slice, slice_pos[:, 2])
            elif view_mode == 5:     # Drift Tracking Metrics
                line.set_data(t_slice, slice_err)
                
            # Autoscale Window Limits for non-combined grid modes (0, 2, 4, 5)
            if len(slice_pos) > 0:
                if view_mode == 0:
                    margin = 0.25
                    xmin, xmax = min(slice_pos[:,0].min()-margin, -0.1), max(slice_pos[:,0].max()+margin, 0.1)
                    ymin, ymax = min(slice_pos[:,1].min()-margin, -0.1), max(slice_pos[:,1].max()+margin, 0.1)
                    zmin, zmax = min(slice_pos[:,2].min()-margin, -0.1), max(slice_pos[:,2].max()+margin, 0.1)
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                    ax.set_zlim(zmin, zmax)
                elif view_mode == 2:
                    margin = 0.25
                    xmin, xmax = min(slice_pos[:,0].min()-margin, -0.1), max(slice_pos[:,0].max()+margin, 0.1)
                    ymin, ymax = min(slice_pos[:,1].min()-margin, -0.1), max(slice_pos[:,1].max()+margin, 0.1)
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                elif view_mode == 4:
                    ax.set_xlim(0, max(t_arr[-1], 0.1))
                    ax.set_ylim(pos[:, 2].min() - 0.1, pos[:, 2].max() + 0.1)
                elif view_mode == 5:
                    ax.set_xlim(0, max(t_arr[-1], 0.1))
                    all_max_err = max([np.max(d["error"]) for d in comparison_results.values()])
                    ax.set_ylim(-0.02, all_max_err + 0.1)
        
        # Autoscale Window Limits for Combined views (1 & 3)
        if view_mode in [1, 3]:
            all_xs, all_ys, all_zs = [], [], []
            for name, data in comparison_results.items():
                slice_pos = data["pos"][:animation_frame+1]
                if len(slice_pos) > 0:
                    all_xs.extend(slice_pos[:, 0])
                    all_ys.extend(slice_pos[:, 1])
                    all_zs.extend(slice_pos[:, 2])
            if all_xs:
                all_xs, all_ys, all_zs = np.array(all_xs), np.array(all_ys), np.array(all_zs)
                margin = 0.25
                xmin, xmax = min(all_xs.min() - margin, -0.1), max(all_xs.max() + margin, 0.1)
                ymin, ymax = min(all_ys.min() - margin, -0.1), max(all_ys.max() + margin, 0.1)
                zmin, zmax = min(all_zs.min() - margin, -0.1), max(all_zs.max() + margin, 0.1)
                
                shared_ax = list(comparison_axes.values())[0]
                shared_ax.set_xlim(xmin, xmax)
                shared_ax.set_ylim(ymin, ymax)
                if view_mode == 1:  # Protect against calling set_zlim on flat 2D Axes
                    shared_ax.set_zlim(zmin, zmax)
                    
        return list(comparison_lines.values())

    # --- Standalone Live Telemetry / Recording Plot Rendering ---
    if is_calibrating:
        status = f"CALIBRATING... ({len(calibration_buffer_accel)}/{CALIBRATION_SAMPLES})"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='orange')
    elif is_recording:
        duration = len(recording_buffer) / SAMPLE_RATE
        status = f"RECORDING... {duration:.1f}s ({len(recording_buffer)} samples)"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='red')
    elif is_animating and processed_trajectory is not None:
        progress = (animation_frame / len(processed_trajectory)) * 100
        time_elapsed = animation_frame / SAMPLE_RATE
        status = f"▶ PLAYBACK | {progress:.1f}% | {time_elapsed:.2f}s"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='blue')
    elif processed_trajectory is not None:
        final_pos = processed_trajectory[-1]
        status = f"✓ Complete | Pos: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}] m"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='green')
    else:
        fig.suptitle("Ready - Press 'R' to record or 'N' to load flight data", fontsize=14, fontweight='bold', color='blue')
    
    current_quat = None
    if is_animating and processed_trajectory is not None:
        samples_per_frame = int((ANIMATION_INTERVAL / 1000.0) * SAMPLE_RATE * ANIMATION_SPEED)
        animation_frame += max(1, samples_per_frame)
        if animation_frame >= len(processed_trajectory):
            animation_frame = len(processed_trajectory) - 1
            is_animating = False
            print("✓ Animation complete (Press 'T' to replay anytime)\n")
        
        xs = processed_trajectory[:animation_frame+1, 0]
        ys = processed_trajectory[:animation_frame+1, 1]
        zs = processed_trajectory[:animation_frame+1, 2]
        current_quat = processed_quaternions[animation_frame]
    elif processed_trajectory is not None and len(processed_trajectory) > 0:
        xs = processed_trajectory[:, 0]
        ys = processed_trajectory[:, 1]
        zs = processed_trajectory[:, 2]
        current_quat = processed_quaternions[-1]
    else:
        xs, ys, zs = np.array([]), np.array([]), np.array([])
    
    if len(xs) > 0:
        line_3d_proc.set_data(xs, ys)
        line_3d_proc.set_3d_properties(zs)

        if current_quat is not None:
            cur_pos = np.array([xs[-1], ys[-1], zs[-1]])
            _update_imu_visuals(cur_pos, current_quat)

            R = quaternion_to_rotation_matrix(current_quat)
            axis_length = 0.3
            quiver_x.remove()
            quiver_y.remove()
            quiver_z.remove()
            x_axis = R[:, 0] * axis_length
            y_axis = R[:, 1] * axis_length
            z_axis = R[:, 2] * axis_length
            quiver_x = ax_3d.quiver(cur_pos[0], cur_pos[1], cur_pos[2], x_axis[0], x_axis[1], x_axis[2], color='red', linewidth=2.5, alpha=0.9)
            quiver_y = ax_3d.quiver(cur_pos[0], cur_pos[1], cur_pos[2], y_axis[0], y_axis[1], y_axis[2], color='green', linewidth=2.5, alpha=0.9)
            quiver_z = ax_3d.quiver(cur_pos[0], cur_pos[1], cur_pos[2], z_axis[0], z_axis[1], z_axis[2], color='blue', linewidth=2.5, alpha=0.9)

        line_top_proc.set_data(xs, ys)
        line_side_proc.set_data(xs, zs)
        line_front_proc.set_data(ys, zs)
        
        margin = 0.3
        x_min, x_max = min(xs.min() - margin, -0.2), max(xs.max() + margin, 0.2)
        y_min, y_max = min(ys.min() - margin, -0.2), max(ys.max() + margin, 0.2)
        z_min, z_max = min(zs.min() - margin, -0.2), max(zs.max() + margin, 0.2)
        
        ax_3d.set_xlim(x_min, x_max)
        ax_3d.set_ylim(y_min, y_max)
        ax_3d.set_zlim(z_min, z_max)
        ax_top.set_xlim(x_min, x_max)
        ax_top.set_ylim(y_min, y_max)
        ax_side.set_xlim(x_min, x_max)
        ax_side.set_ylim(z_min, z_max)
        ax_front.set_xlim(y_min, y_max)
        ax_front.set_ylim(z_min, z_max)
    
    return [line_3d_proc, imu_box_3d, line_top_proc, imu_patch_top, line_side_proc, imu_patch_side, line_front_proc, imu_patch_front]

def on_key(event):
    global is_recording, recording_buffer, processed_trajectory, processed_quaternions, is_animating, animation_frame
    global is_calibrating, calibration_buffer_accel, calibration_buffer_gyro, calibration_buffer_mag, gyro_bias, accel_bias
    global current
    
    if event.key in ['r', 'R']:
        if is_comparison_mode:
            rebuild_standard_layout()
        if is_calibrating:
            print("⚠ Still calibrating...")
            return
        if is_recording:
            print("⚠ Already recording")
            return
        
        with data_lock:
            recording_buffer.clear()
        processed_trajectory = None
        processed_quaternions = None
        is_animating = False
        animation_frame = 0
        calibration_buffer_accel.clear()
        calibration_buffer_gyro.clear()
        calibration_buffer_mag.clear()
        is_calibrating = True
        print("\nRecalibrating... keep device still")
        print(f"Will start recording automatically after calibration ({CALIBRATION_SAMPLES} samples)\n")
    
    elif event.key in ['t', 'T']:
        if is_recording:
            is_recording = False
            print(f"\n⏹ Stopped ({len(recording_buffer)} samples)")
            trajectory, quats = estimators[current].estimate(recording_buffer)

            processed_trajectory = trajectory
            processed_quaternions = quats

            animation_frame = 0
            is_animating = True

        elif (processed_trajectory is not None or is_comparison_mode) and not is_animating:
            is_animating = True
            animation_frame = 0
            print("\n▶ Restarting playback...\n")

    elif event.key in ['m', 'M']:
        current = "tcn" if current == "ximu" else "ximu"
        print(f"\nSwitched estimator to: {current}\n")
        update_fig_status(f"Estimator switched to: {current}", success=True)

        if not is_recording and len(recording_buffer) > 0:
            trajectory, quats = estimators[current].estimate(recording_buffer)
            if trajectory is not None:
                processed_trajectory = trajectory
                processed_quaternions = quats
                animation_frame = 0
                is_animating = True

    elif event.key in ['c', 'C']:
        if is_comparison_mode:
            rebuild_standard_layout()
        with data_lock:
            recording_buffer.clear()
        processed_trajectory = None
        processed_quaternions = None
        is_recording = False
        is_animating = False
        animation_frame = 0
        print("\nCleared\n")

    elif event.key in ['j', 'J']:
        if is_recording:
            print("Still recording — press 'T' first to stop, then 'J' to save")
            return
        save_raw_data_to_file()

    elif event.key in ['n', 'N']:
        if is_recording:
            print("Stop recording first ('T') before loading")
            return
        
        global ani

        ani.event_source.stop()

        fig.canvas.manager.window.after(
            100,
            lambda: (
                load_raw_data_from_file(),
                ani.event_source.start()
            )
        )

    elif event.key in ['z', 'Z']:
        global view_mode
        if not is_comparison_mode:
            print("⚠ Comparison views are only available when comparing models via Synced CSV files.")
            return
        
        # Cycle through modes: 3D -> 2D XY -> Z vs T -> Error vs T
        view_mode = (view_mode + 1) % 7
        print(f"Cycling comparison view to: {view_modes_names[view_mode]}")
        update_fig_status(f"View: {view_modes_names[view_mode]}", success=True)
        
        # Re-grid subplots dynamically based on the updated viewing mode
        was_animating = is_animating
        is_animating = False
        
        rebuild_comparison_layout()
        is_animating = was_animating        

fig.canvas.mpl_connect('key_press_event', on_key)

fig.text(0.5, 0.01,
         "Press 'R' to Record  |  'T' to Stop & Process (or Replay)  |  'C' to Clear  |  'J' to Save JSON  |  'N' to Load JSON File",
         ha='center', fontsize=9, style='italic',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

server_thread = Thread(target=serial_reader, daemon=True)
server_thread.start()

ani = FuncAnimation(fig, update_plot, interval=ANIMATION_INTERVAL, blit=False, cache_frame_data=False)
plt.show()