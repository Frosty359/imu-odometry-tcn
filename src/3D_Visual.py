"""x-IMU Offline Motion Tracking - MATLAB Algorithm Implementation

Press 'R' to start recording
Press 'T' to stop and process with x-IMU algorithm
Press 'C' to clear
Press 'J' to save raw ESP32 data to JSON
Press 'N' to load a file via dialog and replay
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
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Polygon as MplPolygon
from threading import Thread, Lock
import time
from scipy import signal
from scipy.spatial import ConvexHull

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
gyro_bias = np.zeros(3)
accel_bias = np.zeros(3)
processed_trajectory = None
processed_quaternions = None
data_lock = Lock()
status_text = None 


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
    global recording_buffer, gyro_bias, accel_bias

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
                "quat_w", "quat_x", "quat_y", "quat_z",
                "gyro_bias_x", "gyro_bias_y", "gyro_bias_z",
                "accel_bias_x", "accel_bias_y", "accel_bias_z"
            ]

            # Convert numpy bias vectors to flat lists (defaulting to zero if unassigned)
            gb = gyro_bias.tolist() if hasattr(gyro_bias, 'tolist') else [0.0, 0.0, 0.0]
            ab = accel_bias.tolist() if hasattr(accel_bias, 'tolist') else [0.0, 0.0, 0.0]

            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                
                for entry in data_copy:
                    accel, gyro, quat, ts = entry
                    
                    row = [
                        float(ts),
                        float(accel[0]), float(accel[1]), float(accel[2]),
                        float(gyro[0]), float(gyro[1]), float(gyro[2]),
                        float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
                        gb[0], gb[1], gb[2],
                        ab[0], ab[1], ab[2]
                    ]
                    writer.writerow(row)
                    
        else:
            # --- 3. Save as JSON (Original Logic) ---
            serialisable = []
            for entry in data_copy:
                accel, gyro, quat, ts = entry
                serialisable.append({
                    "timestamp": float(ts),
                    "accel":     accel.tolist(),   
                    "gyro":      gyro.tolist(),    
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
                },
                "samples": serialisable,
            }

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

        print(f"\n💾 Saved {len(data_copy)} samples → {filepath}")
        update_fig_status(f"💾 Successfully saved to {filename}!", success=True)
        
    except Exception as e:
        print(f"❌ Save failed: {e}")
        update_fig_status(f"❌ Save failed: {e}", success=False)

def load_raw_data_from_file():
    """Prompt user via Tkinter popup for a file, load data (JSON or CSV) into recording_buffer, then auto-process."""
    global recording_buffer, gyro_bias, accel_bias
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
        print(f"❌ Graphical interface error: {e}")
        update_fig_status("❌ Popup window error", success=False)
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
                print(f"🎬 Detected Vicon Ground Truth File: {selected_filename}")
                parse_and_prepare_vicon_data(filepath)
                update_fig_status(f"Loaded Vicon {selected_filename} successfully!", success=True)
                return  # 🚀 IMPORTANT: Return early so it doesn't process as an IMU file!
                
            else:
                print(f"📦 Detected IMU telemetry file: {selected_filename}")
                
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
                        
                        # Helper lambda to process a row into the buffer
                        def parse_row(row):
                            accel = np.array([float(row["accel_x"]), float(row["accel_y"]), float(row["accel_z"])], dtype=float)
                            gyro  = np.array([float(row["gyro_x"]), float(row["gyro_y"]), float(row["gyro_z"])], dtype=float)
                            quat  = np.array([float(row["quat_w"]), float(row["quat_x"]), float(row["quat_y"]), float(row["quat_z"])], dtype=float)
                            ts    = float(row["timestamp"])
                            return (accel, gyro, quat, ts)

                        # Process the first row we peeked at, then loop through the rest
                        new_buffer.append(parse_row(first_row))
                        for row in reader:
                            new_buffer.append(parse_row(row))
                
                if len(new_buffer) > 0:
                    duration = new_buffer[-1][3] - new_buffer[0][3]
                    meta = {"duration_s": round(duration, 2)}

        except Exception as e:
            print(f"❌ CSV Load failed: {e}")
            update_fig_status("❌ CSV Load failed: Corrupted file", success=False)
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

        # Rebuild the main processing buffer array
        for s in samples:
            accel = np.array(s["accel"], dtype=float)
            gyro  = np.array(s["gyro"],  dtype=float)
            quat  = np.array(s["quat"],  dtype=float)
            ts    = float(s["timestamp"])
            new_buffer.append((accel, gyro, quat, ts))

    # 4. Update Global State
    if len(new_buffer) == 0:
        print("⚠ Selected file contains no readable data samples.")
        update_fig_status("⚠ File contains no data", success=False)
        return

    with data_lock:
        recording_buffer = new_buffer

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
    process_recorded_data()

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

def process_recorded_data():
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
    accel_array = np.array([s[0] for s in data])
    gyro_array = np.array([s[1] for s in data])
    quat_array = np.array([s[2] for s in data])  # BNO055 quaternions [w, x, y, z]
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
    
    processed_trajectory = pos
    processed_quaternions = quat
    is_animating = True
    animation_frame = 0
    
    print(f"\n{'='*60}")
    print(f"✓ Complete | Stationary: {100*np.sum(stat)/N:.0f}%")
    print(f"Final: [{pos[-1,0]:.3f}, {pos[-1,1]:.3f}, {pos[-1,2]:.3f}] m")
    print(f"Displacement: {np.max(np.linalg.norm(pos, axis=1)):.3f} m")
    print(f"Path: {np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)):.3f} m")
    print(f"{'='*60}\n")

# ==========================================
# SERIAL RECEIVER 
# ==========================================
def serial_reader():
    global is_calibrating, is_recording, gyro_bias, accel_bias
    
    print(f"Attempting to open {SERIAL_PORT} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        ser.flushInput()
        print(f"✓ Connected to {SERIAL_PORT}")
    except Exception as e:
        print(f"❌ Serial Error: Could not open port {SERIAL_PORT}. Is it in use? {e}")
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
                    
                    
                    if len(calibration_buffer_accel) >= CALIBRATION_SAMPLES:
                        avg_accel = np.mean(calibration_buffer_accel, axis=0)
                        avg_gyro = np.mean(calibration_buffer_gyro, axis=0)
                        gyro_bias = avg_gyro
                        accel_bias = avg_accel - np.array([0.0, 0.0, 1.0])
                        is_calibrating = False
                        print(f"\n{'='*60}")
                        print("✓ Calibration complete")
                        print(f"Accel: {avg_accel} | Bias: {accel_bias}")
                        print(f"Gyro bias: {avg_gyro} deg/s")
                        print(f"{'='*60}\n")
                        
                        is_recording = True
                        print("🔴 Recording started automatically... Press 'T' to stop\n")
                    continue
                
                if is_recording:
                    with data_lock:
                        if len(recording_buffer) < MAX_RECORD_SAMPLES:
                            recording_buffer.append((accel_g, gyro_dps, quat_raw, timestamp))
            else:
                time.sleep(0.001)
        
        except Exception as e:
            print(f"Data Read Error: {e}")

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
    
    if is_calibrating:
        status = f"CALIBRATING... ({len(calibration_buffer_accel)}/{CALIBRATION_SAMPLES})"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='orange')
    elif is_recording:
        duration = len(recording_buffer) / SAMPLE_RATE
        status = f"🔴 RECORDING... {duration:.1f}s ({len(recording_buffer)} samples)"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='red')
    elif is_animating and processed_trajectory is not None:
        progress = (animation_frame / len(processed_trajectory)) * 100
        time_elapsed = animation_frame / SAMPLE_RATE
        status = f"▶ PLAYBACK | {progress:.1f}% | {time_elapsed:.2f}s"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='blue')
    elif processed_trajectory is not None:
        final_pos = processed_trajectory[-1]
        quat = processed_quaternions[-1]
        status = f"✓ Complete | Pos: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}] m"
        fig.suptitle(status, fontsize=14, fontweight='bold', color='green')
    else:
        fig.suptitle("Ready - Press 'R' to record or 'L' to load flight data", fontsize=14, fontweight='bold', color='blue')
    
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
            global quiver_x, quiver_y, quiver_z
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
    global is_calibrating, calibration_buffer_accel, calibration_buffer_gyro, gyro_bias, accel_bias
    
    if event.key in ['r', 'R']:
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
        is_calibrating = True
        print("\n🔄 Recalibrating... keep device still")
        print(f"Will start recording automatically after calibration ({CALIBRATION_SAMPLES} samples)\n")
    
    elif event.key in ['t', 'T']:
        if is_recording:
            is_recording = False
            print(f"\n⏹ Stopped ({len(recording_buffer)} samples)")
            process_recorded_data()
        elif processed_trajectory is not None and not is_animating:
            is_animating = True
            animation_frame = 0
            print("\n▶ Restarting playback...\n")
    
    elif event.key in ['c', 'C']:
        with data_lock:
            recording_buffer.clear()
        processed_trajectory = None
        processed_quaternions = None
        is_recording = False
        is_animating = False
        animation_frame = 0
        print("\n🗑 Cleared\n")

    elif event.key in ['j', 'J']:
        if is_recording:
            print("⚠ Still recording — press 'T' first to stop, then 'J' to save")
            return
        save_raw_data_to_file()

    elif event.key in ['n', 'N']:
        if is_recording:
            print("⚠ Stop recording first ('T') before loading")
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
        

fig.canvas.mpl_connect('key_press_event', on_key)

fig.text(0.5, 0.01,
         "Press 'R' to Record  |  'T' to Stop & Process (or Replay)  |  'C' to Clear  |  'J' to Save JSON  |  'N' to Load JSON File",
         ha='center', fontsize=9, style='italic',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

server_thread = Thread(target=serial_reader, daemon=True)
server_thread.start()

ani = FuncAnimation(fig, update_plot, interval=ANIMATION_INTERVAL, blit=False, cache_frame_data=False)
plt.show()