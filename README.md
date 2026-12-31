# Deep Windowed Odometry: Relative Position from High-Frequency IMU Data

Estimating 3D motion from a low-cost IMU, without GPS, using Temporal Convolutional Networks (TCNs).

Built in **Python** with **PyTorch** and **Matplotlib**, with C++ firmware on an **ESP32**.

This project covers the full pipeline: **ESP32 firmware** that logs IMU data, **Vicon motion capture** for ground truth, **time synchronization** of the two streams, **model training and evaluation**, and **3D visualization** of the predicted trajectories.

## Motivation

In disaster environments, dust, debris and collapsed structures can block GPS. An inertial measurement unit (IMU) still works, but double-integrating its noisy acceleration makes position error grow rapidly. This project asks whether a neural network can learn better motion estimates from the raw sensor signals.

It is the tracking half of a larger research effort on a steerable, air-deployable sensor probe.

<p align="center">
  <img src="assets/gyro_controls.gif" alt="Probe wings responding to tilt" width="560"><br>
  <em>The sensor probe’s gyro-based wing control. The control library is not included in this repository.</em>
</p>

## Results

| Method | MAE (m) | RMSE (m) | Drift (m/s) |
|---|---|---|---|
| Naive double integration | 55.146 ± 87.543 | 64.790 ± 96.139 | 1.303 ± 1.946 |
| xIMU algorithm | 2.775 ± 1.201 | 5.642 ± 3.005 | 0.032 ± 0.018 |
| **TCN** | 2.113 ± 0.249 | 2.536 ± 0.296 | 0.016 ± 0.016 |
| **Hybrid TCN** | 2.268 ± 1.023 | 1.917 ± 1.377 | 0.018 ± 0.20 |

*Mean ± standard deviation across test runs.*

- Both TCN models scored better than the classical xIMU baseline on all three metrics.
- The standard TCN was the most consistent, with the smallest spread in MAE and RMSE.
- **The metrics don't tell the whole story.** Visualizing the trajectories shows that neither model yet follows the true path well. The standard TCN drifts vertically, and the hybrid model tends to under-predict motion, often staying still.

### All models vs. ground truth

<p align="center">
  <img src="assets/all_models.gif" alt="3D trajectories of ground truth, xIMU, TCN and Hybrid TCN" width="800"><br>
  <em>One test run: ground truth (black), xIMU (red), TCN (blue), Hybrid TCN (green).</em>
</p>

### TCN vs. double integration (xIMU)

<p align="center">
  <img src="assets/tcn_vs_ximu.gif" alt="3D trajectories of ground truth, xIMU and TCN" width="640"><br>
  <em>One test run: ground truth (black), xIMU (red), TCN (blue).</em>
</p>

## How It Works

```
ESP32 + 9-axis IMU ──► IMU log (100 Hz) ──┐
                                          ├─► Sync & merge ─► TCN training ─► 3D trajectory
Vicon motion capture ─► Ground truth ─────┘
```

### Hardware

- **ESP32** microcontroller, logging to internal flash
- **9-axis IMU** (accelerometer, gyroscope, magnetometer) with onboard quaternion estimation through an MPU9250 fusion library
- **12-camera Vicon Tracker** system for ground-truth position and orientation
- Custom tracking box holding the electronics and three reflective markers

<p align="center">
  <img src="assets/tracking_box.jpg" alt="ESP32 and IMU in a clear box with three reflective markers" width="420"><br>
  <em>Tracking box holding the ESP32 and IMU, with Vicon tracking markers.</em>
</p>

### Data synchronization

The ESP32 and Vicon clocks are independent, so `sync_core.py` aligns them:

1. Computes angular speed from both the gyroscope and the Vicon orientations.
2. Cross-correlates the two signals to estimate the time offset, with parabolic interpolation for sub-sample precision.
3. Checks for clock drift by comparing offsets from the first and second halves of each recording.
4. Resamples onto a shared 100 Hz timeline (linear interpolation for vectors, SLERP for quaternions).

**Before synchronization**

![Unsynced ground truth and IMU angular speed](assets/unsynced_data.png)

**After synchronization**

![Aligned ground truth and IMU angular speed](assets/synced_data.png)

### Dataset

105 synchronized trajectories:

| Type | Runs | Approx. length | Motion |
|---|---|---|---|
| Drop | 52 | ≤ 10 s | Freefall, mostly vertical |
| Throw | 19 | 60 s | Fast, dynamic 6-DOF motion |
| Cart | 13 | 90 s | Mostly planar |
| Walk | 11 | 90 s | Smooth 3D motion |
| Still | 10 | 90 s | Stationary, for bias and noise |

Data is split by whole recording, never by individual window, to prevent leakage between training and validation. Evaluation uses 5-fold session-level cross-validation.

### Models

**TCN (`PoseTCN`)**

- **Input:** 1 s windows (100 samples) with 12 channels: bias-corrected acceleration, angular rate, magnetic field, and the gravity direction in the body frame
- **Backbone:** 4 residual blocks of causal, dilated 1D convolutions (32 channels, kernel size 5), with a receptive field of 121 samples
- **Outputs:** relative displacement in the window's starting frame, and relative rotation as a unit quaternion
- **Loss:** Smooth L1 for position plus a quaternion inner-product loss (weight 0.2)
- **Training:** Adam, 100 epochs, batch size 64, noise and bias augmentation

Full trajectories are reconstructed by chaining the window predictions from a known starting pose.

**Hybrid TCN**

Adds classical inertial navigation steps around the network:

- Subtracts gravity from the accelerometer signal
- Corrects tilt using gravity as a reference when the sensor is stationary
- Applies a Zero-Velocity Update (ZUPT), forcing displacement to zero during detected still periods

**xIMU-assisted Hybrid TCN**

A second hybrid variant that uses the xIMU algorithm’s estimate to assist the network’s predictions. Its output is in `ximu_tcn_output/`; it is not part of the results table above.

## Repository Structure

```
.
├── Data/                  # IMU, Vicon ground truth, synced and drop-test data
├── assets/                # README images and GIFs
├── src/
│   ├── main.cpp           # ESP32 firmware: records and stores IMU data
│   ├── esp_reader.py      # Reads IMU logs from the ESP32 flash
│   ├── serial_comm.py     # Serial communication with the ESP32
│   ├── Data_Syncer/       # GT/IMU synchronization (core, batch, CLI, GUI)
│   ├── Models/
│   │   ├── TCN/           # Standard TCN
│   │   └── Hybrid_TCN/    # Physics-informed TCN
│   ├── 3D_Visual.py       # Matplotlib 3D trajectory visualizer
│   ├── 3D_Visual_V2.py    # Second version of the visualizer
│   └── ProbeVisuals.py    # Matplotlib visualizer for probe drop tests
├── tcn_output/            # TCN results
├── hybrid_tcn_output/     # Hybrid TCN results
├── ximu_tcn_output/       # xIMU-assisted Hybrid TCN results
├── include/
├── lib/
├── test/
├── playback_data.json     # Trajectory playback data
└── platformio.ini         # PlatformIO configuration
```

## Getting Started

**Requirements:** [PlatformIO](https://platformio.org/), Python 3, an ESP32 and a 9-axis IMU.

```bash
# Flash the firmware (from the repository root)
pio run --target upload

# Install the Python dependencies
pip install torch matplotlib numpy pandas scipy pyserial
```

Typical workflow:

1. Record a session with the ESP32 while Vicon captures ground truth.
2. Download the IMU log with `esp_reader.py`.
3. Merge it with the Vicon export using the tools in `src/Data_Syncer/`.
4. Train and evaluate with the scripts in `src/Models/`.
5. Inspect trajectories with the 3D visualizers.

## Related Hardware: Sensor Probe

The broader project includes a modular probe designed to be deployed from a fixed-wing UAV and to steer during descent. This repository includes the drop-test visualizer (`ProbeVisuals.py`). The probe's gyro control library is not included.

<p align="center">
  <img src="assets/probe_drop_test.png" alt="Front and top views of probe drop trajectories" width="800"><br>
  <em>Drop tests: straight drop (black) compared with pitched-wing drops in opposite directions (red and blue).</em>
</p>


## Future Work

- Collect a much larger and more varied dataset
- Further develop and benchmark the xIMU-assisted Hybrid TCN
- Reduce vertical drift without suppressing real motion
- Close the loop between position estimates and probe controls

## Acknowledgments

This material is based upon work supported by the National Science Foundation under Grant No. 2447596. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation.

Thank you to the NSF for funding and to the staff of the Coral Lab at Texas A&M University–Corpus Christi.
