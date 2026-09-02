import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

# =====================================================
# Folder containing the CSV files
# =====================================================
folder = r"/Users/frosty/Documents/PlatformIO/Projects/ESP32andIMU V2/Data/Probe Drop Test"

# =====================================================
# Find all CSV files
# =====================================================
csv_files = sorted(glob.glob(os.path.join(folder, "*.csv")))

# =====================================================
# Group files
# =====================================================
straight_files = []
xminus_files = []
xplus_files = []

for file in csv_files:
    name = os.path.basename(file).lower()

    if "straight" in name:
        straight_files.append(file)
    elif "x-" in name:
        xminus_files.append(file)
    elif "x+" in name:
        xplus_files.append(file)


# =====================================================
# Function to generate color shades
# =====================================================
def make_shades(base_color, n):
    """
    Returns n shades of a color.
    """
    if n == 1:
        return [base_color]

    base = np.array(to_rgb(base_color))
    shades = []

    # Mix with white to create distinguishable shades
    for t in np.linspace(0.25, 1.0, n):
        shades.append(tuple(base * t + (1 - t)))

    return shades


red_shades = make_shades("red", len(xminus_files))
blue_shades = make_shades("blue", len(xplus_files))

# =====================================================
# Create plots
# =====================================================
fig, (ax_front, ax_top) = plt.subplots(1, 2, figsize=(14, 7))

ax_front.set_title("Front View (X vs Z)")
ax_front.set_xlabel("X (mm)")
ax_front.set_ylabel("Z (mm)")
ax_front.grid(True)

ax_top.set_title("Top View (X vs Y)")
ax_top.set_xlabel("X (mm)")
ax_top.set_ylabel("Y (mm)")
ax_top.grid(True)


# =====================================================
# Function to read one trajectory
# =====================================================
def load_csv(csv_path):
    """
    Reads the motion capture CSV.
    """
    df = pd.read_csv(
        csv_path,
        skiprows=3,      # Skip metadata
        header=0
    )

    # Remove units row ("mm")
    df = df[pd.to_numeric(df["Frame"], errors="coerce").notna()]

    # Convert coordinates to numeric
    for col in ["TX", "TY", "TZ"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["TX", "TY", "TZ"])

    return df


# =====================================================
# Plot helper
# =====================================================
def plot_group(files, colors):
    for file, color in zip(files, colors):

        df = load_csv(file)

        # ------------------------------
        # Normalize trajectory so it
        # starts at the origin
        # ------------------------------
        x = df["TX"] - df["TX"].iloc[0]
        y = df["TY"] - df["TY"].iloc[0]
        z = df["TZ"] - df["TZ"].iloc[0]

        label = os.path.basename(file)

        # ---------- Front View (X,Z) ----------
        ax_front.plot(
            x,
            z,
            color=color,
            linewidth=2,
            label=label
        )

        # Start marker
        ax_front.plot(
            x.iloc[0],
            z.iloc[0],
            'go',
            markersize=8,
            markeredgecolor='black'
        )

        # ---------- Top View (X,Y) ----------
        ax_top.plot(
            x,
            y,
            color=color,
            linewidth=2,
            label=label
        )

        # Start marker
        ax_top.plot(
            x.iloc[0],
            y.iloc[0],
            'go',
            markersize=8,
            markeredgecolor='black'
        )

# Straight
plot_group(straight_files, ["black"] * len(straight_files))

# x-
plot_group(xminus_files, red_shades)

# x+
plot_group(xplus_files, blue_shades)

# =====================================================
# Formatting
# =====================================================
ax_front.set_aspect("equal", adjustable="box")
ax_top.set_aspect("equal", adjustable="box")


ax_top.legend(
    loc='center left',
    bbox_to_anchor=(1.02, 0.5),
    fontsize=8
)

plt.tight_layout()
plt.show()