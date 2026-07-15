import serial
import time
import json
import csv

# Update to match your ESP32's connection port
SERIAL_PORT = "/dev/cu.usbserial-0001"  # On Mac/Linux use something like '/dev/ttyUSB0'
BAUD_RATE = 115200

print("Connecting to ESP32...")
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
time.sleep(1) # Give the port a brief moment to open

# Send the download command string immediately on boot connection
print("Sending download request...")
ser.write(b'd')

recording = False
json_lines = []

# Listen to the incoming stream
while True:
    line = ser.readline().decode('utf-8').strip()
    if not line:
        continue
    
    if "--- JSON_START ---" in line:
        recording = True
        print("Downloading data file from flash...")
        continue
    elif "--- JSON_END ---" in line:
        recording = False
        break
        
    if recording:
        json_lines.append(line)

ser.close()

# Save everything cleanly to your laptop directory
output_json = "\n".join(json_lines)
with open("playback_data.json", "w") as f:
    f.write(output_json)

print("Playback file successfully saved as 'playback_data.json'!")

print("Converting data to CSV...")
try:
    data = json.loads(output_json)
    samples = data if isinstance(data, list) else data.get("samples", data)
    meta = data.get("meta", {})

    # Extract biases from JSON metadata (default to 0.0 if missing)
    gb = meta.get("gyro_bias", [0.0, 0.0, 0.0])
    ab = meta.get("accel_bias", [0.0, 0.0, 0.0])
    mb = meta.get("mag_bias", [0.0, 0.0, 0.0])

    # Define the CSV headers including the biases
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

    with open("IMU_Drop.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        
        for sample in samples:
            if not isinstance(sample, dict) or "timestamp" not in sample:
                continue
                
            row = [
                sample.get("timestamp"),
                sample.get("accel", [0,0,0])[0],
                sample.get("accel", [0,0,0])[1],
                sample.get("accel", [0,0,0])[2],
                sample.get("gyro", [0,0,0])[0],
                sample.get("gyro", [0,0,0])[1],
                sample.get("gyro", [0,0,0])[2],
                sample.get("mag", [0,0,0])[0],
                sample.get("mag", [0,0,0])[1],
                sample.get("mag", [0,0,0])[2],
                sample.get("quat", [0,0,0,0])[0],
                sample.get("quat", [0,0,0,0])[1],
                sample.get("quat", [0,0,0,0])[2],
                sample.get("quat", [0,0,0,0])[3],
                # Append the static bias data to every row
                gb[0], gb[1], gb[2],
                ab[0], ab[1], ab[2],
                mb[0], mb[1], mb[2]
            ]
            writer.writerow(row)

    print("CSV file successfully saved as 'playback_data.csv'!")

except Exception as e:
    print(f"Could not convert to CSV. Error: {e}")