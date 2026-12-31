#include <Arduino.h>
#include <MPU9250.h>
#include <FS.h>
#include <LittleFS.h>
#include <ESP32Servo.h>
#include <math.h>

MPU9250 mpu;
Servo servo;

// Hardware Configuration
const int LED_PIN = 2; // Built-in blue LED on standard ESP32 boards
const int BUTTON_PIN = 0;
const int SERVO_PIN = 18;

// Timing & Configuration
const unsigned long CONFIG_WINDOW_MS = 5000; 
const unsigned long RECORD_DURATION_MS = 60000 * 3;
const unsigned long SAMPLE_INTERVAL_MS = 10; // 100Hz operation
const int CALIBRATION_SAMPLES = 200;         // 2 seconds worth of samples

// LED Blink Rates
const unsigned long BLINK_INTERVAL_CHOOSE = 150; // Fast blink (Decision Window)
const unsigned long BLINK_INTERVAL_CAL = 500;    // Slow blink (Calibration Phase)

// State Tracking
unsigned long bootTime = 0;
unsigned long recordStartTime = 0;
unsigned long lastSampleTime = 0;
unsigned long lastBlinkTime = 0;    
bool ledState = false;

enum DeviceMode { MODE_LIVE, MODE_CALIBRATE, MODE_RECORDING, MODE_DOWNLOAD, MODE_IDLE };
DeviceMode currentMode = MODE_LIVE;

File dataFile;
int sampleCount = 0;

// Calibration Variables
int calSampleCount = 0;
float sumAccX = 0, sumAccY = 0, sumAccZ = 0;
float sumGyroX = 0, sumGyroY = 0, sumGyroZ = 0;
float sumMagX = 0, sumMagY = 0, sumMagZ = 0;
float accelBiasX = 0, accelBiasY = 0, accelBiasZ = 0;
float gyroBiasX = 0, gyroBiasY = 0, gyroBiasZ = 0;
float magBiasX = 0, magBiasY = 0, magBiasZ = 0;

void printSavedFile(); 
void startCalibration();
float getRoll();
void servoUpdate();

void setup() {
  Serial.begin(115200);
  
  // CRITICAL: No "while(!Serial);" here so it runs seamlessly on a battery pack
  
  Wire.begin(19, 21);
  pinMode(LED_PIN, OUTPUT);

  // Set PWM range for a typical hobby servo
  servo.setPeriodHertz(50);          // 50 Hz
  servo.attach(SERVO_PIN, 500, 2400); // Min/max pulse width in microseconds
  
  // Quick startup flash confirmation
  digitalWrite(LED_PIN, HIGH); delay(1000);
  digitalWrite(LED_PIN, LOW);  delay(200);
  
  if (!mpu.setup(0x68)) {
    // ERROR: Ultra-fast panic flashing = IMU hardware tracking failure
    while (1) { digitalWrite(LED_PIN, HIGH); delay(50); digitalWrite(LED_PIN, LOW); delay(50); }
  }
  
  mpu.calibrateMag();

  if (!LittleFS.begin(true)) {
    // ERROR: Very slow 2-second flashing = Storage mounting failure
    while (1) { digitalWrite(LED_PIN, HIGH); delay(1000); digitalWrite(LED_PIN, LOW); delay(1000); }
  }

  bootTime = millis();
  
  Serial.println("\n==================================================");
  Serial.println("ESP32 Ready. You have 5 seconds to choose:");
  Serial.println(" -> Send 'd' to DOWNLOAD last recorded data.");
  Serial.println(" -> Send 'r' to FORCE immediate calibration.");
  Serial.println(" -> Otherwise, automatic recording sequence starts in 5s...");
  Serial.println("==================================================");
}

void loop() {
  unsigned long currentMillis = millis();

  // STATE 1: Decision Window (Fast Blinking)
  if (currentMode == MODE_LIVE) {
    if (currentMillis - lastBlinkTime >= BLINK_INTERVAL_CHOOSE) {
      lastBlinkTime = currentMillis;
      ledState = !ledState;
      digitalWrite(LED_PIN, ledState ? HIGH : LOW);
    }

    if (Serial.available() > 0) {
      char command = Serial.read();
      if (command == 'd' || command == 'D') {
        digitalWrite(LED_PIN, LOW); 
        currentMode = MODE_DOWNLOAD;
      } else if (command == 'r' || command == 'R') {
        startCalibration(); 
      }
    }

    if (digitalRead(BUTTON_PIN) == LOW) {
      delay(500); // Debounce
      startCalibration(); 
    }

    servoUpdate(); // Continuously update servo based on current roll angle

    if (mpu.update()) {
      if (currentMillis - lastSampleTime >= SAMPLE_INTERVAL_MS) {
        lastSampleTime = currentMillis;
        
        float ax = mpu.getAccX();
        float ay = mpu.getAccY();
        float az = mpu.getAccZ();
        float gx = mpu.getGyroX();
        float gy = mpu.getGyroY();
        float gz = mpu.getGyroZ();
        float mx = mpu.getMagX();
        float my = mpu.getMagY();
        float mz = mpu.getMagZ();
        float qw = mpu.getQuaternionW();
        float qx = mpu.getQuaternionX();
        float qy = mpu.getQuaternionY();
        float qz = mpu.getQuaternionZ();
      
        String packet = "Accel[" + String(ax,4) + "," + String(ay,4) + "," + String(az,4) + "] " +
                        "Gyro["  + String(gx,4) + "," + String(gy,4) + "," + String(gz,4) + "] " +
                        "Mag[" + String(mx,4) + "," + String(my,4) + "," + String(mz,4) + "] " +
                        "Quat["  + String(qw,4) + "," + String(qx,4) + "," + String(qy,4) + "," + String(qz,4) + "]";
      
        Serial.println(packet);

      }
    }else {
      // Diagnostic tracking: Alert us if the loop is running but the IMU is silent
      static unsigned long lastErrorTime = 0;
      if (millis() - lastErrorTime >= 1000) {
        lastErrorTime = millis();
        Serial.println("Warning: Communication link active, but MPU9250 is returning no new data.");
      }
    }
  }

  // STATE 2: Runtime Calibration Phase (Slow Blinking)
  else if (currentMode == MODE_CALIBRATE) {
    if (currentMillis - lastBlinkTime >= BLINK_INTERVAL_CAL) {
      lastBlinkTime = currentMillis;
      ledState = !ledState;
      digitalWrite(LED_PIN, ledState ? HIGH : LOW);
    }

    if (mpu.update()) {
      if (currentMillis - lastSampleTime >= SAMPLE_INTERVAL_MS) {
        lastSampleTime = currentMillis;
        
        sumAccX += mpu.getAccX();
        sumAccY += mpu.getAccY();
        sumAccZ += mpu.getAccZ();
        sumGyroX += mpu.getGyroX();
        sumGyroY += mpu.getGyroY();
        sumGyroZ += mpu.getGyroZ();
        sumMagX += mpu.getMagX();
        sumMagY += mpu.getMagY();
        sumMagZ += mpu.getMagZ();
        calSampleCount++;

        // Once 200 samples are met, compute final bias offsets
        if (calSampleCount >= CALIBRATION_SAMPLES) {
          accelBiasX = sumAccX / (float)CALIBRATION_SAMPLES;
          accelBiasY = sumAccY / (float)CALIBRATION_SAMPLES;
          // Compensate for Earth's 1g downward pull assuming device is resting Z-up
          accelBiasZ = (sumAccZ / (float)CALIBRATION_SAMPLES) - 1.0; 
          
          gyroBiasX = sumGyroX / (float)CALIBRATION_SAMPLES;
          gyroBiasY = sumGyroY / (float)CALIBRATION_SAMPLES;
          gyroBiasZ = sumGyroZ / (float)CALIBRATION_SAMPLES;

          magBiasX = sumMagX / (float)CALIBRATION_SAMPLES;
          magBiasY = sumMagY / (float)CALIBRATION_SAMPLES;
          magBiasZ = sumMagZ / (float)CALIBRATION_SAMPLES;

          Serial.println("✓ Calibration Completed successfully.");
          
          // Open file and prepare JSON payload shell
          dataFile = LittleFS.open("/imu_data.json", FILE_WRITE);
          if (!dataFile) {
            Serial.println("Failed to open Flash data storage file!");
            digitalWrite(LED_PIN, LOW);
            currentMode = MODE_IDLE;
            return;
          }
          
          Serial.println("\n>>> MODE: RECORDING UNTETHERED (SOLID LIGHT) <<<");
          digitalWrite(LED_PIN, HIGH); // Force light solid on
          
          dataFile.println("{\n  \"samples\": [");
          recordStartTime = millis();
          lastSampleTime = recordStartTime;
          sampleCount = 0;
          currentMode = MODE_RECORDING;
        }
      }
    }
  }

  // STATE 3: Active Untethered Recording (Solid Light ON)
  else if (currentMode == MODE_RECORDING) {
    if (mpu.update()) {
      if (currentMillis - lastSampleTime >= SAMPLE_INTERVAL_MS) {
        lastSampleTime = currentMillis;

        double timestamp = (double)(currentMillis - recordStartTime) / 1000.0;
        if (sampleCount > 0) dataFile.println(",");

        dataFile.println("    {");
        dataFile.printf("      \"timestamp\": %.4f,\n", timestamp);
        dataFile.printf("      \"accel\": [%.4f, %.4f, %.4f],\n", mpu.getAccX(), mpu.getAccY(), mpu.getAccZ());
        dataFile.printf("      \"gyro\": [%.4f, %.4f, %.4f],\n", mpu.getGyroX(), mpu.getGyroY(), mpu.getGyroZ());
        dataFile.printf("      \"mag\": [%.4f, %.4f, %.4f],\n", mpu.getMagX(), mpu.getMagY(), mpu.getMagZ());
        dataFile.printf("      \"quat\": [%.4f, %.4f, %.4f, %.4f]\n", mpu.getQuaternionW(), mpu.getQuaternionX(), mpu.getQuaternionY(), mpu.getQuaternionZ());
        dataFile.print("    }");
        sampleCount++;
      }
    }

    // Stop recording and write out structure metadata
    if ((currentMillis - recordStartTime >= RECORD_DURATION_MS) || (digitalRead(BUTTON_PIN) == LOW)) {
      float finalDuration = (float)(currentMillis - recordStartTime) / 1000.0;
      
      dataFile.println("\n  ],");
      dataFile.println("  \"meta\": {");
      dataFile.printf("    \"sample_rate\": %.1f,\n", (float)sampleCount / finalDuration);
      dataFile.printf("    \"num_samples\": %d,\n", sampleCount);
      dataFile.printf("    \"duration_s\": %.2f,\n", finalDuration);
      // Append the runtime computed biases seamlessly matching your python schema!
      dataFile.printf("    \"gyro_bias\": [%.6f, %.6f, %.6f],\n", gyroBiasX, gyroBiasY, gyroBiasZ);
      dataFile.printf("    \"accel_bias\": [%.6f, %.6f, %.6f],\n", accelBiasX, accelBiasY, accelBiasZ);
      dataFile.printf("    \"mag_bias\": [%.6f, %.6f, %.6f]\n", magBiasX, magBiasY, magBiasZ);
      dataFile.println("  }");
      dataFile.println("}");
      dataFile.close();
      
      Serial.printf("Recording Completed! Captured %d samples.\n", sampleCount);
      digitalWrite(LED_PIN, LOW); // Turn off LED

      delay(500); // Short pause before transitioning to download mode
      currentMode = MODE_IDLE;
    }
  }

  // STATE 4: Streaming Download to Computer
  else if (currentMode == MODE_DOWNLOAD) {
    printSavedFile();
    currentMode = MODE_IDLE;
  }

  // STATE 5: Standby Idle Mode
  else if (currentMode == MODE_IDLE) {
    servoUpdate();

    if (digitalRead(BUTTON_PIN) == LOW) {
      delay(500); // Debounce
      currentMode = MODE_LIVE; // Reset to live mode for new session

      Serial.println("\n==================================================");
      Serial.println("System Reset! Returning to Live Decision Window...");
      Serial.println("==================================================");
    }else{
      delay(100); 
    }
  }
}

void startCalibration() {
  Serial.println("\n>>> MODE: CALIBRATING (KEEP DEVICE COMPLETELY STILL) <<<");

  for (int i = 5; i > 0; i--) {
    Serial.printf("Starting calibration in %d...\n", i);
    digitalWrite(LED_PIN, HIGH); delay(100);  // Quick visual flash per second
    digitalWrite(LED_PIN, LOW);  delay(900);
  }

  calSampleCount = 0;
  sumAccX = sumAccY = sumAccZ = 0;
  sumGyroX = sumGyroY = sumGyroZ = 0;
  sumMagX = sumMagY = sumMagZ = 0;
  currentMode = MODE_CALIBRATE;
}

void printSavedFile() {
  Serial.println("\n--- JSON_START ---");
  if (!LittleFS.exists("/imu_data.json")) {
    Serial.println("No saved data file found on flash.");
    Serial.println("--- JSON_END ---");
    return;
  }
  
  File fileToRead = LittleFS.open("/imu_data.json", FILE_READ);
  while (fileToRead.available()) {
    Serial.write(fileToRead.read());
  }
  fileToRead.close();
  Serial.println("\n--- JSON_END ---");
}

float getRoll()
{
    float qw = mpu.getQuaternionW();
    float qx = mpu.getQuaternionX();
    float qy = mpu.getQuaternionY();
    float qz = mpu.getQuaternionZ();

    float roll = atan2(
        2.0f * (qw * qx + qy * qz),
        1.0f - 2.0f * (qx * qx + qy * qy)
    );

    return roll * 180.0f / PI;
}

float getPitch()
{
    float qw = mpu.getQuaternionW();
    float qx = mpu.getQuaternionX();
    float qy = mpu.getQuaternionY();
    float qz = mpu.getQuaternionZ();

    float pitch = asin(2.0f * (qw * qy - qz * qx));

    return pitch * 180.0f / PI;
}

float getYaw()
{
    float qw = mpu.getQuaternionW();
    float qx = mpu.getQuaternionX();
    float qy = mpu.getQuaternionY();
    float qz = mpu.getQuaternionZ();

    float yaw = atan2(
        2.0f * (qw * qz + qx * qy),
        1.0f - 2.0f * (qy * qy + qz * qz)
    );

    return yaw * 180.0f / PI;
}

void servoUpdate()
{
    float roll = getRoll();
    float pitch = getPitch();
    float yaw = getYaw();

    //Serial.printf("Roll: %.2f, Pitch: %.2f, Yaw: %.2f\n", roll, pitch, yaw);

    // Limit to ±45°
    roll = constrain(roll, -45.0f, 45.0f);

    // Convert to servo angle
    int servoAngle = map((int)roll, -45, 45, 0, 180);

    servo.write(servoAngle);
}