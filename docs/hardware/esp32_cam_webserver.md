# ESP32-CAM CameraWebServer — installation and integration

This guide uses the recovered **AI Thinker ESP32-CAM** sketch from the project's working camera folder, not a newly invented firmware. Wi-Fi credentials were replaced with placeholders for publication. The ESP32 provides the video stream; the laptop performs MUSIC, YOLO and visualization.

## 1. Files and requirements

Open [ESP32_CAM_WebServer_Working.ino](../../firmware/ESP32_CAM_WebServer_Working/ESP32_CAM_WebServer_Working.ino) from the complete sketch folder; retain all companion files.

| File | Role |
|---|---|
| `ESP32_CAM_WebServer_Working.ino` | Camera initialization, Wi-Fi, startup |
| `board_config.h`, `camera_pins.h` | AI Thinker board sensor wiring |
| `app_httpd.cpp` | Browser controls, still capture, MJPEG streaming |
| `camera_index.h` | Compressed browser interface |
| `partitions.csv` | Flash partition layout |
| License and notices | Espressif example attribution and terms |

Hardware: AI Thinker ESP32-CAM with OV2640; a compatible ESP32-CAM-MB programmer or USB-UART adapter with **3.3 V UART logic**, suitable regulated 5 V power supply and common ground. Do not feed 5 V logic into ESP32 UART pins. Install [Arduino IDE](https://www.arduino.cc/en/software).

## 2. Install ESP32 support and set the board

1. Arduino IDE → File → Preferences → Additional Boards Manager URLs: `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
2. Boards Manager → search **esp32 by Espressif Systems** → install. Local recovered build environment: ESP32 core **3.3.11**.
3. Open the entire sketch from a local copy, not individual tabs; choose Tools → Board → ESP32 Arduino → **AI Thinker ESP32-CAM**.
4. Select the programmer's actual COM port. Board details default to **Huge APP (3MB No OTA/1MB SPIFFS)**; keep the supplied `partitions.csv` with the sketch. PSRAM is supported by the AI Thinker board; use the board's default settings.
5. In the copied sketch, replace `YOUR_WIFI_SSID` and `YOUR_WIFI_PASSWORD` with your own 2.4 GHz network values. Do not commit real credentials.

## 3. Upload the sketch

If your ESP32-CAM-MB exposes a USB port, follow its programming/reset procedure. For a bare AI Thinker board and a compatible USB-UART programmer:

| USB-UART/programmer | ESP32-CAM |
|---|---|
| 3.3 V logic TX | U0R / RX |
| 3.3 V logic RX | U0T / TX |
| GND | GND |
| Suitable regulated 5 V supply | 5V power input (not UART) |
| GPIO0 | GND during flashing only |

Disconnect power while wiring. Connect GPIO0 to GND, power/reset into bootloader mode, click **Verify** then **Upload**. If upload waits at "Connecting…", briefly reset in bootloader mode. On successful upload, disconnect GPIO0 from GND and reset to run. Never short the 5 V rail to GPIO0.

## 4. Verify the stream

1. Open Serial Monitor at **115200 baud**, reset the camera.
2. Wait for `WiFi connected` and `Camera Ready! Use 'http://…'`. Copy the locally printed address.
3. On a computer connected to the same trusted network, open `http://<camera-host>/`.
4. Click **Start Stream**. The sketch initially selects **VGA**; use QVGA (320×240) in the web interface if desired for the demo. Source resolution affects projection/FOV, so document the actual setting.
5. Direct video URL: `http://<camera-host>:81/stream`. The main HTTP server uses port 80, and the code starts streaming on the next port. Stop the browser stream before starting the Python app if concurrent clients cause issues.

```mermaid
sequenceDiagram
    participant IDE as Arduino IDE
    participant CAM as ESP32-CAM
    participant WiFi as Local Wi-Fi
    participant PC as Python host
    IDE->>CAM: Flash firmware via USB-UART
    CAM->>CAM: Initialize OV2640 and JPEG buffers
    CAM->>WiFi: Join configured 2.4 GHz network
    CAM-->>IDE: Print assigned address at 115200 baud
    PC->>CAM: HTTP GET /stream on port 81
    CAM-->>PC: MJPEG frames
    PC->>PC: Decode, YOLO, compose with MUSIC result
```

## 5. Connect the desktop application

From the project directory with the runtime environment installed:

```powershell
$env:ESP32_IP = "<camera-host>"
$env:ESP32_STREAM_URL = "http://<camera-host>:81/stream"
python demo\app.py --stream-url $env:ESP32_STREAM_URL
```

Use **3** for YOLO Vision, **1** for Live Fusion, **V** to switch configured cameras, **T** to retry and **Y** to toggle YOLO. The phone alternate is configured separately with `MOBILE_CAMERA_URL`. Configure the microphone array separately ([hardware setup](hardware_setup.md)); the camera firmware itself does no audio processing.

## Troubleshooting

| Symptom | Check |
|---|---|
| Upload stuck at Connecting | COM port, bootloader pin, reset, crossed TX/RX, common GND |
| Camera init error | AI Thinker model selected, ribbon fully seated with power off, stable supply |
| Camera joins no Wi-Fi | 2.4 GHz network, credentials, AP isolation, signal; serial logs show connection progress |
| Brownout/reboot | Stable regulated supply, short power wiring, sufficient current |
| Browser works but Python cannot read | Use port 81 and `/stream`, check local firewall/network, stop competing client, press T to retry |
| Lag | Lower source resolution if appropriate, measure camera/YOLO/MUSIC rates separately; don't infer sound-to-display latency from arrival timestamps |
| Heatmap offset | Calibrate camera FOV/pose and array mapping before interpreting projection as physical accuracy |

The camera web server is intended for a **trusted local network**; it does not provide a secure public Internet camera service. Do not forward its ports or publish credentials. Flashing and physical validation remain separate from compile-only verification.


**Release build verification:** The sanitized six-file firmware compiled using ESP32 core 3.3.11 and FQBN esp32:esp32:esp32cam (default Huge APP). 1,059,581 bytes program storage (33%); 69,528 bytes global variables (21%). No device was flashed during this review.
