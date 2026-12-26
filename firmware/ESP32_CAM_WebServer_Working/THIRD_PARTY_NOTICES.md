# Third-party notices — CameraWebServer

The recovered sketch is adapted from Espressif's Arduino-ESP32 CameraWebServer example. The installed ESP32 core used in this review is 3.3.11. Upstream source: https://github.com/espressif/arduino-esp32/tree/3.3.11/libraries/ESP32/examples/Camera/CameraWebServer

Recovered `app_httpd.cpp`, `camera_index.h`, `camera_pins.h` and `partitions.csv` match the installed upstream example byte-for-byte. `board_config.h` selects AI Thinker and the sketch contains the local camera settings. The publication copy replaces Wi-Fi credentials with placeholders and adds this attribution; the original recovered files are untouched.

- Arduino-ESP32 repository license (LGPL-2.1): LICENSE-ESPRESSIF.txt.
- `app_httpd.cpp` retains its original Espressif copyright and Apache-2.0 notice; LICENSE-APACHE-2.0.txt is included.
- The root project's MIT license does not override the terms of these third-party example-derived files or embedded browser assets.

