"""Copy to local_settings.py and fill in local-only device values.

`local_settings.py` is ignored by Git. Do not put private addresses in this
tracked example file.
"""

ESP32_IP = "<ESP32-CAM host or address>"
STREAM_URL = "http://<ESP32-CAM host>:81/stream"
MOBILE_CAMERA_URL = "http://<phone host>:8080/video"
