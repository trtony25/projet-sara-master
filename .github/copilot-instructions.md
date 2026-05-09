# SARA — Copilot Instructions
## Project Overview
SARA (Système Autonome de Reconnaissance d'Armes) is a real-time firearm
detection system for law enforcement. Built with Python 3.10+ and YOLOv8
(Ultralytics), it runs fully offline on edge devices and processes live
video streams with instant officer alerts.
## Code Conventions
- All functions: type hints + French docstring
- Confidence threshold: `0.6` (from `config.yaml`, never hardcoded)
- Target: ≥ 25 FPS on edge device
- Log every detection: ISO 8601 timestamp, frame number, bbox, confidence score
- Alerts must be non-blocking (use `threading` or `asyncio`)
- No cloud calls — all processing is strictly local
- Fail-safe: catch and log exceptions without crashing the main loop
