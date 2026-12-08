# Crowd hazard monitor architecture

## Host audit

Windows build 26300, Ryzen 7 6800H (8 cores, 16 logical), 15.19 GiB RAM,
RTX 3050 Laptop GPU (4 GiB VRAM, NVIDIA driver 537.70), Python 3.12.4.
OpenCV 4.11 includes FFmpeg for file and stream capture. There was no
standalone FFmpeg executable or Docker CLI on PATH. PyTorch 2.7 was CPU-only.
ONNX Runtime 1.20.1 exposed CPU and Azure providers. The GPU performance target
requires verification on a CUDA-enabled environment.

## Candidate measurements

Median of warmed calls on this host. The detector check uses one
[public sample frame](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg)
with four manually counted people, including a partial person at the left edge.
Flow uses a textured image shifted by three pixels horizontally and two vertically.
The tracker check uses 80 known identities with stochastic localization error.
Forecasting compares candidates on 48 generated feature sequences, split by sequence.

| Candidate | Median ms | Stage FPS | Sampled RSS MiB | Accuracy check |
| --- | ---: | ---: | ---: | --- |
| HOG | 112.627 | 8.9 | 283.2 | 1 detected, 4 visible |
| YOLOX-Nano CPU | 14.882 | 67.2 | 308.0 | 3 detected, 4 visible |
| DIS Fast (256 × 144) | 1.026 | 974.4 | 309.2 | 0.0954 px mean endpoint error |
| Farneback (256 × 144) | 6.391 | 156.5 | 311.7 | 0.0005 px mean endpoint error |
| Greedy assignment | 1.445 | 691.8 | 311.8 | 67/80 matches |
| Hungarian assignment | 0.062 | 16,116 | 311.8 | 74/80 matches |
| Connected components | 0.060–0.062 | ~16,100–16,700 | 311.9 | 6, 10, and 7 for 6, 16, and 32 circles |
| Foreground area | <0.005 | >200,000 | 311.9 | 6.0, 14.6, and 25.2 for the same circles |
| Scaled logistic regression | 0.317 | 3,158 | 312.9 | 0.0227 Brier, 0.9929 average precision |
| Histogram gradient boosting | 0.604 | 1,655.6 | 313.7 | 0.0228 Brier, 0.9914 average precision |

RSS is the sampled process working set in a sequential run. Loading and exercising
the ONNX session added 24.6 MiB. These small probes compare implementations and
provide no field accuracy estimate.

## Pipeline

- Capture owns its OpenCV handle and publishes into a one-frame slot. The worker
  pulls the newest frame and applies stride and an optional FPS limit. A slow
  worker discards frames, and motion uses the actual time delta. File playback
  uses the recorded FPS. The offline evaluator reads sequentially for repeatability.
- YOLOX-Nano uses ONNX Runtime with two CPU threads. Its CUDA execution provider
  is configurable and verified before use. The HOG backend is available for
  offline setups without downloaded weights. TensorRT and OpenVINO would add
  deployment dependencies and weren't benchmarked on this host.
- The tracker uses predicted-position and IoU gating, Hungarian assignment,
  and a second pass for low-confidence hits. It keeps per-ID position,
  velocity, and acceleration histories. It has no appearance re-identification.
- DIS estimates a dense motion field at reduced resolution. Track vectors take
  priority where there are enough observations. Dense flow helps fill gaps.
  Foreground area can estimate under-counts when a stationary camera and locally
  calibrated silhouette area are available. Occupancy saturates with occlusion.
- Projective calibration maps normalized image coordinates to ground coordinates.
  Density uses mapped area and velocity has ground units when calibration is
  supplied. The feature engine measures density, pressure, motion entropy,
  kinetic energy, signed divergence, and signed vorticity. Fall alerts are
  cues based on abrupt downward motion and bounding-box shape change.
- The forecast uses windowed features and differences for each zone.
  Logistic models estimate incident category probabilities and future incident
  probability at configured horizons. A held-out calibration split and
  separately held-out evaluation split use entire simulated runs.
- Event state transitions use elapsed source time. SQLite stores the event
  metadata and references an annotated JPEG written to disk. SQLite runs in
  WAL mode and each event insert uses a transaction.
- FastAPI serves the interface, REST endpoints, and WebSocket telemetry.
  WebSocket sends telemetry and its JPEG in order so the browser can render
  matching overlay data. MJPEG is available for video-only consumers. Both
  stream the latest snapshot at a bounded rate. The dashboard uses native
  Canvas and works without CDN dependencies.

Crowd pressure follows the density-times-velocity-variance measure described in
[Helbing et al.](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.75.046109).
The score's operating thresholds and probabilities require field validation.
