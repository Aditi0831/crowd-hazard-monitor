# Real-Time Crowd Behavior Analysis and Early Hazard Prediction

## 1. Project objective

Build a crowd safety monitor that analyzes video as it arrives and reports
early signs of congestion, opposing flow, turbulence, dispersion, and
possible falls. An operator can see which zone raised an alert, inspect the
contributing signals, and open the annotated frame. The hosted version uses
a synthetic camera feed. The local version can also read camera feeds and
recordings.

## 2. Exploration and design

The host had a Ryzen 7 6800H, 15.19 GiB of RAM, an RTX 3050 Laptop GPU with
4 GiB of VRAM, and Python 3.12.4. Installed ML runtimes exposed CPU inference.
OpenCV included an FFmpeg backend for video. Benchmark results reflect CPU
execution.

| Decision | Evidence from the exploratory check |
| --- | --- |
| YOLOX-Nano for person detection | 14.9 ms per inference and 3 of 4 visible people detected on one image. HOG took 112.6 ms and detected one. |
| Hungarian assignment for tracking | 74 of 80 identities matched in a simulated assignment. Greedy matching recovered 67. |
| DIS for dense flow | 1.03 ms and 0.095 px mean endpoint error on a known translation. Farneback took 6.39 ms and measured 0.0005 px. |
| Foreground area as an optional count estimate | On 32 overlapping circles, component counting found 7 and the area estimator returned 25.2. Both underestimated the count. |
| Logistic forecast | On the initial feature-sequence comparison, logistic regression reached a Brier score of 0.0227 at 0.32 ms. Histogram gradient boosting reached 0.0228 at 0.60 ms. |

The test image, sampling method, and measurement scope are documented in the
[architecture notes](ARCHITECTURE.md).

## 3. Implemented subsystems

### Video ingestion

A background capture thread reads MP4/AVI files, webcams, and RTSP/HTTP
streams. It keeps one latest frame for inference. Processing can skip stale
frames, and tracking uses elapsed source time. An operator can define
polygon zones and map image points to ground meters.

### Perception and tracking

YOLOX detects people with ONNX Runtime. The tracker combines predicted
position, bounding-box overlap, and a second association pass for
lower-confidence detections. Trajectory histories retain position, velocity,
and acceleration. DIS supplies motion samples where tracks are sparse.
Foreground-based counting requires a stable camera and a configured
silhouette size.

### Crowd physics

The system calculates density, velocity, dominant direction, pressure,
divergence, vorticity, directional entropy, and kinetic energy. The pressure
measure multiplies local density by the variance of velocity vectors.
Negative divergence can indicate local compression. The system also tracks
opposing directions, stagnation, and changes in box shape and downward
motion that can indicate a fall. [Helbing, Johansson, and Al-Abideen](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.75.046109)

### Hazard forecast

The simulator produces normal flow, bottleneck, counterflow, scatter,
turbulence, and fall clips. It provides both particle trajectories and
rendered video. Three logistic models use current readings, averages, and
changes over a 2-second window to estimate current risk and risk by the
2- and 5-second horizons. Separate simulations calibrate the resulting
probabilities. Physics rules can raise the displayed score when configured
signals cross a threshold.

### Alerts and storage

The alert state machine has four levels. Thresholds default to 55 for
Elevated, 65 for Warning, and 86 for Critical. Elevated requires a sustained
signal for 1.4 seconds. Warning and Critical require 0.55 seconds. Clearing
uses a lower threshold and a 1.8-second hold. SQLite stores event timestamps,
the affected zone, feature values, and the path to an annotated JPEG.

### Dashboard and API

The dashboard shows live tracks, motion arrows, trajectory trails, zone
boundaries, and density or pressure heatmaps. Four charts show density,
pressure, entropy, and forecast risk for the selected zone. The incident
log can be filtered by zone or alert level. Local controls change the input
and thresholds or reload polygons and calibration from YAML. FastAPI exposes
health metrics, history, configuration, WebSocket video with telemetry, and
an MJPEG stream.

## 4. Verification and results

The forecast used 36 synthetic training runs, 12 separate calibration runs,
and 18 held-out runs. There were three held-out runs per scenario. Lead time
is the annotated incident onset minus the first Warning or Critical alert
in any zone.

| Forecast horizon | Brier score | Average precision |
| --- | ---: | ---: |
| Current | 0.0491 | 0.9730 |
| Within 2 seconds | 0.0547 | 0.9796 |
| Within 5 seconds | 0.0751 | 0.9801 |

| Held-out scenario | Warnings before onset | Lead time range |
| --- | ---: | ---: |
| Bottleneck | 3/3 | 3.63–4.25 s |
| Counterflow | 3/3 | 4.49–4.63 s |
| Scatter | 3/3 | 3.63–4.13 s |
| Turbulence | 3/3 | 3.89–4.25 s |
| Fall | 3/3 | 0.47–0.76 s |
| Normal | 0/3 at any alert level | No incident onset |

The 17 automated tests cover the physics calculations, tracking through a gap,
alert timing, event snapshots, API responses, a hosted-mode WebSocket feed,
and all six scenarios read back from encoded MP4 files. The three encoded
normal-flow clips completed without an alert.

Separate smoke checks decoded an HTTP MJPEG stream and exercised the five
dataset adapters and annotated video manifest with fixtures. Webcam and RTSP
capture still need checks on physical devices. CUDA throughput remains
unmeasured.

| CPU benchmark | Frames | Throughput | Peak working set |
| --- | ---: | ---: | ---: |
| Synthetic bottleneck video | 300 | 54.1 FPS | 128.3 MiB |
| Encoded real-image loop with YOLOX-Nano | 120 | 27.4 FPS | 165.1 MiB |

The detector benchmark used repeated frames from one public image. It yielded
three tracks and measured full-pipeline throughput on that input. The
synthetic tests measure sensitivity to the modeled cases. They provide no
estimate of the false-warning rate at a real venue.

## 5. Deployment and operation

The source is in a private repository under Aditi0831. The service was deployed
through Render in Brave. The deployed video, charts, incident log, and annotated
snapshot were verified in Brave. [Private GitHub repository](https://github.com/Aditi0831/crowd-hazard-monitor) · [Live Render demo](https://crowd-hazard-monitor.onrender.com/)

The public service runs a synthetic feed with read-only settings. Render Free
services sleep after inactivity and discard local SQLite and snapshot files when
the instance restarts. Use local mode for saved incident history and your own
camera sources. [Render free services](https://render.com/docs/free)

Run `crowd-hazard serve --demo bottleneck` for the local demo,
`python benchmark.py --demo bottleneck` for profiling, and
`python -m pytest -q` to rerun the checks. The [README](README.md)
has PowerShell setup steps and examples for video, webcam, and stream inputs.
