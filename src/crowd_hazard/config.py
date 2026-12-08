from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCENARIOS = ("normal", "bottleneck", "counterflow", "scatter", "turbulence", "fall")
Scenario = Literal["normal", "bottleneck", "counterflow", "scatter", "turbulence", "fall"]
UnitInterval = Annotated[float, Field(ge=0, le=1)]
Point = tuple[float, float]
ImagePoint = tuple[UnitInterval, UnitInterval]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Source(Settings):
    mode: Literal["demo", "file", "webcam", "stream"] = "demo"
    scenario: Scenario = "bottleneck"
    path: str | None = Field(default=None, max_length=2048)
    device: int = Field(default=0, ge=0, le=63)
    loop: bool = False

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if self.mode == "file":
            if not self.path or Path(self.path).suffix.lower() not in {".mp4", ".avi"}:
                raise ValueError("Choose an MP4 or AVI video")
        if self.mode == "stream":
            url = urlsplit(self.path or "")
            if url.scheme not in {"rtsp", "rtsps", "http", "https"} or not url.hostname:
                raise ValueError("Enter a valid RTSP or HTTP stream URL")
        return self


class Capture(Settings):
    max_width: int = Field(ge=256, le=1920, default=768)
    frame_stride: int = Field(ge=1, le=20, default=1)
    max_fps: float = Field(gt=0, le=120, default=30)
    timeout_ms: int = Field(ge=250, le=8000, default=3000)
    reconnect_s: float = Field(ge=0.25, le=60, default=1.5)


class Perception(Settings):
    detector: Literal["auto", "yolox", "hog", "synthetic"] = "auto"
    provider: Literal["cpu", "cuda"] = "cpu"
    weights: Path = Path("../runtime/models/yolox_nano.onnx")
    confidence: float = Field(ge=0.1, le=0.99, default=0.32)
    low_confidence: float = Field(gt=0, le=0.5, default=0.12)
    track_hold_s: float = Field(ge=0.1, le=3, default=0.65)
    flow: Literal["dis", "farneback"] = "dis"
    flow_width: int = Field(ge=96, le=640, default=256)
    silhouette_fraction: float | None = Field(default=None, gt=0, lt=0.1)

    @model_validator(mode="after")
    def check_confidence(self) -> Self:
        if self.low_confidence >= self.confidence:
            raise ValueError("Low confidence must be below detection confidence")
        return self


class Calibration(Settings):
    image: list[ImagePoint] = Field(min_length=4, max_length=4)
    ground_m: list[Point] = Field(min_length=4, max_length=4)


class Zone(Settings):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    name: str = Field(min_length=1, max_length=80)
    polygon: list[ImagePoint] = Field(min_length=3, max_length=25)

    @model_validator(mode="after")
    def check_polygon(self) -> Self:
        a = np.asarray(self.polygon)
        b = np.roll(a, -1, axis=0)
        area = abs(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])) / 2
        if len(set(self.polygon)) < len(self.polygon) or area < 0.0001:
            raise ValueError("Provide a polygon with distinct points and nonzero area")

        def side(start: np.ndarray, end: np.ndarray, point: np.ndarray) -> float:
            x, y = end - start
            px, py = point - start
            return float(x * py - y * px)

        for i in range(len(a)):
            for j in range(i + 2, len(a) - (i == 0)):
                if (side(a[i], b[i], a[j]) * side(a[i], b[i], b[j]) <= 0
                    and side(a[j], b[j], a[i]) * side(a[j], b[j], b[i]) <= 0
                    and np.all(np.maximum(np.minimum(a[i], b[i]), np.minimum(a[j], b[j]))
                               <= np.minimum(np.maximum(a[i], b[i]), np.maximum(a[j], b[j])))):
                    raise ValueError("Zone polygon edges must not cross")
        return self


class Physics(Settings):
    columns: int = Field(ge=3, le=24, default=8)
    rows: int = Field(ge=3, le=24, default=6)
    motion_floor: float = Field(gt=0, default=0.018)
    ground_motion_floor: float = Field(gt=0, default=0.14)
    fall_vertical_speed: float = Field(gt=0, default=0.16)


class Thresholds(Settings):
    elevated: float = Field(gt=0, lt=100, default=55)
    warning: float = Field(gt=0, lt=100, default=65)
    critical: float = Field(gt=0, le=100, default=86)
    rise_s: float = Field(ge=0, le=30, default=0.55)
    elevated_rise_s: float = Field(ge=0, le=30, default=1.4)
    clear_s: float = Field(ge=0, le=60, default=1.8)
    margin: float = Field(ge=0, le=30, default=8)
    cooldown_s: float = Field(ge=0, le=300, default=10)

    @model_validator(mode="after")
    def check_levels(self) -> Self:
        if not self.elevated < self.warning < self.critical or self.margin >= self.elevated:
            raise ValueError("Thresholds must increase and the margin must be below elevated")
        return self


class Forecast(Settings):
    artifact: Path | None = None
    window_s: float = Field(ge=0.5, le=10, default=2)
    horizons_s: list[float] = Field(default_factory=lambda: [2, 5], min_length=1, max_length=5)
    thresholds: Thresholds = Field(default_factory=Thresholds)

    @model_validator(mode="after")
    def check_horizons(self) -> Self:
        if self.horizons_s != sorted(set(self.horizons_s)) or any(
            not 0 < horizon <= 60 for horizon in self.horizons_s
        ):
            raise ValueError("Choose unique increasing horizons between 0 and 60 seconds")
        return self


class AppConfig(Settings):
    source: Source = Field(default_factory=Source)
    capture: Capture = Field(default_factory=Capture)
    perception: Perception = Field(default_factory=Perception)
    physics: Physics = Field(default_factory=Physics)
    calibration: Calibration | None = None
    forecast: Forecast = Field(default_factory=Forecast)
    zones: list[Zone] = Field(default_factory=lambda: [
        Zone(id="floor", name="Main floor", polygon=[(0, 0), (1, 0), (1, 1), (0, 1)])
    ], min_length=1, max_length=12)
    storage: Path = Path("../runtime")

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        if len({zone.id for zone in self.zones}) != len(self.zones):
            raise ValueError("Zone IDs must be unique")
        return self


def load_config(path: Path) -> AppConfig:
    config = AppConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    base = path.resolve().parent
    config.storage = (base / config.storage).resolve()
    config.perception.weights = (base / config.perception.weights).resolve()
    if config.forecast.artifact is not None:
        config.forecast.artifact = (base / config.forecast.artifact).resolve()
    if config.source.mode == "file" and config.source.path is not None:
        config.source.path = str((base / config.source.path).resolve())
    return config
