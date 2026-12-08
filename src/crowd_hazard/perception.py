from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from .config import Perception

Image = NDArray[np.uint8]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float

    def anchor(self, overhead: bool) -> FloatArray:
        a, b, c, d = self.xyxy
        return np.array([(a + c) / 2, (b + d) / 2 if overhead else d])


class Detector(Protocol):
    name: str

    def detect(self, image: Image) -> list[Detection]: ...


def synthetic_mask(image: Image) -> Image:
    return cv2.inRange(image, (160, 154, 0), (255, 255, 129))


class SyntheticDetector:
    name = "synthetic markers"

    def detect(self, image: Image) -> list[Detection]:
        _, _, stats, _ = cv2.connectedComponentsWithStats(synthetic_mask(image), connectivity=8)
        scale = image.shape[1] / 768
        return [Detection((float(x), float(y), float(x + w), float(y + h)), 0.99)
                for x, y, w, h, area in stats[1:] if area >= 22 * scale**2]


class HOGDetector:
    name = "OpenCV HOG"

    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, image: Image) -> list[Detection]:
        if image.shape[0] < 128 or image.shape[1] < 64:
            return []
        boxes, weights = self.hog.detectMultiScale(image, winStride=(8, 8), scale=1.08)
        return [Detection((x, y, x + w, y + h), float(1 / (1 + np.exp(-s))))
                for (x, y, w, h), s in zip(boxes, weights)]


class YoloXDetector:
    def __init__(self, weights: Path, provider: str, low_confidence: float):
        import onnxruntime as ort

        target = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
        if target not in ort.get_available_providers():
            raise ValueError(f"ONNX Runtime does not expose {target}")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), settings, providers=[target])
        if self.session.get_providers()[0] != target:
            raise ValueError(f"ONNX Runtime could not initialize {target}")
        self.name = f"YOLOX-Nano ({provider.upper()})"
        input_info = self.session.get_inputs()[0]
        _, _, height, width = input_info.shape
        if not isinstance(height, int) or not isinstance(width, int):
            raise ValueError("Use the fixed-shape YOLOX-Nano ONNX release")
        self.height, self.width = height, width
        self.input_name = input_info.name
        levels = (8, 16, 32)
        self.grid = np.concatenate([
            np.indices((height // s, width // s))[::-1].reshape(2, -1).T for s in levels
        ])
        self.stride = np.concatenate([
            np.full((height // s) * (width // s), s) for s in levels
        ])
        self.threshold = low_confidence

    def detect(self, image: Image) -> list[Detection]:
        h, w = image.shape[:2]
        ratio = min(self.width / w, self.height / h)
        sw, sh = max(1, int(w * ratio)), max(1, int(h * ratio))
        padded = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        padded[:sh, :sw] = cv2.resize(image, (sw, sh))
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        raw = self.session.run(None, {self.input_name: tensor})[0][0]
        scores = raw[:, 4] * raw[:, 5]  # Class index 0 is person in the COCO release.
        valid = np.flatnonzero(scores >= self.threshold)
        if not valid.size:
            return []
        stride = self.stride[valid, None]
        center = (raw[valid, :2] + self.grid[valid]) * stride
        size = np.exp(np.clip(raw[valid, 2:4], -12, 12)) * stride
        corners = np.clip(np.column_stack((center - size / 2, center + size / 2)) / ratio,
                          (0, 0, 0, 0), (w - 1, h - 1, w - 1, h - 1))
        boxes = np.column_stack((corners[:, :2], corners[:, 2:] - corners[:, :2]))
        scores = scores[valid]
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.threshold, 0.45)
        return [Detection(tuple(corners[i]), float(scores[i]))
                for i in np.asarray(kept, dtype=int).ravel()
                if boxes[i, 2] >= 2 and boxes[i, 3] >= 2]


def make_detector(config: Perception, demo: bool) -> Detector:
    mode = config.detector
    if mode == "auto":
        mode = "synthetic" if demo else "yolox" if config.weights.is_file() else "hog"
    if mode == "synthetic":
        return SyntheticDetector()
    if mode == "hog":
        if config.provider == "cuda":
            raise ValueError("CUDA requires the YOLOX detector and its weights")
        return HOGDetector()
    if not config.weights.is_file():
        raise ValueError("YOLOX weights are missing. Run crowd-hazard weights.")
    return YoloXDetector(config.weights, config.provider, config.low_confidence)


@dataclass(frozen=True)
class Sample:
    t: float
    xy: FloatArray
    velocity: FloatArray
    acceleration: FloatArray


@dataclass
class Track:
    id: int
    box: Detection
    history: deque[Sample] = field(default_factory=lambda: deque(maxlen=120))
    hits: int = 1
    fall: float = 0.0

    @property
    def sample(self) -> Sample:
        return self.history[-1]


def pair_iou(a: FloatArray, b: FloatArray) -> FloatArray:
    left_top = np.maximum(a[:, None, :2], b[None, :, :2])
    right_bottom = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersect = np.prod(np.maximum(right_bottom - left_top, 0), axis=-1)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=-1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=-1)
    return intersect / np.maximum(area_a[:, None] + area_b[None, :] - intersect, 1e-9)


class Tracker:
    def __init__(self, config: Perception, *, overhead: bool):
        self.config = config
        self.overhead = overhead
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def _assign(self, tracks: list[Track], detections: list[Detection],
                t: float, scale: FloatArray) -> list[tuple[int, int]]:
        if not tracks or not detections:
            return []
        drift = np.stack([tr.sample.velocity * min(t - tr.sample.t, .24) for tr in tracks])
        anchors = np.stack([tr.sample.xy for tr in tracks]) + drift
        hits = np.stack([d.anchor(self.overhead) / scale for d in detections])
        distance = np.linalg.norm(anchors[:, None] - hits[None, :], axis=2)
        boxes = np.array([tr.box.xyxy for tr in tracks]) + np.tile(drift * scale, 2)
        overlap = pair_iou(boxes, np.array([d.xyxy for d in detections]))
        dt = np.array([t - tr.sample.t for tr in tracks])
        gate = np.minimum(0.11, 0.023 + dt * 0.15)[:, None]
        allowed = (distance <= gate) | (overlap > .16)
        cost = np.where(allowed, .70 * distance / gate + .30 * (1 - overlap), 1e4)
        rows, cols = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(rows, cols) if allowed[i, j]]

    def _update(self, track: Track, detection: Detection, t: float, xy: FloatArray) -> None:
        previous = track.sample
        delta = max(t - previous.t, 1e-3)
        velocity = previous.velocity + (1 - np.exp(-delta / .16)) * (
            (xy - previous.xy) / delta - previous.velocity
        )
        acceleration = (velocity - previous.velocity) / delta
        a, b, c, d = detection.xyxy
        old_a, old_b, old_c, old_d = track.box.xyxy
        aspect = (c - a) / max(d - b, 1)
        previous_aspect = (old_c - old_a) / max(old_d - old_b, 1)
        widened = aspect > (1.2 if self.overhead else 0.82) and aspect > previous_aspect * 1.08
        vertical = float(max(velocity[1], 0))
        track.fall = max(track.fall * np.exp(-delta / 0.7), vertical if widened else 0)
        track.hits += 1
        track.box = detection
        track.history.append(Sample(t, xy, velocity, acceleration))
        while track.history[0].t < t - 5:
            track.history.popleft()

    def step(self, detections: list[Detection], t: float, shape: tuple[int, int]) -> list[Track]:
        h, w = shape
        scale = np.array((w, h))
        self.tracks = {
            key: tr for key, tr in self.tracks.items()
            if t - tr.sample.t <= self.config.track_hold_s
        }
        high = [d for d in detections if d.score >= self.config.confidence]
        low = [d for d in detections if self.config.low_confidence <= d.score < self.config.confidence]
        eligible = list(self.tracks.values())
        first = self._assign(eligible, high, t, scale)
        used_tracks = {i for i, _ in first}
        used_hits = {j for _, j in first}
        unmatched = [tr for i, tr in enumerate(eligible) if i not in used_tracks and tr.hits >= 2]
        matches = [(eligible[i], high[j]) for i, j in first]
        matches.extend((unmatched[i], low[j]) for i, j in self._assign(unmatched, low, t, scale))
        for tr, detection in matches:
            self._update(tr, detection, t, detection.anchor(self.overhead) / scale)
        for j, detection in enumerate(high):
            if j not in used_hits:
                track = Track(self.next_id, detection)
                track.history.append(Sample(t, detection.anchor(self.overhead) / scale,
                                             np.zeros(2), np.zeros(2)))
                self.tracks[track.id] = track
                self.next_id += 1
        return [tr for tr in self.tracks.values() if tr.sample.t == t]

    def clear(self) -> None:
        self.tracks.clear()
        self.next_id = 1
