from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .alerts import AlertMachine, Level
from .capture import Frame
from .config import AppConfig
from .forecast import Forecaster
from .perception import Image, Tracker, make_detector
from .physics import FeatureEngine

LOG = logging.getLogger(__name__)
STAGES = ("decode", "detect", "track", "flow/physics", "hazard_predict", "render")
PALETTE = {
    "NORMAL": (175, 205, 104), "ELEVATED": (95, 213, 237),
    "WARNING": (66, 155, 248), "CRITICAL": (104, 87, 248),
}


@dataclass
class Result:
    jpeg: bytes
    payload: dict[str, Any]
    new_alerts: list[dict[str, Any]]
    frame: Image


def encode(image: Image) -> bytes:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise OSError("Could not encode a video frame")
    return data.tobytes()


def annotate(frame: Image, payload: dict[str, Any]) -> Image:
    output = frame.copy()
    height, width = output.shape[:2]
    for zone in payload["zones"]:
        poly = np.rint(np.array(zone["polygon"]) * (width - 1, height - 1)).astype(np.int32)
        color = PALETTE[zone["level"]]
        cv2.polylines(output, [poly], True, color, 2, cv2.LINE_AA)
        if zone["level"] != "NORMAL":
            x, y = poly[0]
            caption = f"{zone['id']}  {zone['level']}  {zone['risk']['score']:.0f}/100"
            cv2.putText(output, caption, (int(x) + 5, max(21, int(y) + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
    for track in payload["tracks"]:
        a, b, c, d = (int(v) for v in track["box"])
        cv2.rectangle(output, (a, b), (c, d), (204, 218, 183), 1)
    return output


class Pipeline:
    def __init__(self, config: AppConfig, *, synthetic: bool | None = None):
        self.config = config
        self.synthetic = (config.source.mode == "demo" or config.perception.detector == "synthetic"
                          if synthetic is None else synthetic)
        cv2.setNumThreads(2)
        self.detector = make_detector(config.perception, self.synthetic)
        self.reset()

    def reset(self) -> None:
        self.tracker = Tracker(self.config.perception, overhead=self.synthetic)
        self.features = FeatureEngine(self.config, demo=self.synthetic)
        self.forecast = Forecaster(self.config.forecast)
        self.alerts = AlertMachine(self.config.forecast.thresholds)
        self.last_cycle = -1
        self.polygons = {zone.id: zone.polygon for zone in self.config.zones}

    def step(self, packet: Frame) -> Result:
        if packet.cycle != self.last_cycle:
            if self.last_cycle >= 0:
                self.reset()
            self.last_cycle = packet.cycle
        started = time.perf_counter()
        image = packet.image
        height, width = image.shape[:2]
        limit = self.config.capture.max_width
        if width > limit:
            image = cv2.resize(image, (limit, max(1, round(height * limit / width))),
                               interpolation=cv2.INTER_AREA)
        detections = self.detector.detect(image)
        detected = time.perf_counter()
        tracks = self.tracker.step(detections, packet.time_s, image.shape[:2])
        tracked = time.perf_counter()
        stats = self.features.step(image, tracks, packet.time_s)
        measured = time.perf_counter()
        zones, events = [], []
        for feature in stats.zones:
            risk = self.forecast.step(feature, packet.time_s)
            current, raised = self.alerts.step(feature.id, risk.score, packet.time_s)
            zone = {
                **feature.public(), "polygon": self.polygons[feature.id],
                "level": current.name, "risk": vars(risk),
            }
            if raised:
                events.append(zone)
            zones.append(zone)
        predicted = time.perf_counter()
        track_data = []
        for tr in tracks:
            if tr.hits < 2:
                continue
            history = list(tr.history)[-36::4]
            if not history or history[-1] is not tr.sample:
                history.append(tr.sample)
            track_data.append({
                "id": tr.id, "box": [round(float(v), 1) for v in tr.box.xyxy],
                "trail": [[round(v, 4) for v in sample.xy] for sample in history],
            })
        jpeg = encode(image)
        ended = time.perf_counter()
        timing = [packet.decode_ms, (detected - started) * 1000, (tracked - detected) * 1000,
                  (measured - tracked) * 1000, (predicted - measured) * 1000, (ended - predicted) * 1000]
        payload = {
            "seq": packet.sequence, "cycle": packet.cycle, "time_s": round(packet.time_s, 3),
            "width": image.shape[1], "height": image.shape[0], "detector": self.detector.name,
            "forecast_domain": self.forecast.domain, "zones": zones, "tracks": track_data,
            "cells": stats.cells, "grid": [self.config.physics.columns, self.config.physics.rows],
            "level": max((Level[z["level"]] for z in zones), default=Level.NORMAL).name,
            "latency_ms": dict(zip(STAGES, (round(v, 3) for v in timing))),
            "frame_age_ms": round((ended - packet.grabbed_at) * 1000, 1),
        }
        return Result(jpeg, payload, events, image)
