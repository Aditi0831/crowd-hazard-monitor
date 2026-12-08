from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2

from .capture import FrameGrabber, validate_source
from .config import AppConfig
from .events import EventStore
from .pipeline import Pipeline, Result, annotate, encode

LOG = logging.getLogger(__name__)


class Monitor:
    def __init__(self, config: AppConfig):
        self.config = config
        self.store = EventStore(config.storage)
        self.control = threading.RLock()
        self.latest: tuple[int, Result] | None = None
        self.generation = 0
        self.state = "idle"
        self.stats: dict[str, Any] = {}
        self.stop_signal = threading.Event()
        self.worker: threading.Thread | None = None
        self.grabber: FrameGrabber | None = None

    def start(self, config: AppConfig) -> None:
        validate_source(config)
        with self.control:
            self._stop()
            if self.worker is not None and self.worker.is_alive():
                raise RuntimeError("The previous input is still closing")
            if self.grabber is not None and self.grabber.worker.is_alive():
                raise RuntimeError("The previous capture device is still closing")
            if config.storage != self.config.storage:
                self.store = EventStore(config.storage)
            self.config = config
            self.generation += 1
            self.latest = None
            self.stats = {}
            self.state = "opening"
            self.stop_signal = threading.Event()
            self.worker = threading.Thread(target=self._run, args=(config,), name="monitor", daemon=True)
            self.worker.start()

    def change(self, update: Callable[[AppConfig], AppConfig]) -> None:
        with self.control:
            self.start(update(self.config))

    def _stop(self) -> None:
        self.stop_signal.set()
        if self.grabber is not None:
            self.grabber.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=2 + self.config.capture.timeout_ms / 1000)

    def close(self) -> None:
        with self.control:
            self._stop()

    def metrics(self) -> dict:
        latest = self.latest
        state = self.state
        if state == "running" and self.grabber is not None:
            state = self.grabber.state
        age = time.perf_counter() - self.stats.get("processed_at", time.perf_counter())
        if state == "running" and latest and age > 2.5:
            state = "stalled"
        return {"status": state, "generation": self.generation,
                "source": self.config.source.scenario if self.config.source.mode == "demo" else self.config.source.mode,
                "processed": self.stats.get("processed", 0), "dropped": self.stats.get("dropped", 0),
                "fps": self.stats.get("fps", 0.), "error": self.stats.get("error"),
                "stages_ms": latest[1].payload["latency_ms"] if latest else {}}

    def _run(self, config: AppConfig) -> None:
        grabber: FrameGrabber | None = None
        try:
            pipeline = Pipeline(config)
            grabber = FrameGrabber(config)
            self.grabber = grabber
            grabber.start()
            seq, cycle = 0, -1
            last_t = float("-inf")
            last_done, fps = 0., 0.
            frames, dropped = 0, 0
            while not self.stop_signal.is_set():
                packet = grabber.after(seq)
                if packet is None:
                    if grabber.state in {"ended", "error"}:
                        self.state = grabber.state
                        if grabber.state == "error":
                            self.stats["error"] = "Unable to open or read the video source"
                        return
                    self.state = grabber.state
                    continue
                dropped += max(0, packet.sequence - seq - 1)
                seq = packet.sequence
                advance = packet.cycle != cycle
                if advance:
                    last_t = float("-inf")
                wrong_stride = not advance and (seq - 1) % config.capture.frame_stride != 0
                too_soon = packet.time_s - last_t + 1e-8 < 1 / config.capture.max_fps
                if wrong_stride or too_soon:
                    dropped += 1
                    continue
                cycle, last_t = packet.cycle, packet.time_s
                result = pipeline.step(packet)
                now = time.perf_counter()
                if last_done and now - last_done < 2:
                    estimated = 1 / max(now - last_done, .002)
                    fps = .9 * fps + .1 * estimated if fps else estimated
                last_done = now
                frames += 1
                self.stats = {"processed": frames, "dropped": dropped,
                              "fps": round(fps, 1), "processed_at": now}
                self.latest = self.generation, result
                self.state = "running"
                self._archive(result, config.source.mode)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            LOG.error("monitor_failed error_type=%s", type(error).__name__)
            self.state = "error"
            self.stats["error"] = "The input or analysis configuration could not be initialized"
        finally:
            if grabber is not None:
                grabber.close()

    def _archive(self, result: Result, mode: str) -> None:
        if not result.new_alerts:
            return
        try:
            snapshot = encode(annotate(result.frame, result.payload))
            for zone in result.new_alerts:
                self.store.record(zone, snapshot, result.payload["time_s"], mode)
            if mode == "demo":
                self.store.prune_demo()
        except (OSError, ValueError, sqlite3.Error):
            LOG.error("incident_archive_failed")
            self.stats["error"] = "Could not archive an incident"
