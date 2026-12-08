from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import AppConfig, Capture, Source
from .simulator import DEMO_SEED, Simulation, generate_video

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    sequence: int
    cycle: int
    time_s: float
    grabbed_at: float
    decode_ms: float
    image: NDArray[np.uint8]


def video_fps(handle: cv2.VideoCapture) -> float:
    fps = handle.get(cv2.CAP_PROP_FPS)
    return fps if math.isfinite(fps) and 1 <= fps <= 240 else 25.0


def read_file(path: Path) -> Iterator[Frame]:
    handle = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not handle.isOpened():
            raise OSError("Unable to open video file")
        fps = video_fps(handle)
        index = 0
        while True:
            started = time.perf_counter()
            ok, image = handle.read()
            now = time.perf_counter()
            if not ok:
                return
            yield Frame(index + 1, 0, index / fps, now, (now - started) * 1000, image)
            index += 1
    finally:
        handle.release()


def validate_source(config: AppConfig) -> None:
    source = config.source
    if source.mode == "file" and not Path(source.path or "").is_file():
        raise ValueError("The video file does not exist on the server")


class FrameGrabber:
    """A single producer owns each VideoCapture and replaces the latest frame."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.stop = threading.Event()
        self.ready = threading.Condition()
        self.latest: Frame | None = None
        self.state = "opening"
        self.sequence = 0
        self.worker = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self) -> None:
        self.worker.start()

    def close(self) -> None:
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        self.worker.join(timeout=self.config.capture.timeout_ms / 1000 + 1)

    def after(self, sequence: int, timeout: float = 0.25) -> Frame | None:
        with self.ready:
            self.ready.wait_for(lambda: self.stop.is_set() or self.state in {"ended", "error"}
                                or (self.latest is not None and self.latest.sequence > sequence),
                                timeout=timeout)
            if self.latest is not None and self.latest.sequence > sequence:
                return self.latest
            return None

    def _state(self, state: str) -> None:
        with self.ready:
            self.state = state
            self.ready.notify_all()

    @staticmethod
    def _open(source: Source, path: str, options: Capture) -> cv2.VideoCapture:
        if source.mode == "webcam":
            handle = cv2.VideoCapture(source.device)
            handle.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return handle
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, options.timeout_ms,
                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, options.timeout_ms]
        return cv2.VideoCapture(path, cv2.CAP_FFMPEG, params)

    def _run(self) -> None:
        config = self.config
        source = config.source
        live = source.mode in {"stream", "webcam"}
        path = source.path or ""
        try:
            if source.mode == "demo":
                demo = config.storage / "demos" / f"v1-{source.scenario}-{DEMO_SEED}.mp4"
                if not demo.exists():
                    generate_video(demo, Simulation(source.scenario), annotations=False)
                path = str(demo)
            cycle = 0
            while not self.stop.is_set():
                handle = self._open(source, path, config.capture)
                prior = self.sequence
                try:
                    if handle.isOpened():
                        self._read(handle, cycle, live)
                    elif not live or source.mode == "webcam":
                        self._state("error")
                        return
                finally:
                    handle.release()
                if not live and self.sequence == prior and not self.stop.is_set():
                    self._state("error")
                    return
                if not live and not source.loop:
                    self._state("ended")
                    return
                cycle += 1
                if live:
                    self._state("reconnecting")
                    self.stop.wait(config.capture.reconnect_s)
        except (OSError, ValueError, cv2.error):
            LOG.error("capture_failed mode=%s", source.mode)
            self._state("error")

    def _read(self, handle: cv2.VideoCapture, cycle: int, live: bool) -> None:
        start = time.perf_counter()
        fps = video_fps(handle)
        index = 0
        self._state("running")
        while not self.stop.is_set():
            if not live and self.stop.wait(max(0, start + index / fps - time.perf_counter())):
                return
            before = time.perf_counter()
            ok, image = handle.read()
            now = time.perf_counter()
            if not ok:
                return
            self.sequence += 1
            timestamp = now - start if live else index / fps
            packet = Frame(self.sequence, cycle, timestamp, now, (now - before) * 1000, image)
            with self.ready:
                self.latest = packet
                self.ready.notify_all()
            index += 1
