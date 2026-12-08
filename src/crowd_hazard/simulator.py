from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import Scenario

DEMO_SEED = 2026
WIDTH, HEIGHT = 768, 432


@dataclass(frozen=True)
class Simulation:
    scenario: Scenario
    seed: int = DEMO_SEED
    seconds: float = 18
    fps: int = 20
    onset_s: float = 10
    people: int | None = None

    def __post_init__(self) -> None:
        if not (1 <= self.seconds <= 300 and 5 <= self.fps <= 60):
            raise ValueError("Use 1–300 seconds and 5–60 FPS")
        if self.people is not None and not 4 <= self.people <= 200:
            raise ValueError("Use 4–200 particles")
        if self.scenario != "normal" and not 4 <= self.onset_s < self.seconds:
            raise ValueError("Onset must be between 4 seconds and the end of the video")


@dataclass(frozen=True)
class CrowdFrame:
    time_s: float
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    down: NDArray[np.float64]


class Crowd:
    def __init__(self, config: Simulation):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        low, high = (18, 36) if config.scenario == "normal" else (27, 42)
        count = config.people or int(self.rng.integers(low, high))
        self.positions = self.rng.uniform([0.06, 0.15], [0.92, 0.86], (count, 2))
        self.velocities = np.zeros_like(self.positions)
        self.speeds = self.rng.uniform(0.045, 0.10, size=count)
        self.lanes = self.positions[:, 1].copy()
        self.fall_index = int(np.argmin(np.linalg.norm(self.positions - (0.36, 0.51), axis=1)))
        self.phase = self.rng.uniform(0, 2 * np.pi, size=count)
        self.groups = np.where(self.positions[:, 0] > 0.54, -1.0, 1.0)
        self.down = np.zeros(count)
        self.index = 0

    def step(self) -> CrowdFrame:
        settings = self.config
        time_s = self.index / settings.fps
        remaining = settings.onset_s - time_s
        ramp = float(np.clip((6.5 - remaining) / 6.5, 0, 1))
        position = self.positions
        desired = np.column_stack((self.speeds, np.clip(self.lanes - position[:, 1], -.05, .05)))
        compress = settings.scenario in {"bottleneck", "turbulence", "scatter"}
        if compress:
            target = np.array([0.63, 0.53])
            offset = target - position
            attraction = np.clip(offset * 0.60, -0.15, 0.15)
            desired = desired * (1 - ramp) + attraction * ramp
            if settings.scenario == "turbulence":
                desired += ramp**1.9 * 0.13 * np.column_stack((
                    np.cos(4.5 * time_s + self.phase),
                    np.sin(5.8 * time_s + self.phase),
                ))
            if settings.scenario == "scatter" and remaining <= 0:
                desired = -offset * (0.46 + self.speeds[:, None])
                desired *= np.clip((time_s - settings.onset_s) * 2 + 0.3, 0, 1)
        if settings.scenario == "counterflow":
            desired[:, 0] *= np.where(self.groups < 0, 1 - 2 * np.clip(ramp * 2.5, 0, 1), 1)
            desired[:, 1] = (0.52 - position[:, 1]) * ramp * 0.52
        if settings.scenario == "fall":
            i = self.fall_index
            stumble = float(np.clip((2.8 - remaining) / 2.8, 0, 1))
            self.down[i] = stumble**2 if remaining <= 1.4 else 0
            desired[i] += [-stumble * (0.09 + self.speeds[i]), stumble * 0.22]
            if remaining < -0.50:
                desired[i] = 0
                self.velocities[i] *= 0.5

        displacement = position[:, None, :] - position[None, :, :]
        # Scale the y-axis before measuring distance in this rectangular scene.
        displacement[..., 1] *= HEIGHT / WIDTH
        distance = np.linalg.norm(displacement, axis=2)
        body_radius = 0.019 if compress else 0.024
        spacing = np.maximum(body_radius - distance, 0) * (3.4 - 1.2 * ramp * compress)
        repulsion = np.sum(
            displacement * (spacing / np.maximum(distance, 1e-5))[..., None], axis=1
        )
        repulsion[:, 1] *= WIDTH / HEIGHT
        acceleration = (desired - self.velocities) / .28 + repulsion / .28
        self.velocities += acceleration / settings.fps
        self.velocities = np.clip(self.velocities, -.34, .34)
        self.positions += self.velocities / settings.fps
        free_flow = settings.scenario in {"normal", "fall"} or ramp < .25
        wrapped = self.positions[:, 0] > 1.02
        if free_flow:
            self.positions[wrapped, 0] = -.02
        else:
            self.positions[:, 0] = np.clip(self.positions[:, 0], .035, .965)
        self.positions[:, 1] = np.clip(self.positions[:, 1], 0.09, 0.91)
        self.index += 1
        return CrowdFrame(time_s, self.positions.copy(), self.velocities.copy(), self.down.copy())


def scene() -> NDArray[np.uint8]:
    frame = np.full((HEIGHT, WIDTH, 3), (31, 28, 24), np.uint8)
    cv2.rectangle(frame, (14, 26), (WIDTH - 15, HEIGHT - 27), (42, 38, 32), -1)
    for x in range(32, WIDTH, 32):
        cv2.line(frame, (x, 26), (x, HEIGHT - 27), (48, 44, 38), 1)
    for y in range(40, HEIGHT - 26, 32):
        cv2.line(frame, (14, y), (WIDTH - 15, y), (48, 44, 38), 1)
    cv2.rectangle(frame, (14, 26), (WIDTH - 15, HEIGHT - 27), (75, 67, 56), 1)
    for x in (14, WIDTH - 16):
        cv2.line(frame, (x, 172), (x, 257), (112, 145, 129), 3)
    return frame


def render(background: NDArray[np.uint8], agents: CrowdFrame) -> NDArray[np.uint8]:
    frame = background.copy()
    for (x, y), down in zip(agents.positions, agents.down):
        cx, cy = round(x * WIDTH), round(y * HEIGHT)
        cv2.ellipse(frame, (cx + 2, cy + 3), (8, 6), 0, 0, 360, (25, 22, 20), -1)
        cv2.ellipse(frame, (cx, cy), (7 + round(5 * down), 9 - round(4 * down)),
                    0, 0, 360, (123, 137, 124), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy), (5 + round(7 * down), 6 - round(3 * down)),
                    0, 0, 360, (220, 216, 72), -1)
    return frame


def video_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    codec = "MJPG" if path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Unable to open {path.suffix} video writer")
    return writer


def generate_video(path: Path, settings: Simulation, *, annotations: bool = True) -> Path:
    if path.suffix.lower() not in {".mp4", ".avi"}:
        raise ValueError("Save the demo as MP4 or AVI")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid4().hex}{path.suffix}")
    background, crowd = scene(), Crowd(settings)
    writer = video_writer(temporary, settings.fps, (WIDTH, HEIGHT))
    try:
        for _ in range(round(settings.seconds * settings.fps)):
            writer.write(render(background, crowd.step()))
        writer.release()
        os.replace(temporary, path)
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)
    if annotations:
        path.with_suffix(".json").write_text(json.dumps({
            "scenario": settings.scenario, "seed": settings.seed, "fps": settings.fps,
            "duration_s": settings.seconds, "people": len(crowd.positions),
            "onset_s": settings.onset_s if settings.scenario != "normal" else None,
        }, indent=2), encoding="utf-8")
    return path
