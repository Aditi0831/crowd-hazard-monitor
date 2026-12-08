from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.io import loadmat

from .config import Scenario, Settings, Source


@dataclass(frozen=True)
class CountSample:
    image: Path
    points_xy: np.ndarray


def shanghaitech(root: Path) -> Iterator[CountSample]:
    """Read a part's train_data or test_data directory."""
    for image in sorted((root / "images").glob("IMG_*.jpg")):
        annotation = root / "ground_truth" / f"GT_{image.stem}.mat"
        structure = loadmat(annotation, simplify_cells=True)["image_info"]
        points = np.asarray(structure["location"], dtype=float).reshape(-1, 2)
        yield CountSample(image, points)


def ucf_qnrf(root: Path) -> Iterator[CountSample]:
    """Read one Train or Test directory."""
    for image in sorted(root.glob("*.jpg")):
        annotation = root / f"{image.stem}_ann.mat"
        yield CountSample(image, np.asarray(loadmat(annotation)["annPoints"], dtype=float).reshape(-1, 2))


def ucsd_counts(path: Path, *, variable: str = "count") -> np.ndarray:
    """Read a per-frame headcount vector exported from the UCSD count annotations."""
    if path.suffix.lower() == ".mat":
        return np.asarray(loadmat(path)[variable], dtype=int).ravel()
    return np.loadtxt(path, dtype=int, ndmin=1).ravel()


@dataclass(frozen=True)
class BoxSample:
    frame: int
    track_id: int
    xyxy: tuple[float, float, float, float]


def pets2009_mot(path: Path) -> Iterator[BoxSample]:
    """Read a PETS2009 annotation exported as MOTChallenge ground truth."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            frame, identity, x, y, w, h, valid = map(float, row[:7])
            if valid > 0 and w > 0 and h > 0:
                yield BoxSample(int(frame), int(identity), (x, y, x + w, y + h))


@dataclass(frozen=True)
class ClipSample:
    path: Path
    violent: bool


def violent_flows(root: Path) -> Iterator[ClipSample]:
    """Read clip-level labels under Violence/ and NonViolence/."""
    for name, violent in (("Violence", True), ("NonViolence", False)):
        for path in sorted((root / name).rglob("*")):
            if path.is_file() and path.suffix.lower() in {".avi", ".mp4"}:
                yield ClipSample(path, violent)


class LabeledVideo(Settings):
    path: Path
    scenario: Scenario
    onset_s: float | None = None
    synthetic: bool = False


def read_manifest(path: Path) -> list[LabeledVideo]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("A forecast manifest must contain a list of labeled videos")
    entries = []
    seen: set[Path] = set()
    for row in data:
        entry = LabeledVideo.model_validate(row)
        entry.path = (path.resolve().parent / entry.path).resolve()
        Source(mode="file", path=str(entry.path))
        if not entry.path.is_file():
            raise ValueError(f"Missing manifest video {entry.path}")
        if entry.path in seen:
            raise ValueError(f"Duplicate manifest video {entry.path}")
        if entry.scenario == "normal":
            if entry.onset_s is not None:
                raise ValueError("Normal clips must omit onset_s")
        elif entry.onset_s is None or entry.onset_s <= 0:
            raise ValueError("Hazard clips require an onset_s greater than zero")
        entries.append(entry)
        seen.add(entry.path)
    return entries
