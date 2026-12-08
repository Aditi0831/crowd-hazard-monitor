from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import numpy as np

from .config import Forecast
from .perception import FloatArray
from .physics import ZoneStats

LABELS = ("normal", "bottleneck", "counterflow", "fall", "scatter", "turbulence")
NAMES = {
    "bottleneck": "Bottleneck stagnation", "counterflow": "Opposing crowd flow",
    "fall": "Possible fall", "scatter": "Sudden dispersion", "turbulence": "Crowd turbulence",
}
FEATURES = ("people count", "image density", "local crowding", "mean speed",
            "crowd pressure", "directional entropy", "opposing motion",
            "local compression", "stagnation", "downward fall cue")


class FeatureWindow:
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.history: deque[tuple[float, tuple[float, ...]]] = deque(maxlen=1200)

    def add(self, t: float, features: tuple[float, ...]) -> FloatArray | None:
        if self.history and t - self.history[-1][0] > 1:
            self.history.clear()
        self.history.append((t, features))
        while len(self.history) > 1 and self.history[1][0] <= t - self.seconds:
            self.history.popleft()
        if t - self.history[0][0] < self.seconds * .75:
            return None
        values = np.array([value for _, value in self.history])
        return np.concatenate((values[-1], values.mean(axis=0), values[-1] - values[0]))


@dataclass(frozen=True)
class Risk:
    score: float
    current: float
    horizons: dict[str, float]
    category: str | None
    probabilities: dict[str, float]
    trend: float
    explanation: list[str]
    ready: bool


def probabilities(logits: FloatArray) -> FloatArray:
    exponent = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


def calibrated(chance: float | FloatArray, scale: float, offset: float) -> FloatArray:
    p = np.clip(chance, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-np.clip(logit * scale + offset, -35, 35)))


class Forecaster:
    def __init__(self, config: Forecast):
        self.config = config
        location = config.artifact or files("crowd_hazard").joinpath("synthetic_model.json")
        artifact = json.loads(location.read_text(encoding="utf-8"))
        expected = [0, *config.horizons_s]
        if (artifact["version"] != 1 or artifact["features"] != list(FEATURES)
                or artifact["labels"] != list(LABELS) or artifact["window_s"] != config.window_s
                or [model["horizon_s"] for model in artifact["models"]] != expected):
            raise ValueError("Forecast artifact does not match the configured window and horizons")
        self.models = [
            {key: np.asarray(value) if isinstance(value, list) else value for key, value in model.items()}
            for model in artifact["models"]
        ]
        self.windows: dict[str, FeatureWindow] = {}
        self.domain = artifact.get("domain", "unspecified")

    def _guardrails(self, stats: ZoneStats) -> tuple[float, str | None]:
        count, _, load, speed, pressure, entropy, opposition, compression, stagnation, fall = stats.features
        if count >= 2 and fall > .95:
            return min(.94, .64 + fall * .12), "fall"
        if count < 12 or load < 3.5:
            return 0., None
        if pressure > .27 and entropy > .52:
            return min(.96, .52 + pressure * .32 + .16 * entropy), "turbulence"
        if opposition > .57 and .035 < speed:
            return min(.85, .52 + .30 * opposition), "counterflow"
        if stagnation > 3.2 and compression > .045:
            return min(.90, .54 + .066 * stagnation), "bottleneck"
        return 0., None

    def step(self, stats: ZoneStats, t: float) -> Risk:
        history = self.windows.setdefault(stats.id, FeatureWindow(self.config.window_s))
        vector = history.add(t, stats.features)
        if vector is None:
            return Risk(0, 0, {}, None, {}, 0, [], False)
        risk: list[float] = []
        distributions: list[FloatArray] = []
        contributions: list[FloatArray] = []
        for model in self.models:
            standardized = np.clip((vector - model["mean"]) / model["scale"], -6, 6)
            distribution = probabilities(model["coefficients"] @ standardized + model["intercept"])
            chance = float(calibrated(1 - distribution[0], model["calibration_scale"],
                                      model["calibration_offset"]))
            risk.append(chance)
            distributions.append(distribution)
            contributions.append(standardized)
        index = int(np.argmax(risk))
        category_index = int(np.argmax(distributions[index][1:])) + 1
        category = LABELS[category_index]
        guard, guard_category = self._guardrails(stats)
        score = max(risk[index], guard)
        if stats.count < 1:
            score = 0.
            risk = [0.] * len(risk)
        explanation = self._explain(stats, self.models[index], contributions[index], category_index)
        if guard > risk[index] and guard_category is not None:
            category = guard_category
            explanation.insert(0, f"{NAMES[category]} crossed the physics threshold")
        chance = np.maximum.accumulate(risk)
        event_prob = distributions[index][1:] / max(float(distributions[index][1:].sum()), 1e-9)
        return Risk(
            round(100 * score, 1), round(100 * chance[0], 1),
            {f"{h:g}s": round(100 * p, 1) for h, p in zip(self.config.horizons_s, chance[1:])},
            category if score >= 0.2 else None,
            {label: round(float(risk[index] * p), 4) for label, p in zip(LABELS[1:], event_prob)},
            round(float(100 * (chance[-1] - chance[0])), 1), explanation[:3], True,
        )

    @staticmethod
    def _explain(stats: ZoneStats, model: dict[str, Any], vector: FloatArray,
                 category: int) -> list[str]:
        coefficients = model["coefficients"]
        attribution = (coefficients[category] - coefficients[0]) * vector
        chosen: dict[int, str] = {}
        for index in np.argsort(attribution)[::-1]:
            index = int(index)
            if attribution[index] <= 0 or len(chosen) >= 2:
                break
            feature = index % len(FEATURES)
            if feature in chosen:
                continue
            name = FEATURES[feature]
            values = vector * model["scale"] + model["mean"]
            if index >= 2 * len(FEATURES):
                chosen[feature] = f"{name.capitalize()} changed by {values[index]:+.2f} over the observation window"
            else:
                baseline = model["mean"][index]
                chosen[feature] = f"{name.capitalize()} {values[index]:.2f} (training reference {baseline:.2f})"
        return [*chosen.values(),
                f"Density {stats.density:.1f} {stats.density_unit}, "
                f"pressure {stats.pressure:.3f}, divergence {stats.divergence:+.3f}"]
