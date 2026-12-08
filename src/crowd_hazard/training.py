from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import read_file
from .config import AppConfig, SCENARIOS, Scenario
from .datasets import read_manifest
from .forecast import FEATURES, LABELS, FeatureWindow, Forecaster, calibrated
from .perception import FloatArray, SyntheticDetector, Tracker, make_detector
from .physics import FeatureEngine, ZoneStats
from .simulator import Crowd, Simulation, render, scene


@dataclass
class Example:
    time: float
    vector: FloatArray | None
    stats: ZoneStats


@dataclass
class Run:
    scenario: Scenario
    onset: float
    name: str | int
    examples: list[Example]


def collect(config: AppConfig, count: int, seed: int) -> list[Run]:
    rng = np.random.default_rng(seed)
    background = scene()
    results = []
    for i in range(count):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        duration = 17.
        onset = float(rng.uniform(8.3, 11))
        settings = Simulation(scenario, seed + i, duration, 10, onset)
        tracker = Tracker(config.perception, overhead=True)
        physics = FeatureEngine(config, demo=True)
        windows = {z.id: FeatureWindow(config.forecast.window_s) for z in config.zones}
        detector = SyntheticDetector()
        crowd = Crowd(settings)
        examples = []
        for _ in range(int(duration * settings.fps)):
            agents = crowd.step()
            image = render(background, agents)
            tracks = tracker.step(detector.detect(image), agents.time_s, image.shape[:2])
            for row in physics.step(image, tracks, agents.time_s).zones:
                vector = windows[row.id].add(agents.time_s, row.features)
                examples.append(Example(agents.time_s, vector, row))
        results.append(Run(scenario, onset, settings.seed, examples))
    return results


def collect_videos(config: AppConfig, manifest: Path) -> list[Run]:
    results = []
    for item in read_manifest(manifest):
        detector = SyntheticDetector() if item.synthetic else make_detector(config.perception, False)
        tracker = Tracker(config.perception, overhead=item.synthetic)
        physics = FeatureEngine(config, demo=item.synthetic)
        windows = {zone.id: FeatureWindow(config.forecast.window_s) for zone in config.zones}
        examples = []
        last = float("-inf")
        for packet in read_file(item.path):
            t = packet.time_s
            if t - last < .1 - 1e-8:
                continue
            image = packet.image
            h, w = image.shape[:2]
            if w > config.capture.max_width:
                image = cv2.resize(image, (config.capture.max_width, max(1, round(h * config.capture.max_width / w))),
                                   interpolation=cv2.INTER_AREA)
            tracks = tracker.step(detector.detect(image), t, image.shape[:2])
            for row in physics.step(image, tracks, t).zones:
                examples.append(Example(t, windows[row.id].add(t, row.features), row))
            last = t
        onset = item.onset_s or 0.
        if not any(example.vector is not None for example in examples) or onset > last:
            raise ValueError(f"Video is shorter than its observation window or annotated onset: {item.path}")
        results.append(Run(item.scenario, onset, item.path.name, examples))
    return results


def label(run: Run, t: float, horizon: float) -> int:
    if run.scenario == "normal" or t + horizon < run.onset:
        return 0
    return LABELS.index(run.scenario)


def flatten(runs: list[Run], horizon: float) -> tuple[FloatArray, np.ndarray]:
    pairs = [(example.vector, label(run, example.time, horizon)) for run in runs
             for example in run.examples if example.vector is not None]
    vectors, labels = zip(*pairs)
    return np.stack(vectors), np.array(labels)


def forecast_evaluation(config: AppConfig, artifact: Path, runs: list[Run]) -> dict:
    from .alerts import AlertMachine, Level

    report: dict = {}
    for run in runs:
        predictor = Forecaster(config.forecast.model_copy(update={"artifact": artifact}))
        state = AlertMachine(config.forecast.thresholds)
        first_warning = None
        raised_alerts = 0
        peak = 0.
        for row in run.examples:
            result = predictor.step(row.stats, row.time)
            level, raised = state.step(row.stats.id, result.score, row.time)
            raised_alerts += int(raised)
            peak = max(peak, result.score)
            if level >= Level.WARNING and first_warning is None:
                first_warning = row.time
        group = report.setdefault(run.scenario, [])
        group.append({
            "sample": run.name, "peak_score": round(peak, 1),
            "warning_s": first_warning, "raised_alerts": raised_alerts,
            "lead_s": (round(run.onset - first_warning, 2)
                       if first_warning is not None and run.scenario != "normal" else None),
        })
    return report


def train(config: AppConfig, output: Path, count: int = 36, manifest: Path | None = None) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    if count < 12 or count % 6:
        raise ValueError("Training run count must be a multiple of six, at least twelve")
    cv2.setNumThreads(2)
    with threadpool_limits(limits=2):
        print(f"Extracting features from {count} training, 12 calibration, and 18 held-out simulations.",
              flush=True)
        development = collect(config, count, 24000)
        supplied = collect_videos(config, manifest) if manifest else []
        development.extend(supplied)
        calibration = collect(config, 12, 41000)
        evaluation = collect(config, 18, 62000)
        models, metrics = [], []
        for horizon in [0, *config.forecast.horizons_s]:
            x, y = flatten(development, horizon)
            xc, yc = flatten(calibration, horizon)
            xt, yt = flatten(evaluation, horizon)
            scaler = StandardScaler().fit(x)
            classifier = LogisticRegression(C=1., max_iter=450).fit(scaler.transform(x), y)
            p = np.clip(1 - classifier.predict_proba(scaler.transform(xc))[:, 0], 1e-6, 1 - 1e-6)
            calibrator = LogisticRegression(C=3.).fit(np.log(p / (1 - p))[:, None], yc > 0)
            slope, offset = float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0])
            held = calibrated(1 - classifier.predict_proba(scaler.transform(xt))[:, 0], slope, offset)
            models.append({
                "horizon_s": horizon, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                "coefficients": classifier.coef_.tolist(), "intercept": classifier.intercept_.tolist(),
                "calibration_scale": slope, "calibration_offset": offset,
            })
            metrics.append({"horizon_s": horizon, "brier": round(brier_score_loss(yt > 0, held), 4),
                            "average_precision": round(average_precision_score(yt > 0, held), 4)})
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "version": 1, "features": FEATURES, "labels": LABELS,
            "window_s": config.forecast.window_s, "domain": "mixed training; synthetic calibration" if supplied
            else "synthetic", "models": models,
        }, indent=2), encoding="utf-8")
        return {"training_runs": count, "supplied_training_videos": len(supplied),
                "calibration_runs": 12, "held_out_runs": 18,
                "held_out_probabilities": metrics,
                "held_out_alerts": forecast_evaluation(config, output, evaluation)}
