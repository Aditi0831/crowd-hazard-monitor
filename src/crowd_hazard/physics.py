from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from .config import AppConfig, Calibration, Zone
from .perception import FloatArray, Image, Track, synthetic_mask


def project(points: FloatArray, matrix: FloatArray) -> FloatArray:
    points = np.asarray(points, dtype=np.float64)
    xy = points @ matrix[:2, :2].T + matrix[:2, 2]
    denominator = points @ matrix[2, :2] + matrix[2, 2]
    if np.any(np.abs(denominator) < 1e-7):
        raise ValueError("Calibration sends part of the image to infinity")
    return xy / denominator[..., None]


def homography(calibration: Calibration | None) -> FloatArray:
    if calibration is None:
        return np.eye(3)
    source = np.asarray(calibration.image, dtype=np.float32)
    target = np.asarray(calibration.ground_m, dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    corners = np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
    denominator = corners @ matrix[2, :2] + matrix[2, 2]
    if abs(np.linalg.det(matrix)) < 1e-9 or min(denominator) * max(denominator) <= 0:
        raise ValueError("Calibration must be invertible over the image")
    project(corners, matrix)
    return matrix


def world_velocity(xy: FloatArray, velocity: FloatArray, matrix: FloatArray) -> FloatArray:
    step = 1e-4
    # One-sided differences point into the image at its boundary.
    offset = velocity * step
    reverse = np.any(((xy + offset) < 0) | ((xy + offset) > 1), axis=-1)
    step = np.where(reverse, -step, step)
    valid = np.linalg.norm(velocity, axis=-1) > 0
    result = np.zeros_like(velocity)
    result[valid] = (project(xy[valid] + velocity[valid] * step[valid, None], matrix)
                     - project(xy[valid], matrix)) / step[valid, None]
    return result


def area(points: FloatArray) -> FloatArray:
    return np.abs(np.sum(points[..., 0] * np.roll(points[..., 1], -1, axis=-1)
                         - points[..., 1] * np.roll(points[..., 0], -1, axis=-1),
                         axis=-1)) / 2


def pressure(density: float, vectors: FloatArray) -> float:
    return float(density * vectors.var(axis=0).sum()) if len(vectors) else 0.0


def differential(vectors: FloatArray, centers: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Divergence and signed scalar curl on a projected 2D grid."""
    x_r, x_c = np.gradient(centers[..., 0])
    y_r, y_c = np.gradient(centers[..., 1])
    u_r, u_c = np.gradient(vectors[..., 0])
    v_r, v_c = np.gradient(vectors[..., 1])
    determinant = x_c * y_r - x_r * y_c
    u_x = (u_c * y_r - u_r * y_c) / determinant
    u_y = (x_c * u_r - x_r * u_c) / determinant
    v_x = (v_c * y_r - v_r * y_c) / determinant
    v_y = (x_c * v_r - x_r * v_c) / determinant
    return u_x + v_y, v_x - u_y


def direction_stats(vectors: FloatArray, floor: float) -> tuple[float, float]:
    speed = np.linalg.norm(vectors, axis=1)
    moving = vectors[speed >= floor]
    if len(moving) < 2:
        return 0., 0.
    theta = (np.arctan2(moving[:, 1], moving[:, 0]) + np.pi / 8) % (2 * np.pi)
    bins = np.floor(theta * (8 / (2 * np.pi))).astype(int) % 8
    counts = np.bincount(bins, minlength=8) / len(moving)
    used = counts[counts > 0]
    entropy = float(-(used * np.log(used)).sum() / np.log(8))
    opposition = 2 * sum(min(counts[i], counts[i + 4]) for i in range(4))
    return entropy, float(opposition)


@dataclass(frozen=True)
class ZoneStats:
    id: str
    name: str
    density: float
    count: float
    tracks: int
    density_unit: str
    speed: float
    speed_unit: str
    velocity: tuple[float, float]
    dominant_direction_deg: float | None
    pressure: float
    divergence: float
    curl: float
    entropy: float
    kinetic_energy: float
    confidence: float
    density_method: str
    features: tuple[float, ...]

    def public(self) -> dict[str, Any]:
        values = asdict(self)
        del values["features"]
        return values


@dataclass
class SceneStats:
    zones: list[ZoneStats]
    cells: list[list[float]]


@dataclass
class ZoneGrid:
    zone: Zone
    raster: Image
    weights: FloatArray
    image_area: float
    ground_area: float


class FeatureEngine:
    def __init__(self, config: AppConfig, *, demo: bool):
        settings = config.physics
        self.cols, self.rows = settings.columns, settings.rows
        self.motion_floor = settings.motion_floor
        self.ground_floor = settings.ground_motion_floor
        self.fall_floor = settings.fall_vertical_speed
        self.flow_width = config.perception.flow_width
        self.flow_mode = config.perception.flow
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.reference = 113 / (768 * 432) if demo else config.perception.silhouette_fraction
        self.demo = demo
        self.calibrated = config.calibration is not None
        self.matrix = homography(config.calibration)
        self.zones = config.zones
        self.background = cv2.createBackgroundSubtractorMOG2(history=180, detectShadows=False)
        self.previous: Image | None = None
        self.last_time = 0.0
        self.mask_frames = 0
        self.geometry: list[ZoneGrid] = []
        rows, cols = self.rows, self.cols
        xs, ys = np.meshgrid(np.arange(cols) / cols, np.arange(rows) / rows)
        self.centers = np.stack((xs + 0.5 / cols, ys + 0.5 / rows), axis=-1)
        self.ground_centers = project(self.centers, self.matrix)
        corner = np.stack((xs, ys), axis=-1)
        cells = np.stack([corner + delta for delta in [(0, 0), (1 / cols, 0),
                         (1 / cols, 1 / rows), (0, 1 / rows)]], axis=-2)
        self.cell_areas = area(project(cells, self.matrix)).ravel()

    def _ids(self, points: FloatArray) -> np.ndarray:
        slots = np.clip((points * [self.cols, self.rows]).astype(int),
                        0, [self.cols - 1, self.rows - 1])
        return slots[:, 1] * self.cols + slots[:, 0]

    def _setup(self, shape: tuple[int, int]) -> None:
        h, w = shape
        ys, xs = np.indices(shape)
        self.pixels = np.stack(((xs.ravel() + .5) / w, (ys.ravel() + .5) / h), axis=-1)
        self.pixel_ids = self._ids(self.pixels)
        self.geometry = []
        for zone in self.zones:
            polygon = np.asarray(zone.polygon, dtype=np.float64)
            raster = np.zeros(shape, np.uint8)
            vertices = np.rint(polygon * (w - 1, h - 1)).astype(np.int32)
            cv2.fillPoly(raster, [vertices], 1)
            weights = np.bincount(self.pixel_ids, weights=raster.ravel(), minlength=self.rows * self.cols)
            self.geometry.append(ZoneGrid(zone, raster, weights, float(area(polygon)),
                                          float(area(project(polygon, self.matrix)))))

    def _motion(self, image: Image, t: float) -> tuple[FloatArray, np.ndarray | None]:
        height = max(24, round(self.flow_width * image.shape[0] / image.shape[1]))
        small = cv2.resize(image, (self.flow_width, height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if not self.geometry or self.geometry[0].raster.shape != gray.shape:
            self._setup(gray.shape)
            self.previous = None
        delta = t - self.last_time
        field = np.zeros((*gray.shape, 2), np.float32)
        if self.previous is not None and .001 < delta <= .65:
            if self.flow_mode == "dis":
                field = -self.dis.calc(gray, self.previous, None)
            else:
                field = -cv2.calcOpticalFlowFarneback(gray, self.previous, None, .5, 3, 15, 3, 5, 1.2, 0)
        self.previous = gray
        self.last_time = t
        mask = None
        if self.demo:
            full = synthetic_mask(image)
            mask = cv2.resize(full.astype(np.float32) / 255, gray.shape[::-1],
                              interpolation=cv2.INTER_AREA)
        elif self.reference is not None:
            foreground = self.background.apply(small, learningRate=.003)
            self.mask_frames += 1
            if self.mask_frames >= 24:
                mask = foreground.astype(np.float32) / 255
        return field.reshape(-1, 2) / (np.array(gray.shape[::-1]) * max(delta, .001)), mask

    def _field(self, ids: np.ndarray, vectors: FloatArray) -> tuple[FloatArray, FloatArray]:
        size = self.rows * self.cols
        groups = np.bincount(ids, minlength=size)
        sums = np.column_stack([np.bincount(ids, weights=vectors[:, i], minlength=size)
                                for i in range(2)])
        return sums / np.maximum(groups[:, None], 1), groups

    def step(self, image: Image, tracks: list[Track], t: float) -> SceneStats:
        optical, mask = self._motion(image, t)
        points = np.array([tr.sample.xy for tr in tracks], dtype=float).reshape(-1, 2)
        velocities = np.array([tr.sample.velocity for tr in tracks], dtype=float).reshape(-1, 2)
        ids = self._ids(points)
        field, track_count = self._field(ids, velocities)
        active = np.linalg.norm(optical, axis=1) > self.motion_floor
        if mask is not None:
            active &= mask.ravel() > .13
        # High motion outside detections contributes only where some crowd is visible.
        optical_idx = np.flatnonzero(active)[::5]
        flow_ids = self.pixel_ids[optical_idx]
        flow_field, flow_count = self._field(flow_ids, optical[optical_idx])
        estimate = track_count.astype(float)
        if mask is not None and self.reference is not None:
            foreground = np.bincount(self.pixel_ids, weights=mask.ravel(), minlength=len(track_count))
            estimate = np.maximum(estimate, foreground / (mask.size * self.reference))
        inadequate = (track_count < 2) & (estimate >= .35) & (flow_count >= 2)
        field[inadequate] = flow_field[inadequate]
        filled = field.reshape(self.rows, self.cols, 2)
        image_div, _ = differential(filled, self.centers)
        ground_field = world_velocity(self.centers, filled, self.matrix) if self.calibrated else filled
        div, curl = differential(ground_field, self.ground_centers)
        take_tracks = ~inadequate[ids]
        take_flow = inadequate[flow_ids]
        sample_ids = np.concatenate((ids[take_tracks], flow_ids[take_flow]))
        sample_motion = np.concatenate((velocities[take_tracks], optical[optical_idx[take_flow]]))
        if self.calibrated:
            sample_xy = np.concatenate((points[take_tracks], self.pixels[optical_idx[take_flow]]))
            sample_motion = world_velocity(sample_xy, sample_motion, self.matrix)
        means, sample_counts = self._field(sample_ids, sample_motion)
        totals = np.bincount(sample_ids, weights=np.square(sample_motion).sum(axis=1),
                             minlength=len(track_count))
        variance = np.maximum(totals / np.maximum(sample_counts, 1) - np.square(means).sum(axis=1), 0.)
        peak = estimate / self.cell_areas
        cells = np.column_stack((self.centers.reshape(-1, 2), field, peak, peak * variance))
        scene = SceneStats([], cells.round(5).tolist())
        for geometry in self.geometry:
            poly = np.asarray(geometry.zone.polygon, np.float32)
            inside = np.array([cv2.pointPolygonTest(poly, tuple(point), False) >= 0
                               for point in points], dtype=bool)
            raster = geometry.raster
            track_total = int(inside.sum())
            count = float(track_total)
            if mask is not None and self.reference is not None:
                count = max(count, float(np.sum(mask * raster) / (self.reference * mask.size)))
            motion = velocities[inside]
            motion_points = points[inside]
            fallback = optical_idx[(raster.ravel()[optical_idx] > 0)
                                   & inadequate[self.pixel_ids[optical_idx]]]
            # Limit optical samples so one cell cannot overwhelm all sparse tracks.
            if len(fallback):
                take = min(len(fallback), max(3, min(16, len(motion))))
                fallback = fallback[np.linspace(0, len(fallback) - 1, take, dtype=int)]
                motion = np.concatenate((motion, optical[fallback]))
                motion_points = np.concatenate((motion_points, self.pixels[fallback]))
            ground = world_velocity(motion_points, motion, self.matrix) if self.calibrated else motion
            ground_speed = np.linalg.norm(ground, axis=1)
            image_speed = np.linalg.norm(motion, axis=1)
            speed = float(ground_speed.mean()) if len(ground_speed) else 0.
            velocity = tuple(ground.mean(axis=0).tolist()) if len(ground) else (0., 0.)
            density = count / geometry.ground_area
            image_density = count / geometry.image_area
            entropy, opposition = direction_stats(motion, self.motion_floor)
            weights = geometry.weights * np.minimum(estimate, 3)
            weight_total = max(weights.sum(), 1.0)
            load = float(np.sum(weights * estimate) / weight_total)
            mean_image_speed = float(image_speed.mean()) if len(image_speed) else 0.
            compression = float(np.sum(weights * np.maximum(0, -image_div.ravel())) / weight_total)
            fall = float(max((tr.fall for tr, keep in zip(tracks, inside) if keep), default=0.))
            stagnation = load * max(0., 1 - mean_image_speed / .06)
            feature = (count, image_density, load, mean_image_speed, pressure(image_density, motion),
                       entropy, opposition, compression, stagnation, fall / self.fall_floor)
            entropy_ground, _ = direction_stats(ground, self.ground_floor if self.calibrated else self.motion_floor)
            moving = ground[ground_speed >= (self.ground_floor if self.calibrated else self.motion_floor)]
            dominant = None
            if moving.size:
                angles = np.degrees(np.arctan2(moving[:, 1], moving[:, 0]))
                bins = np.rint(angles / 45).astype(int) % 8
                dominant = float(45 * np.bincount(bins, minlength=8).argmax())
            scene.zones.append(ZoneStats(
                geometry.zone.id, geometry.zone.name, density, count, track_total,
                "people/m²" if self.calibrated else "people/frame area",
                speed, "m/s" if self.calibrated else "frame units/s", velocity, dominant,
                pressure(density, ground), float(np.dot(weights, div.ravel()) / weight_total),
                float(np.dot(weights, curl.ravel()) / weight_total), entropy_ground,
                float(.5 * np.square(ground_speed).mean()) if len(ground) else 0.,
                float(track_total / max(count, 1)), "tracks + foreground" if count > track_total + .01 else "tracks",
                feature,
            ))
        return scene
