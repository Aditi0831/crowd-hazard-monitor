from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from .config import Thresholds


class Level(IntEnum):
    NORMAL = 0
    ELEVATED = 1
    WARNING = 2
    CRITICAL = 3


@dataclass
class AlertState:
    level: Level = Level.NORMAL
    pending: Level = Level.NORMAL
    since: float = 0.
    warning_at: float = float("-inf")


class AlertMachine:
    def __init__(self, settings: Thresholds):
        self.config = settings
        self.cutoffs = [0., settings.elevated, settings.warning, settings.critical]
        self.zones: dict[str, AlertState] = {}

    def step(self, zone: str, score: float, t: float) -> tuple[Level, bool]:
        state = self.zones.setdefault(zone, AlertState())
        desired = Level(sum(score >= bound for bound in self.cutoffs[1:]))
        if desired < state.level and score >= self.cutoffs[state.level] - self.config.margin:
            desired = state.level
        if (state.level < Level.WARNING and desired == Level.WARNING
                and t - state.warning_at < self.config.cooldown_s):
            desired = Level.ELEVATED
        if state.pending != desired:
            state.pending = desired
            state.since = t
        rising = desired > state.level
        wait = self.config.clear_s
        if rising:
            wait = self.config.elevated_rise_s if desired == Level.ELEVATED else self.config.rise_s
        if desired == state.level or t - state.since + 1e-9 < wait:
            return state.level, False
        state.level = desired
        if rising and desired >= Level.WARNING:
            state.warning_at = t
        return state.level, rising
