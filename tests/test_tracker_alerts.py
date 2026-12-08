import pytest

from crowd_hazard.alerts import AlertMachine, Level
from crowd_hazard.config import Perception, Thresholds
from crowd_hazard.perception import Detection, Tracker


def hit(x, confidence=.9):
    return Detection((x, 160, x + 24, 194), confidence)


def test_tracker_keeps_identity_on_low_score_and_gap():
    tracker = Tracker(Perception(), overhead=True)
    a, b = tracker.step([hit(110), hit(420)], 0, (432, 768))
    tracker.step([hit(114), hit(418)], .1, (432, 768))
    assert tracker.step([], .2, (432, 768)) == []
    observed = tracker.step([hit(414, .2), hit(122)], .3, (432, 768))
    assert [track.id for track in observed] == [a.id, b.id]
    assert observed[0].sample.velocity[0] > 0
    assert observed[0].sample.acceleration[0] > 0
    current, = tracker.step([hit(140)], 1.1, (432, 768))
    assert current.id not in {a.id, b.id}


def test_alert_debounce_clear_cooldown_and_critical_escalation():
    machine = AlertMachine(Thresholds(rise_s=.5, elevated_rise_s=.5, clear_s=1., cooldown_s=5))
    assert machine.step("a", 70, 0) == (Level.NORMAL, False)
    assert machine.step("a", 13, .4) == (Level.NORMAL, False)
    assert machine.step("a", 70, .5) == (Level.NORMAL, False)
    assert machine.step("a", 72, 1) == (Level.WARNING, True)
    assert machine.step("a", 59, 1.2) == (Level.WARNING, False)
    assert machine.step("a", 22, 1.3) == (Level.WARNING, False)
    assert machine.step("a", 21, 2.31) == (Level.NORMAL, False)
    machine.step("a", 68, 2.4)
    assert machine.step("a", 68, 3.1) == (Level.ELEVATED, True)
    machine.step("a", 90, 3.2)
    assert machine.step("a", 90, 3.7) == (Level.CRITICAL, True)
    assert machine.step("b", 0, 3.7) == (Level.NORMAL, False)


def test_threshold_validation():
    with pytest.raises(ValueError, match="increase"):
        Thresholds(elevated=80)
