from pathlib import Path

import pytest

from crowd_hazard.capture import read_file
from crowd_hazard.config import load_config
from crowd_hazard.pipeline import Pipeline, annotate, encode
from crowd_hazard.simulator import Simulation, generate_video


@pytest.mark.parametrize("scenario,seed", [("normal", 62000), ("normal", 62006), ("normal", 62012),
                                           ("bottleneck", 2026),
                                           ("counterflow", 62002), ("scatter", 62003),
                                           ("turbulence", 62004), ("fall", 62005)])
def test_encoded_video_warning_lead(tmp_path, scenario, seed):
    cfg = load_config(Path("configs/default.yaml"))
    video = generate_video(tmp_path / f"{scenario}.mp4", Simulation(scenario, seed, 16, 15, 10))
    pipe = Pipeline(cfg)
    alerts = []
    for frame in read_file(video):
        result = pipe.step(frame)
        alerts.extend((frame.time_s, zone) for zone in result.new_alerts)
        assert result.jpeg[:2] == b"\xff\xd8"
    warnings = [(t, z) for t, z in alerts if z["level"] in {"WARNING", "CRITICAL"}]
    if scenario == "normal":
        assert alerts == []
    else:
        assert warnings
        assert warnings[0][0] < 10, warnings[0]
        assert warnings[0][1]["risk"]["explanation"]
        assert set(warnings[0][1]["risk"]["horizons"]) == {"2s", "5s"}
        assert encode(annotate(result.frame, result.payload))[:2] == b"\xff\xd8"
