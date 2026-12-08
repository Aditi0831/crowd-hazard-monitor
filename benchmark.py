from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from crowd_hazard.capture import read_file
from crowd_hazard.config import SCENARIOS, load_config
from crowd_hazard.pipeline import STAGES, Pipeline
from crowd_hazard.simulator import Simulation, generate_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile decode, inference, analysis, and JPEG encoding")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--video", type=Path)
    parser.add_argument("--demo", choices=SCENARIOS, default="bottleneck")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--synthetic", action="store_true", help="Read a pre-rendered simulator video")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    config = load_config(args.config)
    path = args.video
    if path is None:
        path = config.storage / "benchmarks" / f"{args.demo}.mp4"
        generate_video(path, Simulation(args.demo))
    process = psutil.Process()
    peak = [process.memory_info().rss]
    done = threading.Event()

    def sample_memory() -> None:
        while not done.wait(.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    timing: list[list[float]] = []
    counts: list[int] = []
    try:
        runner = Pipeline(config, synthetic=args.video is None or args.synthetic)
        start = time.perf_counter()
        stream = read_file(path)
        try:
            for frame in stream:
                result = runner.step(frame)
                timing.append([result.payload["latency_ms"][key] for key in STAGES])
                counts.append(len(result.payload["tracks"]))
                if len(timing) >= args.frames:
                    break
        finally:
            stream.close()
        elapsed = time.perf_counter() - start
    finally:
        peak[0] = max(peak[0], process.memory_info().rss)
        done.set()
        sampler.join()
    if not timing:
        raise SystemExit("No video frames could be read")
    numbers = np.asarray(timing)
    output = {
        "detector": runner.detector.name, "frames": len(numbers),
        "throughput_fps": round(len(numbers) / elapsed, 2),
        "peak_rss_mib": round(peak[0] / 2**20, 1),
        "median_visible_tracks": float(np.median(counts)),
        "stages_ms": {key: {"median": round(float(p50), 3), "p95": round(float(p95), 3)}
                      for key, p50, p95 in zip(STAGES, np.median(numbers, axis=0),
                                               np.percentile(numbers, 95, axis=0))}
    }
    if args.json:
        print(json.dumps(output, indent=2))
    else:
        print(f"{output['detector']} | {len(numbers)} frames | {output['throughput_fps']} FPS "
              f"| peak RSS {output['peak_rss_mib']} MiB | median tracks {output['median_visible_tracks']}")
        print(f"{'Stage':<19} {'Median ms':>10} {'P95 ms':>10}")
        for key, row in output["stages_ms"].items():
            print(f"{key:<19} {row['median']:>10.3f} {row['p95']:>10.3f}")


if __name__ == "__main__":
    main()
