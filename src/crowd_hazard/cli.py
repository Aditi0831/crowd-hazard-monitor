from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .config import SCENARIOS, Source, load_config

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"


def download_model(path: Path) -> None:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
        print(f"Verified {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with urlopen(MODEL_URL, timeout=25) as response, NamedTemporaryFile(
            dir=path.parent, suffix=".download", delete=False
        ) as target:
            temporary = Path(target.name)
            model = response.read(10 * 1024 * 1024)
            if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
                raise ValueError("The YOLOX model hash did not match the expected release")
            target.write(model)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved verified weights to {path}")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Real-time crowd monitoring and hazard forecasting")
    cli.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    commands = cli.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Run the API and browser dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    source = serve.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path)
    source.add_argument("--webcam", type=int)
    source.add_argument("--stream")
    source.add_argument("--demo", choices=SCENARIOS)
    serve.add_argument("--loop", action="store_true")
    demo = commands.add_parser("simulate", help="Render a labeled synthetic video")
    demo.add_argument("scenario", choices=SCENARIOS)
    demo.add_argument("output", type=Path)
    demo.add_argument("--seed", type=int, default=2026)
    demo.add_argument("--seconds", type=float, default=18)
    demo.add_argument("--onset", type=float, default=10)
    demo.add_argument("--fps", type=int, default=20)
    demo.add_argument("--people", type=int)
    training = commands.add_parser("train", help="Fit and evaluate a new synthetic forecast model")
    training.add_argument("--output", type=Path, default=Path("runtime/forecast.json"))
    training.add_argument("--runs", type=int, default=36)
    training.add_argument("--manifest", type=Path, help="YAML manifest of additional annotated training clips")
    commands.add_parser("weights", help="Download and verify optional YOLOX-Nano weights")
    return cli


def main() -> None:
    options = parser().parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        config = load_config(options.config)
        if options.command == "serve":
            import uvicorn

            from .api import create_app

            if options.file is not None:
                config.source = Source(mode="file", path=str(options.file.resolve()), loop=options.loop)
            elif options.webcam is not None:
                config.source = Source(mode="webcam", device=options.webcam)
            elif options.stream is not None:
                config.source = Source(mode="stream", path=options.stream)
            elif options.demo is not None:
                config.source = Source(mode="demo", scenario=options.demo, loop=True)
            public = bool(os.getenv("RENDER") or os.getenv("CROWD_PUBLIC_DEMO") == "1")
            if options.host not in {"127.0.0.1", "localhost", "::1"} and not public:
                raise ValueError("Network binding requires read-only demo mode")
            uvicorn.run(create_app(options.config, initial=config), host=options.host, port=options.port)
        elif options.command == "simulate":
            from .simulator import Simulation, generate_video

            settings = Simulation(options.scenario, options.seed, options.seconds, options.fps,
                                  options.onset, options.people)
            print(generate_video(options.output, settings))
        elif options.command == "train":
            from .training import train

            print(json.dumps(train(config, options.output, options.runs, options.manifest), indent=2))
        elif options.command == "weights":
            download_model(config.perception.weights)
    except (OSError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
