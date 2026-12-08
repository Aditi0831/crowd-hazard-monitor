from pathlib import Path

from fastapi.testclient import TestClient

from crowd_hazard.api import create_app
from crowd_hazard.config import load_config


def test_http_routes_and_archive(tmp_path):
    path = Path("configs/default.yaml")
    config = load_config(path)
    config.storage = tmp_path
    app = create_app(path, initial=config, autostart=False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").json()["status"] == "idle"
        assert client.get("/api/config").json()["thresholds"]["warning"] == 65
        assert len(client.get("/api/zones").json()) == 2
        response = client.put("/api/source", json={"mode": "stream", "path": "file:///a.mp4"})
        assert response.status_code == 422
        assert client.put("/api/source", json={"mode": "file", "path": "missing.mp4"}).status_code == 422
        assert client.put("/api/thresholds", headers={"origin": "https://external.example"},
                          json={"warning": 69}).status_code == 403
        app.state.monitor.store.record(dict(id="floor", name="Main floor", level="WARNING",
                                           risk=dict(score=69., category="bottleneck")), b"jpeg", 4.2, "demo")
        event, = client.get("/api/events?level=WARNING&zone=floor").json()
        assert event["source_time"] == 4.2
        assert client.get(event["snapshot"]).content == b"jpeg"
        assert client.get("/api/events?level=CRITICAL").json() == []


def test_public_demo_streams_video_and_disables_changes(tmp_path):
    path = Path("configs/default.yaml")
    config = load_config(path)
    config.storage = tmp_path
    app = create_app(path, initial=config, public_demo=True)
    with TestClient(app) as client:
        assert client.get("/api/config").json()["public_demo"]
        assert client.put("/api/source", json={"mode": "webcam"}).status_code == 403
        with client.websocket_connect("/ws/live") as link:
            status = link.receive_json()
            while status["type"] == "status":
                assert status["status"]["status"] != "error"
                status = link.receive_json()
            assert status["data"]["detector"] == "synthetic markers"
            assert link.receive_bytes()[:2] == b"\xff\xd8"
