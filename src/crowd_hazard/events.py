from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from .alerts import Level

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY, captured_at TEXT NOT NULL, zone_id TEXT NOT NULL,
    zone_name TEXT NOT NULL, level TEXT NOT NULL, category TEXT, score REAL NOT NULL,
    source_time REAL NOT NULL, input_kind TEXT NOT NULL, details TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_date ON events(captured_at DESC);
"""


class EventStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.images = directory / "incidents"
        self.images.mkdir(parents=True, exist_ok=True)
        self.database = directory / "events.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.database, timeout=3)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, zone: dict[str, Any], image: bytes, source_time: float, kind: str) -> None:
        event_id = uuid4().hex
        now = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        snapshot = self.images / f"{event_id}.jpg"
        staging = snapshot.with_suffix(".tmp")
        risk = zone["risk"]
        try:
            staging.write_bytes(image)
            staging.replace(snapshot)
            with self.connection() as db:
                db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                    event_id, now, zone["id"], zone["name"], zone["level"], risk["category"],
                    risk["score"], source_time, kind, json.dumps(zone, allow_nan=False),
                ))
        except (OSError, ValueError, sqlite3.Error):
            staging.unlink(missing_ok=True)
            snapshot.unlink(missing_ok=True)
            raise

    def list(self, limit: int, level: Level | None, zone_id: str | None) -> list[dict]:
        clauses, values = [], []
        if level is not None:
            clauses.append("level = ?")
            values.append(level.name)
        if zone_id is not None:
            clauses.append("zone_id = ?")
            values.append(zone_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connection() as db:
            rows = db.execute("SELECT * FROM events" + where + " ORDER BY captured_at DESC, id DESC LIMIT ?",
                              (*values, limit)).fetchall()
        return [{**dict(row), "details": json.loads(row["details"]),
                 "snapshot": f"/api/events/{row['id']}/snapshot"} for row in rows]

    def prune_demo(self, keep: int = 220) -> None:
        with self.connection() as db:
            rows = db.execute("SELECT id FROM events WHERE input_kind='demo' "
                              "ORDER BY captured_at DESC, id DESC LIMIT -1 OFFSET ?", (keep,)).fetchall()
            db.executemany("DELETE FROM events WHERE id = ?", [(row["id"],) for row in rows])
        for row in rows:
            (self.images / f"{row['id']}.jpg").unlink(missing_ok=True)

    def snapshot(self, id_: str) -> Path | None:
        with self.connection() as db:
            exists = db.execute("SELECT 1 FROM events WHERE id = ?", (id_,)).fetchone()
        path = self.images / f"{id_}.jpg"
        return path if exists and path.is_file() else None
