"""Server-wide event table (SPEC §6): every detection, measurement, classification and decode.

Signals found by scans are events of kind 'signal' and are addressed as `sig-<id>`;
everything else is `ev-<id>`. Both resolve to the same table.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from listening_post.errors import BadParam, NotFound

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    station TEXT,
    task TEXT,
    t_start REAL NOT NULL,
    t_end REAL,
    f_center REAL,
    bandwidth REAL,
    confirmed INTEGER NOT NULL DEFAULT 0,
    summary TEXT,
    payload TEXT NOT NULL DEFAULT '{}',
    parent INTEGER REFERENCES events(id)
);
CREATE INDEX IF NOT EXISTS ev_freq ON events(f_center);
CREATE INDEX IF NOT EXISTS ev_time ON events(t_start);
CREATE INDEX IF NOT EXISTS ev_kind ON events(kind);
"""


def event_handle(kind: str, rowid: int) -> str:
    return f"sig-{rowid}" if kind == "signal" else f"ev-{rowid}"


def parse_handle(handle: str) -> int:
    try:
        prefix, num = str(handle).split("-", 1)
        if prefix not in ("sig", "ev"):
            raise ValueError
        return int(num)
    except ValueError:
        raise BadParam(f"not an event/signal handle: {handle!r}", hint="handles look like 'sig-12' or 'ev-40'") from None


class EventStore:
    def __init__(self, path: Path | str = ":memory:"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)

    def add(self, kind: str, *, station: str | None = None, task: str | None = None, t_start: float | None = None,
            t_end: float | None = None, f_center: float | None = None, bandwidth: float | None = None,
            confirmed: bool = False, summary: str | None = None, payload: dict[str, Any] | None = None,
            parent: int | None = None) -> str:
        t_start = time.time() if t_start is None else t_start
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events (kind, station, task, t_start, t_end, f_center, bandwidth, confirmed, summary, payload, parent)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (kind, station, task, t_start, t_end, f_center, bandwidth, int(confirmed), summary,
                 json.dumps(payload or {}, default=_json_default), parent),
            )
            self._db.commit()
            return event_handle(kind, cur.lastrowid)

    def get(self, handle: str) -> dict:
        rowid = parse_handle(handle)
        with self._lock:
            row = self._db.execute("SELECT * FROM events WHERE id=?", (rowid,)).fetchone()
        if row is None:
            raise NotFound(f"no such event {handle}")
        return self._row(row)

    def update(self, handle: str, *, confirmed: bool | None = None, summary: str | None = None,
               payload_merge: dict | None = None) -> None:
        cur = self.get(handle)
        payload = cur["payload"]
        if payload_merge:
            payload.update(payload_merge)
        with self._lock:
            self._db.execute(
                "UPDATE events SET confirmed=?, summary=?, payload=? WHERE id=?",
                (int(cur["confirmed"] if confirmed is None else confirmed), summary if summary is not None else cur["summary"],
                 json.dumps(payload, default=_json_default), parse_handle(handle)),
            )
            self._db.commit()

    def query(self, *, kind: str | None = None, station: str | None = None, f_min: float | None = None,
              f_max: float | None = None, t_min: float | None = None, t_max: float | None = None,
              text: str | None = None, confirmed: bool | None = None, limit: int = 50) -> list[dict]:
        sql, args = ["SELECT * FROM events WHERE 1=1"], []
        for col, op, val in (("kind", "=", kind), ("station", "=", station), ("f_center", ">=", f_min),
                             ("f_center", "<=", f_max), ("t_start", ">=", t_min), ("t_start", "<=", t_max)):
            if val is not None:
                sql.append(f"AND {col} {op} ?")
                args.append(val)
        if confirmed is not None:
            sql.append("AND confirmed = ?")
            args.append(int(confirmed))
        if text:
            sql.append("AND (summary LIKE ? OR payload LIKE ?)")
            args += [f"%{text}%", f"%{text}%"]
        sql.append("ORDER BY t_start DESC, id DESC LIMIT ?")
        args.append(max(1, min(int(limit), 500)))
        with self._lock:
            rows = self._db.execute(" ".join(sql), args).fetchall()
        return [self._row(r) for r in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["handle"] = event_handle(d["kind"], d.pop("id"))
        d["payload"] = json.loads(d["payload"] or "{}")
        d["confirmed"] = bool(d["confirmed"])
        if d.get("parent") is not None:
            d["parent"] = f"ev-{d['parent']}"
        return d


def _json_default(o):
    import numpy as np

    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")
