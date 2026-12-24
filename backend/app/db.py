"""SQLite persistence. Only transitions and summaries are written, never per-frame rows."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()
# Columns added after the first release: (table, column, type). Added to older databases on open.
ADDED_COLUMNS = [("events", "t_incident", "REAL"), ("events", "clip_moment_s", "REAL"),
                 ("sessions", "zoom_json", "TEXT"), ("products", "labels_json", "TEXT")]
JSON_FIELDS = {"box_json", "polygon_json", "zoom_json", "labels_json", "thresholds_json", "health_json", "tracker_history_json",
               "reasons_json", "timeline_json"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        for table, column, kind in ADDED_COLUMNS:
            if column not in {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        self.lock = threading.Lock()

    def _row(self, r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        for k in list(d):
            if k in JSON_FIELDS:
                d[k.removesuffix("_json")] = json.loads(d.pop(k)) if d[k] else None
        return d

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            return [self._row(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict | None:
        with self.lock:
            return self._row(self.conn.execute(sql, args).fetchone())

    def execute(self, sql: str, args: tuple = ()) -> None:
        with self.lock, self.conn:
            self.conn.execute(sql, args)

    # ---- products ----------------------------------------------------------------
    def insert_product(self, pid: str, name: str, category: str) -> None:
        self.execute("INSERT INTO products(id, name, category, created_at) VALUES (?,?,?,?)",
                     (pid, name, category, now_iso()))

    def products(self) -> list[dict]:
        prods = self.query("SELECT * FROM products ORDER BY created_at")
        imgs = self.query("SELECT * FROM product_images ORDER BY created_at")
        for p in prods:
            p["images"] = [i for i in imgs if i["product_id"] == p["id"]]
        return prods

    def product(self, pid: str) -> dict | None:
        p = self.one("SELECT * FROM products WHERE id=?", (pid,))
        if p:
            p["images"] = self.query("SELECT * FROM product_images WHERE product_id=? ORDER BY created_at", (pid,))
        return p

    def upsert_image(self, img_id: str, product_id: str, original: str, crop: str | None, box: list | None,
                     status: str, reason: str = "") -> None:
        self.execute(
            "INSERT INTO product_images(id, product_id, original_path, crop_path, box_json, status, status_reason,"
            " created_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET crop_path=excluded.crop_path,"
            " box_json=excluded.box_json, status=excluded.status, status_reason=excluded.status_reason",
            (img_id, product_id, original, crop, json.dumps(box) if box else None, status, reason, now_iso()))

    # ---- sessions ----------------------------------------------------------------
    def insert_session(self, sid: str, source: str, polygon: list | None, thresholds: dict,
                       embedding_version: str, zoom: dict | None = None) -> None:
        self.execute("INSERT INTO sessions(id, source, polygon_json, zoom_json, status, created_at, thresholds_json,"
                     " embedding_version) VALUES (?,?,?,?,?,?,?,?)",
                     (sid, source, json.dumps(polygon) if polygon else None, json.dumps(zoom) if zoom else None,
                      "starting", now_iso(), json.dumps(thresholds), embedding_version))

    def set_session_status(self, sid: str, status: str, health: dict | None = None) -> None:
        extra = ""
        if status == "armed":
            extra = ", armed_at=COALESCE(armed_at, ?)"
        elif status in ("stopped", "ended", "failed", "interrupted"):
            extra = ", ended_at=?"
        args = (status,) + ((now_iso(),) if extra else ()) + (json.dumps(health) if health else None, sid)
        self.execute(f"UPDATE sessions SET status=?{extra}, health_json=COALESCE(?, health_json) WHERE id=?", args)

    def mark_interrupted(self) -> int:
        live = self.query("SELECT id FROM sessions WHERE status IN "
                          "('starting','warming_up','ready','armed','needs_rebaseline')")
        for s in live:
            self.set_session_status(s["id"], "interrupted")
        return len(live)

    # ---- instances / events ------------------------------------------------------
    def upsert_instance(self, sid: str, iid: str, pid: str, lifecycle: str, visibility: str, t: float) -> None:
        self.execute("INSERT INTO instances(session_id, id, product_id, lifecycle, visibility, updated_t)"
                     " VALUES (?,?,?,?,?,?) ON CONFLICT(session_id, id) DO UPDATE SET lifecycle=excluded.lifecycle,"
                     " visibility=excluded.visibility, updated_t=excluded.updated_t",
                     (sid, iid, pid, lifecycle, visibility, t))

    def set_tracker_history(self, sid: str, iid: str, history: list[int]) -> None:
        self.execute("UPDATE instances SET tracker_history_json=? WHERE session_id=? AND id=?",
                     (json.dumps(history), sid, iid))

    def insert_event(self, e: dict) -> bool:
        """Returns False if this incident already has an event (dedup)."""
        with self.lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO events(id, session_id, instance_id, product_id, type, status, created_at,"
                " t_stream, t_incident, reasons_json, timeline_json, nearby_person, clip_status)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (e["id"], e["session_id"], e["instance_id"], e["product_id"], e["type"], e["status"], now_iso(),
                 e["t_stream"], e.get("incident_opened_at"), json.dumps(e["reasons"]), json.dumps(e["timeline"]),
                 e.get("nearby_person"), "processing"))
            return cur.rowcount == 1

    def update_event(self, eid: str, entry: dict | None = None, **fields) -> dict | None:
        with self.lock, self.conn:
            row = self.conn.execute("SELECT timeline_json FROM events WHERE id=?", (eid,)).fetchone()
            if row is None:
                return None
            if entry:
                fields["timeline_json"] = json.dumps(json.loads(row["timeline_json"]) + [entry])
            if "reasons" in fields:
                fields["reasons_json"] = json.dumps(fields.pop("reasons"))
            if fields:
                cols = ", ".join(f"{k}=?" for k in fields)
                self.conn.execute(f"UPDATE events SET {cols} WHERE id=?", (*fields.values(), eid))
        return self.one("SELECT * FROM events WHERE id=?", (eid,))

    def event(self, eid: str) -> dict | None:
        return self.one("SELECT * FROM events WHERE id=?", (eid,))

    def events(self, sid: str | None = None) -> list[dict]:
        if sid:
            return self.query("SELECT * FROM events WHERE session_id=? ORDER BY t_stream DESC", (sid,))
        return self.query("SELECT * FROM events ORDER BY created_at DESC LIMIT 200")
