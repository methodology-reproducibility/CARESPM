"""Atomic per-report checkpoint journal; raw responses remain auditable."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sqlite3

from .common import atomic_json, canonical, digest


CONDITIONS = ("template_numeric", "template_context", "llm_numeric", "llm_context")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS settings
                           (key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS reports
            (job_id TEXT PRIMARY KEY, record_id TEXT NOT NULL, condition TEXT NOT NULL,
             variant TEXT NOT NULL, repetition INTEGER NOT NULL, status TEXT NOT NULL,
             attempts INTEGER NOT NULL DEFAULT 0, started_at TEXT, finished_at TEXT,
             result TEXT, error TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempt_log
            (attempt_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
             started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
             result TEXT, error TEXT)""")
        self.db.commit()

    def close(self):
        self.db.close()

    def bind(self, key, value):
        serialized = canonical(value)
        row = self.db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        if row and row[0] != serialized:
            raise ValueError(f"Checkpoint {key} differs. Use a new output directory; do not mix studies.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO settings VALUES (?,?)", (key, serialized))

    def plan(self, records, variants=("primary",), repetitions=1):
        rows = []
        for record in records:
            for condition in CONDITIONS:
                # Templates are deterministic; do not multiply their observations.
                variants_here = variants if condition.startswith("llm_") else ("primary",)
                reps_here = range(repetitions) if condition.startswith("llm_") else range(1)
                for variant in variants_here:
                    for repetition in reps_here:
                        job = {"record_id": record["record_id"], "condition": condition,
                               "variant": variant, "repetition": repetition}
                        rows.append((digest(job)[:32], *job.values(), "pending"))
        with self.db:
            self.db.executemany("""INSERT OR IGNORE INTO reports
                (job_id,record_id,condition,variant,repetition,status) VALUES (?,?,?,?,?,?)""", rows)
            # A prior process ended before committing a response. Its attempt remains in the log.
            self.db.execute("UPDATE reports SET status='pending' WHERE status='running'")
            self.db.execute("UPDATE attempt_log SET status='interrupted' WHERE status='running'")

    def jobs(self, conditions, retry_failed=False):
        self.db.row_factory = sqlite3.Row
        statuses = ("pending", "failed") if retry_failed else ("pending",)
        query = ("SELECT * FROM reports WHERE status IN (" + ",".join("?" for _ in statuses)
                 + ") AND condition IN (" + ",".join("?" for _ in conditions)
                 + ") ORDER BY record_id,condition,variant,repetition")
        return [dict(r) for r in self.db.execute(query, (*statuses, *conditions)).fetchall()]

    def begin(self, job_id):
        started = now()
        with self.db:
            self.db.execute("UPDATE reports SET status='running',started_at=?,attempts=attempts+1 WHERE job_id=?",
                            (started, job_id))
            cursor = self.db.execute("INSERT INTO attempt_log(job_id,started_at,status) VALUES (?,?,'running')",
                                     (job_id, started))
        return cursor.lastrowid

    def finish(self, job_id, attempt_id, status, result=None, error=None):
        if status not in ("complete", "invalid", "failed"):
            raise ValueError(status)
        packed = canonical(result) if result is not None else None
        finished = now()
        with self.db:
            self.db.execute("UPDATE reports SET status=?,finished_at=?,result=?,error=? WHERE job_id=?",
                            (status, finished, packed, error, job_id))
            self.db.execute("UPDATE attempt_log SET status=?,finished_at=?,result=?,error=? WHERE attempt_id=?",
                            (status, finished, packed, error, attempt_id))

    def results(self):
        self.db.row_factory = sqlite3.Row
        rows = [dict(r) for r in self.db.execute("SELECT * FROM reports ORDER BY record_id,condition,variant,repetition")]
        for row in rows:
            row["result"] = json.loads(row["result"]) if row["result"] else None
        return rows

    def progress(self):
        counts = {k: 0 for k in ("pending", "running", "complete", "invalid", "failed")}
        counts.update(dict(self.db.execute("SELECT status,COUNT(*) FROM reports GROUP BY status")))
        conditions = {}
        for condition, status, count in self.db.execute("SELECT condition,status,COUNT(*) FROM reports GROUP BY condition,status"):
            conditions.setdefault(condition, {})[status] = count
        return {"updated_at_utc": now(), "planned": sum(counts.values()), **counts,
                "by_condition": conditions,
                "finished_without_failures": bool(counts["complete"]) and all(counts[k] == 0 for k in ("pending", "running", "invalid", "failed"))}

    def export_progress(self, directory):
        progress = self.progress()
        atomic_json(Path(directory) / "checkpoint.json", progress)
        return progress


def status_read_only(path):
    path = Path(path).resolve()
    if not path.exists():
        return {"planned": 0, "message": "No reporting run has started."}
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    try:
        counts = dict(db.execute("SELECT status,COUNT(*) FROM reports GROUP BY status"))
        return {"planned": sum(counts.values()), **counts}
    finally:
        db.close()
