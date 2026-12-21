"""Transactional simulation journal and replace-safe CSV projections."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

from study_core import atomic_json, clean_json


def timestamp():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def output_lock(directory: Path):
    directory.mkdir(parents=True,exist_ok=True)
    handle=(directory/".run.lock").open("a+b")
    handle.seek(0,2)
    if handle.tell()==0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except (OSError,BlockingIOError) as exc:
        handle.close()
        raise RuntimeError("Another process is using this output folder. Use one writer per folder.") from exc
    try:
        yield
    finally:
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


class Store:
    def __init__(self,directory: Path):
        self.directory=directory
        self.path=directory/"checkpoint.sqlite"
        self.db=sqlite3.connect(self.path,timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS units (
          unit_id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', error TEXT);
        CREATE TABLE IF NOT EXISTS cases (
          case_id TEXT PRIMARY KEY, unit_id TEXT NOT NULL, spec TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
          updated TEXT, payload TEXT, error TEXT);
        CREATE INDEX IF NOT EXISTS case_status_index ON cases(status);
        ''')
        self.db.commit()

    def close(self):
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()

    def register(self,signature,units,cases,resume):
        previous=self.db.execute("SELECT value FROM metadata WHERE key='signature'").fetchone()
        if previous:
            if not resume:
                raise RuntimeError("This folder already contains a study. Use --resume or a new output folder.")
            if previous[0]!=signature:
                raise RuntimeError("Configuration, source code, or empirical file content changed. Use a NEW output folder; do not mix studies.")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('signature',?)",(signature,))
            for unit in units:
                self.db.execute("INSERT OR IGNORE INTO units(unit_id) VALUES (?)",(unit["unit_id"],))
            for case in cases:
                self.db.execute("INSERT OR IGNORE INTO cases(case_id,unit_id,spec) VALUES (?,?,?)",
                                (case["case_id"],case["unit_id"],json.dumps(case)))

    def status(self,case_id):
        return self.db.execute("SELECT status,attempts FROM cases WHERE case_id=?",(case_id,)).fetchone()

    def begin(self,case_id):
        with self.db:
            self.db.execute("UPDATE cases SET status='running',attempts=attempts+1,updated=? WHERE case_id=?",(timestamp(),case_id))

    def complete(self,case_id,payload):
        with self.db:
            self.db.execute("UPDATE cases SET status='complete',payload=?,error=NULL,updated=? WHERE case_id=?",
                            (json.dumps(clean_json(payload),allow_nan=False),timestamp(),case_id))

    def fail(self,case_id,error):
        with self.db:
            self.db.execute("UPDATE cases SET status='failed',error=?,updated=? WHERE case_id=?",(error,timestamp(),case_id))

    def unit_status(self,unit_id,status,error=None):
        with self.db:
            self.db.execute("UPDATE units SET status=?,error=? WHERE unit_id=?",(status,error,unit_id))

    def counts(self):
        out={"pending":0,"running":0,"complete":0,"failed":0}
        out.update(dict(self.db.execute("SELECT status,count(*) FROM cases GROUP BY status")))
        out["total"]=sum(out.values())
        return out

    def progress(self,active=None):
        counts=self.counts()
        atomic_json(self.directory/"checkpoint.json",{"updated_utc":timestamp(),"cases":counts,
                    "active":active,"failed_units":[{"unit_id":u,"error":e} for u,e in self.db.execute("SELECT unit_id,error FROM units WHERE status='failed'")],"authoritative_checkpoint":"checkpoint.sqlite",
                    "model_checkpoints":"models/<unit_id>/{preliminary,joint}/",
                    "finished_without_failures":counts["complete"]==counts["total"]})

    def payloads(self):
        for (payload,) in self.db.execute("SELECT payload FROM cases WHERE status='complete' ORDER BY unit_id,case_id"):
            yield json.loads(payload)

    def export(self):
        local_tmp=self.directory/"simulation_results.csv.tmp"
        det_tmp=self.directory/"detection_results.csv.tmp"
        writers=[None,None]
        with local_tmp.open("w",newline="",encoding="utf-8") as lf,det_tmp.open("w",newline="",encoding="utf-8") as df:
            # Explicit schema avoids a null control row defining too few columns.
            base_fields=["case_id","unit_id","family","replicate","unit_seed","anomaly","group_size","layout","strength","case_seed",
                         "p","L","H","duration","train_contamination","EpisodeStart","EpisodeEndExclusive","intended_support",
                         "realized_episode_support","protocol","inference_scope","case_seconds","raw_file"]
            local_fields=base_fields+["scope","decision_rule","method","n_attribution_windows","MeanActiveSupport","ChanceMR",
                                      "MR","AMR","AveragePrecision","AttributionMass","ZeroVector"]
            # Union of metric names found in saved case results handles configurable budgets.
            extra=set()
            for payload in self.payloads():
                for row in payload["localization"]:
                    extra.update(row)
            local_fields+=sorted(extra-set(local_fields))
            det_fields=base_fields+["decision_rule","TP","FP","FN","TN","Precision","Recall","F1","FPR","AUROC","FlagFraction",
                                    "AnyFalseAlert","PreEpisodeAnyAlert","EpisodeDetected","DetectionDelay","FirstDetectedOrigin",
                                    "FirstDetectedDecisionTime","FirstDetectedForecastOnly","first_true_flag_index","RankBudget","n_windows"]
            writers=[csv.DictWriter(lf,fieldnames=local_fields,extrasaction="ignore"),csv.DictWriter(df,fieldnames=det_fields,extrasaction="ignore")]
            for writer in writers:
                writer.writeheader()
            for payload in self.payloads():
                base={**payload["case"],**payload["metadata"]}
                for key in ("intended_support","realized_episode_support"):
                    base[key]=json.dumps(base[key])
                for row in payload["localization"]:
                    writers[0].writerow({**base,**row})
                for row in payload["detection"]:
                    writers[1].writerow({**base,**row})
            for file in (lf,df):
                file.flush();os.fsync(file.fileno())
        os.replace(local_tmp,self.directory/"simulation_results.csv")
        os.replace(det_tmp,self.directory/"detection_results.csv")
        failures=[dict(zip(["case_id","status","attempts","error"],row)) for row in self.db.execute(
            "SELECT case_id,status,attempts,error FROM cases WHERE status IN ('failed','running')")]
        atomic_json(self.directory/"failures.json",failures)
        self.progress()
