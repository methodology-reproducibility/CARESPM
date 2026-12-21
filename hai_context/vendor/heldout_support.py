"""Small, CPU-only helpers for auditable matched-score threshold comparisons."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

RULES = {
    "rank": "CARESPM (rank)",
    "adaptive_quantile_threshold": "CARESPM (threshold)",
    "adaptive_threshold": "CARESPM (adaptive threshold)",
    "fixed_threshold": "CARESPM (fixed threshold)",
    "heldout_fixed_threshold": "CARESPM (held-out fixed threshold)",
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [json_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    if isinstance(x, np.generic):
        return json_safe(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


def json_text(x):
    return json.dumps(json_safe(x), sort_keys=True, separators=(',', ':'), allow_nan=False)


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(json.dumps(json_safe(data), indent=2, sort_keys=True, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def atomic_csv(path, frame):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
            frame.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@contextlib.contextmanager
def single_writer(out):
    """OS lock; process termination releases it. Never deletes another run's lock."""
    path = Path(out) / '.writer.lock'
    stream = open(path, 'a+b')
    locked = False
    try:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError as exc:
                raise RuntimeError(f'Another process holds the writer lock: {out}') from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                raise RuntimeError(f'Another process holds the writer lock: {out}') from exc
        yield
    finally:
        if locked:
            if os.name == 'nt':
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def confirm_manifest(out, signature):
    """Strict: no replacing saved hashes with current hashes before comparison."""
    out = Path(out)
    p = out / 'run_manifest.json'
    if p.exists():
        old = json.loads(p.read_text(encoding='utf-8'))
        if old.get('signature') != json_safe(signature):
            raise RuntimeError('Source/configuration/data signature changed. Use a NEW --out-dir.')
    else:
        reserved = ['checkpoint.sqlite', 'hai_all_replicates_checkpoint.csv', 'hai_summary.csv']
        if any((out / name).exists() for name in reserved) or (out / '_score_cache').exists():
            raise RuntimeError('Existing output has no compatible held-out manifest. Use a NEW --out-dir.')
        atomic_json(p, {'schema': 'heldout_limit_comparison_v1', 'signature': signature,
                        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    return hashlib.sha256(json_text(signature).encode()).hexdigest()


class Journal:
    """All decision rules for one fit/sequence are committed together."""
    def __init__(self, path):
        self.con = sqlite3.connect(path, timeout=30)
        self.con.execute('PRAGMA journal_mode=DELETE')
        self.con.execute('PRAGMA synchronous=FULL')
        self.con.execute('CREATE TABLE IF NOT EXISTS units '
                         '(unit_key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        self.con.execute('CREATE TABLE IF NOT EXISTS failures '
                         '(unit_key TEXT PRIMARY KEY, message TEXT NOT NULL)')
        self.con.commit()

    def completed(self):
        return {r[0] for r in self.con.execute('SELECT unit_key FROM units')}

    def store(self, key, rows, diagnostic):
        if len({r['Model'] for r in rows}) != len(RULES):
            raise ValueError('A complete, unique set of rule rows is required per unit.')
        if len({r['ScoresSHA256'] for r in rows}) != 1:
            raise ValueError('All rule rows must share scores.')
        if len({r['LabelsSHA256'] for r in rows}) != 1:
            raise ValueError('All rule rows must share labels.')
        # Comparing raw scores on identical labels must give exactly equal AUROC.
        auc = [r['AUROC'] for r in rows]
        if not (all(pd.isna(a) for a in auc) or all(a == auc[0] for a in auc)):
            raise ValueError('Rule-level AUROCs differ despite claimed identical scores.')
        payload = json_text({'rows': rows, 'diagnostic': diagnostic})
        with self.con:
            self.con.execute('INSERT INTO units VALUES (?,?)', (key, payload))
            self.con.execute('DELETE FROM failures WHERE unit_key=?', (key,))

    def fail(self, key, message):
        with self.con:
            self.con.execute('INSERT OR REPLACE INTO failures VALUES (?,?)', (key, str(message)))

    def export(self, out, planned):
        out = Path(out)
        payloads = [json.loads(r[0]) for r in self.con.execute('SELECT payload FROM units ORDER BY unit_key')]
        rows = [r for p in payloads for r in p['rows']]
        diagnostics = [p['diagnostic'] for p in payloads]
        frame = pd.DataFrame(rows)
        atomic_csv(out / 'hai_all_replicates_checkpoint.csv', frame)
        if not frame.empty:
            metrics = ['F1', 'Precision', 'Recall', 'FPR', 'AUROC', 'EventRecall',
                       'MeanDetectionDelay', 'Runtime']
            agg = frame.groupby(['Protocol', 'Model', 'ModelFamily'], dropna=False)[metrics].agg(['mean','std','count']).reset_index()
            agg.columns = ['_'.join(str(x) for x in c if str(x)).rstrip('_')
                           if isinstance(c, tuple) else str(c) for c in agg.columns]
            atomic_csv(out / 'hai_summary.csv', agg)
        flat = []
        for d in diagnostics:
            for r in d['rules']:
                flat.append({**{k: v for k, v in d.items() if k != 'rules'}, **r})
        atomic_csv(out / 'calibration_diagnostics.csv', pd.DataFrame(flat))
        failures = dict(self.con.execute('SELECT unit_key,message FROM failures'))
        state = {'planned_fits': int(planned), 'completed_fits': len(payloads),
                 'completed_method_rows': len(rows), 'failed_fits': len(failures),
                 'remaining_fits': max(0, int(planned)-len(payloads)),
                 'finished_without_failures': len(payloads)==planned and not failures,
                 'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        atomic_json(out / 'checkpoint.json', state)
        atomic_json(out / 'failures.json', failures)
        return state

    def close(self):
        self.con.close()


def split_limit_validation(segments, limit_fraction, past_len, horizon, warmup):
    """Split RAW observations before forming windows, hence no boundary overlap."""
    if not 0 < float(limit_fraction) < 1:
        raise ValueError('limit_fraction must be in (0,1).')
    minimum = int(past_len + horizon - 1 + warmup + 2)
    left, right, cuts = [], [], []
    for a in segments:
        cut = int(np.floor(len(a) * limit_fraction))
        if cut < minimum or len(a)-cut < minimum:
            raise ValueError('Historical calibration block too short for disjoint limit/validation '
                             f'windows: {len(a)} rows, need at least {minimum} on each side.')
        left.append(a[:cut])
        right.append(a[cut:])
        cuts.append(cut)
    if not left:
        raise ValueError('No calibration segments.')
    return left, right, cuts


def safe_window_store_class(legacy):
    class SafeWindowStore(legacy.WindowStore):
        """Use original allocation/release code, never delete other runs' files."""
        def __enter__(self):
            self._previous = legacy._WINDOW_STORE
            if self.mode == 'memmap':
                if self.scratch_dir:
                    Path(self.scratch_dir).mkdir(parents=True, exist_ok=True)
                self._tmp = tempfile.TemporaryDirectory(prefix='hai_heldout_windows_', dir=self.scratch_dir)
            legacy._WINDOW_STORE = self
            return self
    return SafeWindowStore


def score_description(scores):
    a = np.asarray(scores, dtype=float)
    if a.ndim != 1 or len(a) < 1 or not np.isfinite(a).all():
        raise ValueError('Invalid score vector for diagnostics.')
    values = np.quantile(a, [0, .5, .9, .95, .99, .999, 1])
    return {'n': len(a), 'mean': float(a.mean()), 'std': float(a.std()),
            **{k: float(v) for k, v in zip(['min','median','p90','p95','p99','p999','max'], values)}}


def save_score_cache(path, data, info):
    """Cache scores AND both calibration references, not an unfitted model."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(np.asarray(v).dtype.hasobject for v in data.values()):
        raise TypeError('Object arrays are not permitted in the score cache.')
    packed = dict(info)
    packed['array_sha256'] = {k: array_sha256(v) for k,v in data.items()}
    fd, tmp = tempfile.mkstemp(prefix=path.stem+'.', suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            np.savez_compressed(f, **data, info_json=np.asarray(json_text(packed)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load_score_cache(path, signature, unit_key):
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z['info_json'].item()))
        if info.get('signature') != signature or info.get('unit_key') != unit_key:
            raise ValueError('Score cache does not match this exact run and unit.')
        data = {k: z[k].copy() for k in z.files if k != 'info_json'}
    if set(info.get('array_sha256', {})) != set(data):
        raise ValueError('Cache array inventory mismatch.')
    for k,a in data.items():
        if array_sha256(a) != info['array_sha256'][k]:
            raise ValueError(f'Cache integrity check failed: {k}')
    needed = {'test_scores','test_y','test_end_idx','internal_reference','limit_scores','validation_scores'}
    if not needed.issubset(data):
        raise ValueError('Score cache lacks calibration data; it cannot support this comparison.')
    return data, info


def select_predictions(model, scores, alpha, min_duration=None):
    """One fixed score vector for all rules; no network calls, no silent fallbacks."""
    result = {}
    p = model._rank_predict(scores)
    _, rank_meta = model._predict_rank_from_scores(scores)
    rank_meta.update({'alpha_used': float(alpha), 'decision_rule':'rank'})
    result['rank'] = (p, rank_meta)
    result['adaptive_quantile_threshold'] = model._predict_adaptive_quantile_threshold_from_scores(
        scores, alpha=alpha, min_duration=min_duration, min_history=25, quantile_buffer=.015)
    result['adaptive_threshold'] = model._predict_adaptive_threshold_from_scores(
        scores, alpha=alpha, min_duration=min_duration, min_history=5)
    result['fixed_threshold'] = model._predict_fixed_threshold_from_scores(
        scores, alpha=alpha, min_duration=min_duration, dilate=0)
    result['heldout_fixed_threshold'] = model._predict_heldout_fixed_threshold_from_scores(
        scores, alpha=alpha, min_duration=min_duration, dilate=0)
    return result
