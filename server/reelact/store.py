"""SQLite-backed project documents plus per-project files."""
import json
import shutil
import sqlite3
import threading
import time
import uuid

import numpy as np

from . import config

_lock = threading.RLock()
PALETTE = ["#ff5d73", "#43d9ad", "#5b9dff", "#ffc857", "#c77dff", "#4cc9f0", "#f77f00", "#90be6d"]


def _db():
    config.DATA.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.DATA / "reelact.db")
    db.execute("create table if not exists projects(id text primary key, doc text)")
    return db


def new_id():
    return uuid.uuid4().hex[:12]


def folder(pid):
    if not pid.isalnum():
        raise KeyError("Bad project id")
    return config.DATA / "projects" / pid


def save(doc):
    with _lock:
        db = _db()
        with db:
            db.execute("insert or replace into projects values(?,?)", (doc["id"], json.dumps(doc)))
        db.close()
    return doc


def get(pid):
    with _lock:
        db = _db()
        row = db.execute("select doc from projects where id=?", (pid,)).fetchone()
        db.close()
    if not row:
        raise KeyError("No such project")
    return json.loads(row[0])


def all_projects():
    with _lock:
        db = _db()
        rows = db.execute("select doc from projects").fetchall()
        db.close()
    docs = [json.loads(r[0]) for r in rows]
    return sorted(docs, key=lambda d: -d["created"])


def delete(pid):
    with _lock:
        shutil.rmtree(folder(pid), ignore_errors=True)
        db = _db()
        with db:
            db.execute("delete from projects where id=?", (pid,))
        db.close()


def log(doc, text, **extra):
    doc.setdefault("history", []).append({"time": time.time(), "event": text, **extra})


def version(doc, vid=None):
    found = next((v for v in doc["versions"] if v["id"] == (vid or doc["head"])), None)
    if found is None:
        raise KeyError("No such version")
    return found


def video_path(doc, vid=None):
    return folder(doc["id"]) / version(doc, vid)["file"]


def save_masks(pid, oid, masks, confidence):
    path = folder(pid) / "objects"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path / f"{oid}.npz", bits=np.packbits(masks), shape=masks.shape, confidence=confidence)


def load_masks(pid, oid):
    data = np.load(folder(pid) / "objects" / f"{oid}.npz")
    shape = tuple(data["shape"])
    return np.unpackbits(data["bits"], count=int(np.prod(shape))).reshape(shape).astype(bool), data["confidence"]


def union_masks(doc, ids):
    masks = None
    for oid in ids:
        m, _ = load_masks(doc["id"], oid)
        masks = m if masks is None else masks | m
    return masks
