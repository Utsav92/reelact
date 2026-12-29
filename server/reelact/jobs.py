"""Single-worker job queue: heavy models never run concurrently."""
import queue
import threading
import time
import traceback
import uuid

_queue = queue.Queue()
JOBS = {}


class Cancelled(Exception):
    pass


def submit(kind, fn, project=None):
    """fn(progress) -> JSON-serialisable result."""
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "project": project, "state": "queued", "progress": 0.0,
           "created": time.time(), "cancel": False}
    JOBS[job["id"]] = job
    _queue.put((job, fn))
    return job


def _worker():
    while True:
        job, fn = _queue.get()
        if job["cancel"]:
            job["state"] = "cancelled"
            continue

        def progress(value, job=job):
            if job["cancel"]:
                raise Cancelled()
            job["progress"] = max(job["progress"], round(min(float(value), 1.0), 3))

        job["state"], job["started"] = "running", time.time()
        try:
            job["result"] = fn(progress)
            job["state"], job["progress"] = "done", 1.0
        except Cancelled:
            job["state"] = "cancelled"
        except Exception as error:
            traceback.print_exc()
            job["state"], job["error"] = "failed", str(error)[:400]
        job["seconds"] = round(time.time() - job["started"], 2)


threading.Thread(target=_worker, daemon=True).start()
