"""End-to-end demonstration against a running server: upload, select, edit, evaluate, export.

  python scripts/demo.py path/to/clip.mp4 --object "shirt" --instruction "change the shirt to a red leather jacket"
"""
import argparse
import json
import time
from pathlib import Path

import httpx

parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("--object", default="person")
parser.add_argument("--instruction", default="replace the background with a sunny beach")
parser.add_argument("--seconds", type=float, default=2)
parser.add_argument("--consent", action="store_true", help="you have consent to edit the people shown")
parser.add_argument("--url", default="http://127.0.0.1:8300")
args = parser.parse_args()
api = httpx.Client(base_url=args.url, timeout=600)


def ok(response):
    if response.status_code >= 400:
        raise SystemExit(response.json()["detail"])
    return response.json()


def wait(job):
    while job["state"] in ("queued", "running"):
        time.sleep(1)
        job = ok(api.get(f"/api/jobs/{job['id']}"))
        print(f"\r  {job['kind']} {job['progress']:.0%}   ", end="", flush=True)
    print()
    if job["state"] != "done":
        raise SystemExit(job.get("error", job["state"]))
    return job["result"]


with open(args.video, "rb") as handle:
    doc = ok(api.post("/api/projects", files={"file": (Path(args.video).name, handle)}, data={"seconds": args.seconds}))
pid = doc["id"]
print("1. uploaded", pid, f"{doc['width']}x{doc['height']} {doc['frames']} frames")
ok(api.post(f"/api/projects/{pid}/consent", json={"consent": args.consent}))
obj = wait(ok(api.post(f"/api/projects/{pid}/objects", json={"frame": 0, "text": args.object})))
print("2. selected", obj["label"], "tracking confidence", obj["confidence"])
plan = wait(ok(api.post(f"/api/projects/{pid}/plan", json={"instruction": args.instruction})))
print("3. plan by", plan["planner"], json.dumps([(s["operation"], s["params"]) for s in plan["steps"]]))
wait(ok(api.post(f"/api/projects/{pid}/edits", json={"steps": plan["steps"]})))
doc = ok(api.get(f"/api/projects/{pid}"))
metrics = doc["versions"][-1]["metrics"]
metrics.pop("per_frame_warping_error", None)
print("4. temporal and quality metrics", json.dumps(metrics, indent=2))
out = wait(ok(api.post(f"/api/projects/{pid}/export", json={"kind": "video", "aspect": "9:16", "resolution": 480})))
print("5. exported", Path(__file__).resolve().parents[1] / "data/projects" / pid / out["file"])
