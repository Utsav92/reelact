"""Adapter for an external WearAct install (CC BY-NC-ND: non-commercial, not redistributed here)."""
import json
import subprocess
import time

from . import config, runtime, safety, store, video

GARMENTS = {"top": "photo|top", "jacket": "photo|jacket", "dress": "photo|dress", "outfit": "photo|outfit"}
FILES = ["venv/bin/python", "worker.py", "weights/model.safetensors", "weights/Wan2.2_VAE.pth", "weights/prompts.pt"]


def missing():
    return [f for f in FILES if not (config.TRY_ANYTHING / f).exists()]


def status():
    gone = missing()
    return {"available": not gone, "location": str(config.TRY_ANYTHING), "missing": gone,
            "how": None if not gone else "Restore the try-anything project (about 20 GB) or set REELACT_WEARACT_DIR. "
                                         "See docs/MODELS.md."}


def apply(pid, garment_image, category="top", size="fast", progress=lambda f: None):
    if missing():
        raise RuntimeError("WearAct is not installed, so reference-garment try-on is unavailable. " + status()["how"])
    if category not in GARMENTS:
        raise ValueError("Unknown garment category.")
    doc = store.get(pid)
    if not doc.get("consent"):
        raise PermissionError("Try-on needs confirmation that you have the person's consent.")
    root = store.folder(pid)
    raw = root / "versions" / "tryon_raw.mp4"
    job = {"id": store.new_id(), "video": str(store.video_path(doc)), "garment": str(garment_image),
           "output": str(raw), "prompt": GARMENTS[category], "size": size, "seconds": doc["frames"] / doc["fps"]}
    start = time.perf_counter()
    with runtime.lock:
        runtime.release()
        worker = subprocess.Popen([str(config.TRY_ANYTHING / "venv/bin/python"), "worker.py"], cwd=config.TRY_ANYTHING,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            worker.stdin.write(json.dumps(job) + "\n")
            worker.stdin.flush()
            for line in worker.stdout:
                event = json.loads(line)
                if event.get("state") == "failed":
                    raise RuntimeError(event.get("error", "WearAct failed."))
                if event.get("state") == "running":
                    progress(event["done"] / event["total"])
                if event.get("state") == "done":
                    break
            else:
                raise RuntimeError("The WearAct process stopped unexpectedly.")
        finally:
            worker.kill()
    vid = f"v{store.new_id()[:6]}"
    result = root / "versions" / f"{vid}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-vf",
                    f"scale={doc['width']}:{doc['height']},fps={doc['fps']}", "-c:v", "libx264", "-crf", "17",
                    "-pix_fmt", "yuv420p", str(result)], check=True)
    raw.unlink()
    doc = store.get(pid)
    doc["versions"].append({"id": vid, "parent": doc["head"], "file": f"versions/{vid}.mp4", "operation": "try_on",
                            "label": f"WearAct try-on ({category})", "method": "generative",
                            "seconds": round(time.perf_counter() - start, 1), "created": time.time()})
    doc["head"], doc["redo"] = vid, []
    store.log(doc, "Applied virtual try-on", version=vid)
    store.save(doc)
    return vid
