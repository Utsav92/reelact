"""Local inference service (binds to localhost only)."""
import asyncio
import json
import platform
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from . import analysis, config, export, jobs, live, ops, pipeline, planner, registry, runtime, safety, store, tryon, video

ORIGINS = ["http://localhost:3300", "http://127.0.0.1:3300"]
MAX_UPLOAD = 400 * 1024 * 1024
app = FastAPI(title="ReelAct inference service")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def same_origin_writes(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin and origin not in ORIGINS:
        return JSONResponse({"detail": "Cross-origin request refused."}, 403)
    return await call_next(request)


@app.exception_handler(Exception)
async def errors(request, exc):
    codes = {KeyError: 404, ValueError: 400, PermissionError: 403, safety.Refused: 422}
    code = codes.get(type(exc), 500)
    return JSONResponse({"detail": str(exc).strip("'\"")[:400]}, code)

for _type in (KeyError, ValueError, PermissionError, safety.Refused, RuntimeError):
    app.add_exception_handler(_type, errors)


def save_upload(upload, suffix):
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    size = 0
    while chunk := upload.file.read(1 << 20):
        size += len(chunk)
        if size > MAX_UPLOAD:
            handle.close()
            Path(handle.name).unlink()
            raise ValueError("File is larger than 400 MB.")
        handle.write(chunk)
    handle.close()
    return Path(handle.name)


@app.get("/api/status")
def status():
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    return {**runtime.stats(), "chip": chip or platform.machine(), "memory_gb": round(int(mem or 0) / 2 ** 30),
            "disk_free_gb": round(shutil.disk_usage(config.ROOT).free / 1e9, 1), "cloud_processing": False,
            "limits": {"max_side": config.MAX_SIDE, "max_seconds": config.MAX_SECONDS},
            "jobs": sorted(jobs.JOBS.values(), key=lambda j: -j["created"])[:8]}


@app.get("/api/models")
def models():
    return {**registry.matrix(), "tryon": tryon.status()}


@app.get("/api/benchmark")
def benchmark():
    path = config.DATA / "benchmark.json"
    return json.loads(path.read_text()) if path.exists() else {}


@app.get("/api/operations")
def operations():
    return {k: {x: v[x] for x in ("label", "method", "needs_mask", "params")} for k, v in ops.REGISTRY.items()}


@app.get("/api/projects")
def projects():
    return [{k: p[k] for k in ("id", "name", "frames", "fps", "width", "height", "created")} for p in store.all_projects()]


@app.post("/api/projects")
def create(file: UploadFile = File(...), start: float = Form(0), seconds: float | None = Form(None)):
    path = save_upload(file, Path(file.filename or "clip.mp4").suffix[:8])
    try:
        return pipeline.create_project(path, Path(file.filename or "clip").stem[:60], max(start, 0), seconds)
    finally:
        path.unlink(missing_ok=True)


@app.get("/api/projects/{pid}")
def project(pid: str):
    return store.get(pid)


@app.delete("/api/projects/{pid}")
def remove(pid: str):
    store.get(pid)
    store.delete(pid)
    return {"deleted": pid}


@app.post("/api/projects/{pid}/consent")
def consent(pid: str, body: dict):
    doc = store.get(pid)
    doc["consent"] = bool(body.get("consent"))
    store.log(doc, f"Consent {'confirmed' if doc['consent'] else 'withdrawn'}")
    return store.save(doc)


@app.get("/api/projects/{pid}/files/{path:path}")
def files(pid: str, path: str):
    root = store.folder(pid).resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise KeyError("No such file")
    return FileResponse(target)


@app.post("/api/projects/{pid}/objects")
def segment(pid: str, body: dict):
    store.get(pid)
    frame = int(body.get("frame", 0))
    if body.get("auto"):
        return jobs.submit("auto-segment", lambda p: pipeline.auto_segment(pid, frame, progress=p), pid)
    return jobs.submit("segment", lambda p: pipeline.add_object(
        pid, frame, body.get("points"), body.get("labels"), body.get("box"), body.get("text"),
        body.get("object_id"), p, body.get("brush")), pid)


@lru_cache(maxsize=4)
def _masks(pid, oid, revision):
    return store.load_masks(pid, oid)[0]


@app.get("/api/projects/{pid}/objects/{oid}/mask/{frame}")
def mask_image(pid: str, oid: str, frame: int):
    record = next((o for o in store.get(pid)["objects"] if o["id"] == oid), None)
    if not record or not 0 <= frame < len(record["present"]):
        raise KeyError("No such mask")
    mask = _masks(pid, oid, record["revision"])[frame]
    colour = [int(record["color"][i:i + 2], 16) for i in (5, 3, 1)]
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = [*colour, 150]
    return Response(cv2.imencode(".png", rgba)[1].tobytes(), media_type="image/png")


@app.patch("/api/projects/{pid}/objects/{oid}")
def rename(pid: str, oid: str, body: dict):
    doc = store.get(pid)
    for o in doc["objects"]:
        if o["id"] == oid:
            o["label"] = str(body.get("label", o["label"]))[:40]
    return store.save(doc)


@app.delete("/api/projects/{pid}/objects/{oid}")
def delete_object(pid: str, oid: str):
    doc = store.get(pid)
    if not any(o["id"] == oid for o in doc["objects"]):
        raise KeyError("No such object")
    doc["objects"] = [o for o in doc["objects"] if o["id"] != oid]
    (store.folder(pid) / "objects" / f"{oid}.npz").unlink(missing_ok=True)
    return store.save(doc)


@app.post("/api/projects/{pid}/plan")
def make_plan(pid: str, body: dict):
    doc = store.get(pid)
    instruction = str(body.get("instruction", ""))[:600].strip()
    if not instruction:
        raise ValueError("Type an instruction.")
    safety.check_text(instruction)
    frames = video.read(store.video_path(doc))
    frame = frames[min(int(body.get("frame", 0)), len(frames) - 1)]
    history = [f"{v['operation']} {v.get('params', {}).get('prompt', '')}" for v in doc["versions"][1:]]
    return jobs.submit("plan", lambda p: planner.plan(instruction, frame, history), pid)


@app.post("/api/projects/{pid}/edits")
def edit(pid: str, body: dict):
    store.get(pid)
    steps = body.get("steps") or []
    if not steps or any(s.get("operation") not in ops.REGISTRY for s in steps):
        raise ValueError("No valid edit steps.")
    for s in steps:
        safety.check_text((s.get("params") or {}).get("prompt"))
    frame, ids = int(body.get("frame", 0)), body.get("objects") or None
    if len(steps) == 1:
        return jobs.submit("edit", lambda p: pipeline.apply_step(
            pid, steps[0], ids, frame, keyframes=body.get("keyframes"), progress=p), pid)
    return jobs.submit("edit", lambda p: pipeline.apply_plan(pid, steps, ids, frame, p), pid)


@app.post("/api/projects/{pid}/background")
def background(pid: str, image: UploadFile = File(...), objects: str = Form("")):
    store.get(pid)
    path = save_upload(image, ".img")
    plate = cv2.imread(str(path))
    path.unlink()
    if plate is None:
        raise ValueError("Not a readable image.")
    plate = plate[..., ::-1].copy()
    ids = [o for o in objects.split(",") if o] or None
    return jobs.submit("edit", lambda p: pipeline.apply_step(
        pid, {"operation": "replace_background", "target": None if ids else "person"}, ids, image=plate, progress=p), pid)


@app.post("/api/projects/{pid}/tryon")
def try_on(pid: str, garment: UploadFile = File(...), category: str = Form("top")):
    store.get(pid)
    if tryon.missing():
        raise RuntimeError("WearAct is not installed. " + tryon.status()["how"])
    path = save_upload(garment, ".png")
    def run(progress):
        try:
            return tryon.apply(pid, path, category, progress=progress)
        finally:
            path.unlink(missing_ok=True)
    return jobs.submit("try-on", run, pid)


@app.post("/api/projects/{pid}/history/{action}")
def history(pid: str, action: str, body: dict | None = None):
    if action == "undo":
        return pipeline.undo(pid)
    if action == "redo":
        return pipeline.redo(pid)
    if action == "checkout":
        return pipeline.checkout(pid, (body or {}).get("version"))
    raise KeyError("Unknown action")


@app.post("/api/projects/{pid}/analysis")
def analyse(pid: str, body: dict):
    store.get(pid)
    kind, frame = str(body.get("kind")), int(body.get("frame", 0))
    fn = {"pointcloud": lambda p: analysis.point_cloud(pid, frame),
          "scene_graph": lambda p: analysis.scene_graph(pid, frame)}.get(kind, lambda p: analysis.run(pid, kind, p))
    return jobs.submit(f"analysis:{kind}", fn, pid)


def export_args(body):
    allowed = ("kind", "container", "aspect", "resolution", "fit", "label_ai", "frame", "object_id",
               "start_frame", "end_frame")
    return {k: body[k] for k in allowed if body.get(k) is not None}


@app.post("/api/projects/{pid}/export")
def make_export(pid: str, body: dict):
    store.get(pid)
    args = export_args(body)
    return jobs.submit("export", lambda p: {"file": export.run(pid, **args)}, pid)


@app.post("/api/projects/{pid}/audio")
def replace_audio(pid: str, audio: UploadFile = File(...), authorized: bool = Form(False),
                  settings: str = Form("{}")):
    store.get(pid)
    if not authorized:
        raise PermissionError("Confirm you are authorised to use this audio.")
    args = {**export_args(json.loads(settings)), "kind": "video"}
    path = save_upload(audio, Path(audio.filename or "a.m4a").suffix[:8])
    if not video.has_audio(path):
        path.unlink()
        raise ValueError("That file has no audio track.")

    def run(progress):
        try:
            return {"file": export.run(pid, audio_file=path, **args)}
        finally:
            path.unlink(missing_ok=True)
    return jobs.submit("export", run, pid)


@app.get("/api/jobs/{jid}")
def job(jid: str):
    return jobs.JOBS[jid]


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    jobs.JOBS[jid]["cancel"] = True
    return jobs.JOBS[jid]


def _local(socket):
    origin = socket.headers.get("origin")
    return origin is None or origin in ORIGINS


@app.websocket("/ws/live")
async def live_socket(socket: WebSocket):
    if not _local(socket):
        return await socket.close(code=1008)
    await socket.accept()
    session = live.Session()
    try:
        try:
            await asyncio.to_thread(session.warm)
        except RuntimeError as error:
            await socket.send_text(json.dumps({"error": str(error)[:300]}))
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect":
                break
            try:
                if message.get("text"):
                    session.configure(json.loads(message["text"]))
                    continue
                data = message["bytes"]
                if len(data) > 8_000_000:
                    raise ValueError("Frame too large.")
                if data[:1] == b"B":  # uploaded live background
                    image = cv2.imdecode(np.frombuffer(data[1:], np.uint8), cv2.IMREAD_COLOR)
                    session.background = None if image is None else image[..., ::-1].copy()
                    continue
                encoded, stats = await asyncio.to_thread(session.process, data)
                await socket.send_text(json.dumps(stats))
                await socket.send_bytes(encoded)
            except (ValueError, RuntimeError) as error:
                await socket.send_text(json.dumps({"error": str(error)[:300]}))
    except WebSocketDisconnect:
        pass
