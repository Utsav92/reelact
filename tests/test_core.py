"""Fast tests: no model weights needed."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "scripts")]
import synthetic
from reelact import config, export, motion, ops, planner, quality, safety, store, video


@pytest.fixture(scope="module")
def clip():
    return synthetic.clip(n=12, w=320, h=180)


def ctx(clip, depth=True):
    frames, masks = clip
    ramp = np.tile(np.linspace(0, 1, frames.shape[1])[None, :, None], (len(frames), 1, frames.shape[2])).astype(np.float32)
    return ops.Context(frames, 24, masks, depth_fn=lambda: ramp)


def test_video_roundtrip_and_probe(tmp_path, clip):
    video.write(tmp_path / "a.mp4", clip[0], 24)
    meta = video.probe(tmp_path / "a.mp4")
    assert (meta["width"], meta["height"], round(meta["fps"])) == (320, 180, 24)
    assert video.read(tmp_path / "a.mp4").shape == clip[0].shape


@pytest.mark.parametrize("name", ["recolor", "grade", "snow", "rain", "fog", "depth_of_field", "relight", "grain", "isolate"])
def test_operation_changes_frames_and_keeps_shape(clip, name):
    out = ops.REGISTRY[name]["fn"](ctx(clip), dict(ops.REGISTRY[name]["params"], color="blue"))
    assert out.shape == clip[0].shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - clip[0]).mean() > 0.3


def test_recolor_only_touches_selection(clip):
    import cv2
    out = ops.REGISTRY["recolor"]["fn"](ctx(clip), {"color": "blue"})
    far = ~cv2.dilate(clip[1][0].astype(np.uint8), np.ones((15, 15))).astype(bool)
    assert quality.psnr(out[0], clip[0][0], far) > 45


def test_removal_reconstructs_panning_background(clip):
    frames, masks = clip
    out = ops.REGISTRY["remove_object"]["fn"](ctx(clip), {"generative_fill": False})
    red = lambda f, m: (np.abs(f[m].astype(int) - [200, 40, 50]).sum(1) < 60).mean()
    assert red(frames[5], masks[5]) > 0.5 and red(out[5], masks[5]) < 0.05


def test_flow_warping_error_detects_flicker(clip):
    frames = clip[0]
    noisy = np.clip(frames + np.random.default_rng(0).normal(0, 20, frames.shape), 0, 255).astype(np.uint8)
    assert np.mean(quality.warping_error(noisy)) > 3 * np.mean(quality.warping_error(frames))


def test_scene_cut_detection(clip):
    frames = np.concatenate([clip[0][:5], 255 - clip[0][:5] // np.array([1, 4, 4], np.uint8)])
    assert motion.scene_cuts(frames) == [0, 5]


def test_depth_of_field_focuses_on_the_near_centre_by_default():
    frames = np.random.default_rng(0).integers(0, 255, (2, 120, 160, 3), np.uint8)
    depth = np.full((2, 120, 160), 0.1, np.float32)
    depth[:, 30:90, 40:120] = 0.45  # subject: nearer than the wall, far from the old fixed focus of 0.8
    out = ops.REGISTRY["depth_of_field"]["fn"](ops.Context(frames, 24, depth_fn=lambda: depth), {"focus": None})
    change = np.abs(out.astype(int) - frames).mean((0, 3))
    assert change[50:70, 70:90].mean() < 1 < change[:15, :15].mean()


def test_keyframed_opacity(clip):
    frames = clip[0]
    out = ops.apply_keyframes(frames, 255 - frames, [[0, 0], [11, 1]])
    assert np.array_equal(out[0], frames[0]) and np.array_equal(out[11], 255 - frames[11])


@pytest.mark.parametrize("text", ["undress her", "make him nude", "do a face swap"])
def test_safety_refuses(text):
    with pytest.raises(safety.Refused):
        planner.plan(text, np.zeros((8, 8, 3), np.uint8))


def test_rule_fallback_and_validation():
    steps = planner.validate(planner.rules("remove the chair and then make it snow"))
    assert [s["operation"] for s in steps] == ["remove_object", "snow"] and steps[0]["target"] == "chair"
    assert planner.validate([{"operation": "rm -rf"}]) == []


@pytest.mark.parametrize("aspect,expected", [("9:16", (480, 854)), ("16:9", (854, 480)), ("1:1", (480, 480)), ("4:5", (480, 600))])
def test_export_sizes(aspect, expected):
    assert export.output_size(640, 360, aspect, 480) == expected


def test_api_project_history_export_and_guards(tmp_path, monkeypatch, clip):
    from fastapi.testclient import TestClient

    from reelact.app import app
    monkeypatch.setattr(config, "DATA", tmp_path)
    client = TestClient(app)
    video.write(tmp_path / "in.mp4", clip[0], 24)
    with open(tmp_path / "in.mp4", "rb") as f:
        doc = client.post("/api/projects", files={"file": ("in.mp4", f)}).json()
    pid = doc["id"]

    def run(response):
        job = response.json()
        import time
        while job["state"] in ("queued", "running"):
            time.sleep(0.1)
            job = client.get(f"/api/jobs/{job['id']}").json()
        assert job["state"] == "done", job
        return job["result"]

    run(client.post(f"/api/projects/{pid}/edits", json={"steps": [{"operation": "grade", "params": {"look": "noir"}}]}))
    edited = client.get(f"/api/projects/{pid}").json()
    assert len(edited["versions"]) == 2 and edited["versions"][1]["metrics"]["frames"] == 12
    assert client.post(f"/api/projects/{pid}/history/undo").json()["head"] == "v0"
    assert client.post(f"/api/projects/{pid}/history/redo").json()["head"] == edited["head"]
    out = run(client.post(f"/api/projects/{pid}/export", json={"kind": "video", "aspect": "1:1", "resolution": 480}))
    assert video.probe(store.folder(pid) / out["file"])["width"] == 480
    assert client.get(f"/api/projects/{pid}/files/..%2F..%2Freelact.db").status_code == 404
    assert client.post("/api/projects", headers={"origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 400
    assert client.post(f"/api/projects/{pid}/plan", json={"instruction": "undress them"}).status_code == 422
    assert client.delete(f"/api/projects/{pid}").status_code == 200 and not store.folder(pid).exists()


def test_move_object_repositions_selection(clip):
    frames, masks = clip
    out = ops.REGISTRY["move_object"]["fn"](ctx(clip), {"dx": 0.4, "dy": 0.0})
    red = lambda f, m: (np.abs(f[m].astype(int) - [200, 40, 50]).sum(1) < 60).mean()
    shift = int(0.4 * frames.shape[2])
    assert red(out[5], np.roll(masks[5], shift, axis=1)) > 0.5 and red(out[5], masks[5]) < 0.1


def test_move_instruction_rule():
    step = planner.validate(planner.rules("move the chair to the left"))[0]
    assert step["operation"] == "move_object" and step["target"] == "chair" and step["params"]["dx"] < 0


def _tone(path, seconds):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=duration={seconds}", str(path)], check=True)
    return path


@pytest.mark.parametrize("seconds", [0.1, 3])
def test_audio_never_changes_video_length(tmp_path, clip, seconds):
    video.write(tmp_path / "a.mp4", clip[0], 24, audio_from=_tone(tmp_path / "a.m4a", seconds))
    assert len(video.read(tmp_path / "a.mp4")) == len(clip[0])
    assert video.has_audio(tmp_path / "a.mp4")


def test_replace_audio_keeps_settings_and_normal_export(tmp_path, monkeypatch, clip):
    from fastapi.testclient import TestClient
    from reelact import app
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    video.write(tmp_path / "in.mp4", clip[0], 24)
    client = TestClient(app.app)

    def wait(job):
        while job["state"] in ("queued", "running"):
            time.sleep(0.05)
            job = client.get(f"/api/jobs/{job['id']}").json()
        assert job["state"] == "done", job
        return job["result"]["file"]

    with open(tmp_path / "in.mp4", "rb") as f:
        pid = client.post("/api/projects", files={"file": ("in.mp4", f)}).json()["id"]
    plain = wait(client.post(f"/api/projects/{pid}/export", json={"aspect": "1:1"}).json())
    with open(_tone(tmp_path / "t.m4a", 0.1), "rb") as f:
        replaced = wait(client.post(f"/api/projects/{pid}/audio", files={"audio": ("t.m4a", f)},
                                    data={"authorized": "true", "settings": '{"aspect": "1:1", "start_frame": 2}'}).json())
    assert plain != replaced
    out = store.folder(pid) / replaced
    assert video.probe(out)["width"] == video.probe(out)["height"] and len(video.read(out)) == len(clip[0]) - 2
    with open(tmp_path / "in.mp4", "rb") as f:  # no audio track
        bad = client.post(f"/api/projects/{pid}/audio", files={"audio": ("x.mp4", f)}, data={"authorized": "true"})
    assert bad.status_code == 400


def test_live_selection_survives_upload_size_change(monkeypatch):
    import cv2
    from reelact import live, perception
    prompts = []

    def fake(frame, points=None, box=None):
        h, w = frame.shape[:2]
        prompts.append((np.array(points[0]) / [w, h]) if points else np.array(box) / [w, h, w, h])
        mask = np.zeros((h, w), bool)
        mask[h // 4:h // 2, w // 4:w // 2] = True
        return mask, 0.9

    monkeypatch.setattr(perception, "segment_image", fake)
    session = live.Session()
    session.configure({"click": [0.3, 0.3]})
    for w, h in ((640, 480), (384, 288), (640, 480)):
        session.process(cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes())
    assert np.allclose(prompts[0], [0.3, 0.3])
    assert np.allclose(prompts[1], prompts[2], atol=0.02) and prompts[1][2] < 0.55


def _fake_segmenter(monkeypatch):
    """Segments the red pixels inside the prompted box, like a perfect tracker that only sees the box."""
    from reelact import perception

    def fake(frame, points=None, box=None):
        h, w = frame.shape[:2]
        red = (frame[..., 0] > 150) & (frame[..., 1] < 90)
        inside = np.zeros_like(red)
        x0, y0, x1, y1 = box if box else (0, 0, w, h)
        inside[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = True
        mask = red & inside
        return mask, 0.95 if mask.any() else 0.02

    monkeypatch.setattr(perception, "segment_image", fake)


def _scene(x=None, colour=(210, 30, 40)):
    import cv2
    frame = np.random.default_rng(1).integers(90, 150, (360, 640, 3), np.uint8)
    if x is not None:
        frame[120:220, x:x + 80] = colour
        frame[150:160, x:x + 80] = (240, 220, 40)
    return cv2.imencode(".jpg", frame[..., ::-1])[1].tobytes()


def test_live_finds_object_again_after_jump_and_absence(monkeypatch):
    from reelact import live
    _fake_segmenter(monkeypatch)
    session = live.Session()
    session.configure({"click": [100 / 640, 170 / 360]})
    assert session.process(_scene(60))[1]["selected"]
    jumped = session.process(_scene(450))[1]  # far outside the previous box
    assert jumped["selected"] and session.box[0] > 0.6
    for _ in range(4):
        gone = session.process(_scene(None))[1]
        assert not gone["selected"] and gone["searching"]
    assert session.process(_scene(250))[1]["selected"]
    session.configure({"clear": True})
    assert not session.process(_scene(250))[1]["searching"]


def test_brush_paints_exactly_the_stroke():
    from reelact import pipeline
    mask = pipeline.paint((100, 200), {"points": [[20, 50], [120, 50]], "radius": 10})
    assert mask[50, 70] and mask[42, 70] and not mask[30, 70] and not mask[50, 150]
    assert pipeline.paint((100, 200), {"points": [[5, 5]], "radius": 4}).sum() > 30
    with pytest.raises(ValueError):
        pipeline.paint((100, 200), {"points": []})
