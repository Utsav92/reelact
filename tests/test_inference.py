"""Real model inference. Run with: pytest -m models"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "scripts")]
import synthetic
from reelact import config, ops, perception, pipeline, registry, store, video

pytestmark = pytest.mark.models
missing = [m for m in config.MODELS.values() if not registry.cached(m)]


@pytest.mark.skipif(bool(missing), reason=f"missing weights: {missing}")
def test_sam2_tracks_and_human_edits_need_consent(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)
    frames, truth = synthetic.clip(n=10, w=384, h=216)
    video.write(tmp_path / "in.mp4", frames, 24)
    pid = pipeline.create_project(tmp_path / "in.mp4", "t")["id"]
    ys, xs = np.nonzero(truth[0])
    obj = pipeline.add_object(pid, 0, box=[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
    masks = store.load_masks(pid, obj["id"])[0]
    assert np.mean([(m & t).sum() / (m | t).sum() for m, t in zip(masks, truth)]) > 0.9
    with pytest.raises(PermissionError):
        pipeline.apply_step(pid, {"operation": "recolor", "target": "shirt", "params": {"color": "red"}}, [obj["id"]])
    pipeline.apply_step(pid, {"operation": "generate_object", "params": {"prompt": "a green watermelon"}}, [obj["id"]])
    assert store.get(pid)["versions"][-1]["method"] == "generative"


def test_depth_and_detection():
    frames, _ = synthetic.clip(n=2, w=384, h=216)
    assert perception.depth(frames).shape == (2, 216, 384)
    assert isinstance(perception.detect(frames[0], "red object"), list)


def test_relight_works_on_real_depth():
    """The fast tests use a float32 ramp; the model's own depth map once came out as float64 and crashed relight."""
    frames, _ = synthetic.clip(n=2, w=384, h=216)
    out = ops.REGISTRY["relight"]["fn"](ops.Context(frames, 24), dict(ops.REGISTRY["relight"]["params"]))
    assert out.shape == frames.shape and np.abs(out.astype(int) - frames).mean() > 1
