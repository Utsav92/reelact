"""Detection, SAM 2 segmentation/tracking, depth, pose and action recognition."""
import numpy as np
import torch
from PIL import Image

from . import config, runtime
from .runtime import DEVICE

PERCEPTION = ("detector", "sam2_image", "sam2_video", "depth")


def _detector():
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    name = config.MODELS["detector"]
    return AutoProcessor.from_pretrained(name), AutoModelForZeroShotObjectDetection.from_pretrained(name).to(DEVICE).eval()


def detect(frame, text, threshold=0.3):
    """Text-prompted boxes. Returns [{label, score, box:[x0,y0,x1,y1]}]."""
    with runtime.lock:
        processor, model = runtime.get("detector", _detector, PERCEPTION)
        image = Image.fromarray(frame)
        prompt = " ".join(f"{t.strip().lower()}." for t in text.split(",") if t.strip())
        with runtime.timed("detection"), torch.inference_mode():
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
            outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=threshold, text_threshold=0.25,
                target_sizes=[image.size[::-1]])[0]
    found = [{"label": label or prompt, "score": round(float(score), 3), "box": [round(float(v), 1) for v in box]}
             for box, score, label in zip(result["boxes"], result["scores"], result["text_labels"])]
    found.sort(key=lambda d: -d["score"])
    return found


def _sam_image():
    from transformers import Sam2Model, Sam2Processor
    name = config.MODELS["sam2"]
    return Sam2Processor.from_pretrained(name), Sam2Model.from_pretrained(name).to(DEVICE).eval()


def segment_image(frame, points=None, labels=None, box=None):
    """Single-frame SAM 2 mask from click points and/or a box."""
    with runtime.lock:
        processor, model = runtime.get("sam2_image", _sam_image, PERCEPTION)
        kwargs = {}
        if points:
            kwargs["input_points"] = [[points]]
            kwargs["input_labels"] = [[labels or [1] * len(points)]]
        if box:
            kwargs["input_boxes"] = [[box]]
        with runtime.timed("segmentation"), torch.inference_mode():
            inputs = processor(images=Image.fromarray(frame), return_tensors="pt", **kwargs).to(DEVICE)
            out = model(**inputs, multimask_output=True)
            masks = processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0]
            best = int(out.iou_scores[0, 0].argmax())
    return masks[best].numpy().astype(bool), float(out.iou_scores[0, 0, best])


def _sam_video():
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    name = config.MODELS["sam2"]
    return Sam2VideoProcessor.from_pretrained(name), Sam2VideoModel.from_pretrained(name).to(DEVICE).eval()


def track(frames, prompts, shot=None, progress=lambda f: None):
    """Propagate one object's mask through a shot.

    prompts: [{frame, points?, labels?, box?, mask?}] (later entries correct earlier ones).
    Returns (masks (N,H,W) bool, per-frame presence confidence).
    """
    n, h, w = frames.shape[:3]
    start, end = shot or (0, n)
    masks = np.zeros((n, h, w), bool)
    confidence = np.zeros(n, np.float32)
    prompts = [p for p in prompts if start <= p["frame"] < end]
    if not prompts:
        raise ValueError("No selection inside this shot.")
    with runtime.lock:
        processor, model = runtime.get("sam2_video", _sam_video, PERCEPTION)
        with runtime.timed("tracking", end - start), torch.inference_mode():
            session = processor.init_video_session(video=list(frames[start:end]), inference_device=DEVICE,
                                                   video_storage_device="cpu", dtype=torch.float32)
            for p in prompts:
                kwargs = {}
                if p.get("points"):
                    kwargs["input_points"] = [[p["points"]]]
                    kwargs["input_labels"] = [[p.get("labels") or [1] * len(p["points"])]]
                if p.get("box"):
                    kwargs["input_boxes"] = [[p["box"]]]
                index = p["frame"] - start
                if p.get("mask") is not None:  # a painted frame carries no points or box
                    kwargs = {"input_masks": [p["mask"].astype(np.float32)]}
                if kwargs:
                    processor.add_inputs_to_inference_session(session, frame_idx=index, obj_ids=1, **kwargs)
                    model(session, frame_idx=index)
            anchor = min(p["frame"] for p in prompts) - start
            done = 0
            passes = [False] + ([True] if anchor > 0 else [])
            for reverse in passes:
                for out in model.propagate_in_video_iterator(session, start_frame_idx=anchor, reverse=reverse):
                    logits = processor.post_process_masks([out.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
                    index = start + out.frame_idx
                    masks[index] = logits[0, 0].cpu().numpy() > 0
                    if out.object_score_logits is not None:
                        confidence[index] = float(torch.sigmoid(out.object_score_logits.flatten()[0]))
                    done += 1
                    progress(min(done / (end - start), 1.0))
    return masks, confidence


def _depth():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = config.MODELS["depth"]
    return AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).to(DEVICE).eval()


def depth(frames, progress=lambda f: None):
    """Relative inverse depth in [0,1] (1 = nearest), normalised over the whole clip."""
    out = []
    with runtime.lock:
        processor, model = runtime.get("depth", _depth, PERCEPTION)
        with runtime.timed("depth", len(frames)), torch.inference_mode():
            for i in range(0, len(frames), 4):
                batch = [Image.fromarray(f) for f in frames[i:i + 4]]
                inputs = processor(images=batch, return_tensors="pt").to(DEVICE)
                pred = model(**inputs).predicted_depth[:, None]
                pred = torch.nn.functional.interpolate(pred, size=frames.shape[1:3], mode="bilinear")
                out.extend(pred[:, 0].cpu().numpy())
                progress(min((i + 4) / len(frames), 1.0))
    result = np.stack(out).astype(np.float32)
    lo, hi = np.percentile(result[:, ::4, ::4], [1, 99])
    # float32: the percentiles are float64 and would otherwise widen the result, which OpenCV filters reject.
    return np.clip((result - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def _pose():
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    return keypointrcnn_resnet50_fpn(weights=weights, min_size=480).eval()


def pose(frames, progress=lambda f: None):
    """COCO-17 keypoints for the most confident person per frame (None if absent). Runs on CPU."""
    result = []
    with runtime.lock:
        model = runtime.get("pose", _pose)
        with runtime.timed("pose", len(frames)), torch.inference_mode():
            for i, frame in enumerate(frames):
                x = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255
                out = model([x])[0]
                if len(out["scores"]) and float(out["scores"][0]) > 0.8:
                    kp = out["keypoints"][0].numpy()
                    visible = out["keypoints_scores"][0].numpy() > 2.0
                    result.append([[round(float(a), 1), round(float(b), 1), int(v)] for (a, b, _), v in zip(kp, visible)])
                else:
                    result.append(None)
                progress((i + 1) / len(frames))
    return result


ACTIONS = ["walking", "running", "dancing", "sitting", "talking to the camera", "waving", "jumping",
           "cooking", "exercising", "playing a sport", "driving", "no person, a static scene"]


def _action():
    from transformers import AutoProcessor, XCLIPModel
    name = config.MODELS["action"]
    return AutoProcessor.from_pretrained(name), XCLIPModel.from_pretrained(name).to(DEVICE).eval()


def action(frames, labels=ACTIONS):
    """Zero-shot action recognition with X-CLIP over 8 sampled frames."""
    with runtime.lock:
        processor, model = runtime.get("action", _action)
        sample = [frames[i] for i in np.linspace(0, len(frames) - 1, 8).astype(int)]
        with runtime.timed("action", 8), torch.inference_mode():
            inputs = processor(text=[f"a video of {l}" for l in labels], videos=list(sample),
                               return_tensors="pt", padding=True).to(DEVICE)
            probs = model(**inputs).logits_per_video[0].softmax(-1).cpu().numpy()
    order = probs.argsort()[::-1][:4]
    return [{"label": labels[i], "probability": round(float(probs[i]), 3)} for i in order]
