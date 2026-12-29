"""Analysis views: depth, optical flow, segmentation, pose, camera motion, point cloud, scene graph, action."""
import cv2
import numpy as np

from . import motion, perception, runtime, store, video

BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def _out(pid, name):
    path = store.folder(pid) / "analysis"
    path.mkdir(exist_ok=True)
    return path / name


def _hex(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def run(pid, kind, progress=lambda f: None):
    doc = store.get(pid)
    frames = video.read(store.folder(pid) / "source.mp4")
    fps = doc["fps"]
    info = {}
    if kind == "depth":
        d = perception.depth(frames, progress)
        rendered = [cv2.cvtColor(cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB) for x in d]
        info = {"note": "Relative depth (Depth Anything V2 Small), not metric."}
    elif kind == "flow":
        rendered, magnitude = [np.zeros_like(frames[0])], []
        with runtime.timed("optical_flow", len(frames)):
            for i in range(1, len(frames)):
                f = motion.flow(frames[i - 1], frames[i])
                mag, angle = cv2.cartToPolar(f[..., 0], f[..., 1])
                magnitude.append(float(mag.mean()))
                hsv = np.dstack([angle * 90 / np.pi, np.full_like(mag, 255), np.clip(mag * 24, 0, 255)]).astype(np.uint8)
                rendered.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
                progress(i / len(frames))
        info = {"mean_flow_px": magnitude}
    elif kind == "segmentation":
        layers = [(o, store.load_masks(pid, o["id"])[0]) for o in doc["objects"]]
        if not layers:
            raise ValueError("Select or auto-detect objects first.")
        rendered = []
        for i, frame in enumerate(frames):
            canvas = frame.astype(np.float32) * 0.45
            for o, m in layers:
                canvas[m[i]] = frame[m[i]] * 0.35 + _hex(o["color"]) * 0.65
            canvas = canvas.astype(np.uint8)
            for o, m in layers:
                if o["boxes"][i]:
                    x, y = o["boxes"][i][:2]
                    cv2.putText(canvas, o["label"], (x + 3, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            rendered.append(canvas)
            progress((i + 1) / len(frames))
    elif kind == "pose":
        poses = perception.pose(frames, progress)
        rendered = []
        for i, frame in enumerate(frames):
            canvas = np.ascontiguousarray(frame).copy()
            for wrist in (9, 10, 0):  # trajectories over the last second
                trail = [p[wrist][:2] for p in poses[max(0, i - int(fps)):i + 1] if p and p[wrist][2]]
                if len(trail) > 1:
                    cv2.polylines(canvas, [np.int32(trail)], False, (255, 200, 87), 2, cv2.LINE_AA)
            p = poses[i]
            if p:
                for a, b in BONES:
                    if p[a][2] and p[b][2]:
                        cv2.line(canvas, (int(p[a][0]), int(p[a][1])), (int(p[b][0]), int(p[b][1])), (67, 217, 173), 2, cv2.LINE_AA)
                for x, y, v in p:
                    if v:
                        cv2.circle(canvas, (int(x), int(y)), 3, (255, 93, 115), -1)
            rendered.append(canvas)
        info = {"keypoints": poses, "detected_frames": sum(p is not None for p in poses)}
    elif kind == "camera":
        path = motion.camera_path(frames)
        h, w = frames.shape[1:3]
        centre = np.float64([[[w / 2, h / 2]]])
        track = [cv2.perspectiveTransform(centre, m)[0, 0] - centre[0, 0] for m in path]
        return {"kind": kind, "trajectory": [[round(float(x), 2), round(float(y), 2)] for x, y in track],
                "cuts": doc["cuts"], "note": "2D background homography, not a 3D camera solve."}
    elif kind == "action":
        return {"kind": kind, "predictions": perception.action(frames),
                "note": "Zero-shot X-CLIP over a fixed label list."}
    else:
        raise ValueError("Unknown analysis.")
    file = _out(pid, f"{kind}.mp4")
    video.write(file, rendered, fps)
    return {"kind": kind, "file": f"analysis/{file.name}", **info}


def point_cloud(pid, frame_index=0, step=3):
    """Single-view point cloud from relative depth with an assumed 60 degree field of view."""
    frames = video.read(store.folder(pid) / "source.mp4")
    if not 0 <= frame_index < len(frames):
        raise ValueError("Frame out of range.")
    frame = frames[frame_index]
    d = perception.depth(frame[None])[0]
    h, w = d.shape
    focal = w / (2 * np.tan(np.radians(30)))
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    z = 1.0 / (0.25 + d[ys, xs])
    points = np.stack([(xs - w / 2) / focal * z, -(ys - h / 2) / focal * z, -z], -1).reshape(-1, 3)
    colors = frame[ys, xs].reshape(-1, 3)
    ply = _out(pid, "points.ply")
    with open(ply, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]} {c[1]} {c[2]}\n")
    return {"kind": "pointcloud", "file": "analysis/points.ply", "count": len(points),
            "note": "Single-view, relative scale. Not a multi-view reconstruction."}


def scene_graph(pid, frame_index=0):
    doc = store.get(pid)
    frames = video.read(store.folder(pid) / "source.mp4")
    d = perception.depth(frames[frame_index][None])[0]
    nodes = []
    for o in doc["objects"]:
        mask = store.load_masks(pid, o["id"])[0][frame_index]
        if mask.any():
            ys, xs = np.nonzero(mask)
            nodes.append({"id": o["id"], "label": o["label"], "x": float(xs.mean()), "y": float(ys.mean()),
                          "nearness": round(float(np.median(d[mask])), 3), "box": o["boxes"][frame_index]})
    edges = []
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            relations = [f"{'left' if a['x'] < b['x'] else 'right'} of"]
            if abs(a["nearness"] - b["nearness"]) > 0.1:
                relations.append("in front of" if a["nearness"] > b["nearness"] else "behind")
            ax, bx = a["box"], b["box"]
            if min(ax[2], bx[2]) > max(ax[0], bx[0]) and min(ax[3], bx[3]) > max(ax[1], bx[1]):
                relations.append("overlaps")
            edges.append({"from": a["label"], "to": b["label"], "relations": relations})
    return {"kind": "scene_graph", "frame": frame_index, "nodes": nodes, "edges": edges}
