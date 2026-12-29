"""Optical flow, camera motion, scene cuts and flow-based warping."""
import cv2
import numpy as np


def gray(frame):
    return cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)


_dis = None


def flow(src, dst):
    """Dense flow from src to dst: dst(x + f(x)) corresponds to src(x)."""
    global _dis
    _dis = _dis or cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _dis.calc(gray(src), gray(dst), None)


def warp(image, backward_flow, interpolation=cv2.INTER_LINEAR):
    """Sample `image` at x + backward_flow(x)."""
    h, w = backward_flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, grid_x + backward_flow[..., 0], grid_y + backward_flow[..., 1],
                     interpolation, borderMode=cv2.BORDER_REPLICATE)


def scene_cuts(frames, threshold=0.45):
    """Indices where a new shot starts (colour-histogram distance)."""
    cuts, previous = [0], None
    for i, frame in enumerate(frames):
        hsv = cv2.cvtColor(np.ascontiguousarray(frame[::4, ::4]), cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
        if previous is not None and cv2.compareHist(previous, hist, cv2.HISTCMP_BHATTACHARYYA) > threshold:
            cuts.append(i)
        previous = hist
    return cuts


def shots(frames):
    cuts = scene_cuts(frames)
    return list(zip(cuts, cuts[1:] + [len(frames)]))


def shot_of(frames, index):
    return next((a, b) for a, b in shots(frames) if a <= index < b)


def homography(src, dst, exclude=None):
    """Background homography mapping src pixels to dst pixels (identity if not enough features)."""
    mask = None if exclude is None else (~cv2.dilate(exclude.astype(np.uint8), np.ones((15, 15))).astype(bool)).astype(np.uint8) * 255
    a = gray(src)
    points = cv2.goodFeaturesToTrack(a, 600, 0.01, 8, mask=mask)
    if points is None or len(points) < 12:
        return np.eye(3)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(a, gray(dst), points, None, winSize=(21, 21), maxLevel=3)
    good = status.ravel() == 1
    if good.sum() < 12:
        return np.eye(3)
    matrix, _ = cv2.findHomography(points[good], moved[good], cv2.RANSAC, 3.0)
    return np.eye(3) if matrix is None else matrix


def camera_path(frames, masks=None):
    """Cumulative homographies from frame 0 to each frame (reset at scene cuts)."""
    cuts = set(scene_cuts(frames))
    path = [np.eye(3)]
    for i in range(1, len(frames)):
        if i in cuts:
            path.append(np.eye(3))
        else:
            step = homography(frames[i - 1], frames[i], None if masks is None else masks[i - 1])
            path.append(step @ path[-1])
    return path
