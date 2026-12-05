"""Single-subject pose track for a whole video (the main player = the person filmed up close).

Top-down: YOLOX finds people every few frames, RTMPose runs only on the tracked subject,
whose box is carried frame to frame from its own keypoints. ~20x cheaper than running
Body() on every person in every frame.

python src/pose_track.py VIDEO OUT.npz [--fps 30] [--start S] [--dur D]
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / max(u, 1e-6)


def kps_box(k, c, W, H, pad=0.25):
    ok = c > 0.3
    if ok.sum() < 5:
        return None
    p = k[ok]
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    w, h = x1 - x0, y1 - y0
    s = max(w, h * 0.6)
    cx = (x0 + x1) / 2
    return np.array([max(0, cx - s / 2 - pad * s), max(0, y0 - pad * h),
                     min(W, cx + s / 2 + pad * s), min(H, y1 + pad * h)], np.float32)


def pick_subject(boxes, prev, W, H):
    """Tracked box if it is still there, else the biggest person standing fully in frame."""
    if len(boxes) == 0:
        return None
    if prev is not None:
        ious = [iou(b, prev) for b in boxes]
        j = int(np.argmax(ious))
        if ious[j] > 0.3:
            return boxes[j]
    cand = [b for b in boxes if b[3] < 0.985 * H and (b[3] - b[1]) > 0.12 * H]
    if not cand:
        return None
    return max(cand, key=lambda b: (b[3] - b[1]) * (b[2] - b[0]))


def track(video, fps_out=30.0, start=0.0, dur=None, det_every=8, log=None):
    from rtmlib import Body
    body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    det, pose = body.det_model, body.pose_model
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / fps_out)))
    f0 = int(start * fps); f1 = n if dur is None else min(n, int((start + dur) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out_f, out_k, out_c = [], [], []
    box, since_det = None, det_every
    for f in range(f0, f1):
        if (f - f0) % step:
            if not cap.grab():
                break
            continue
        ok, im = cap.read()
        if not ok:
            break
        if box is None or since_det >= det_every:
            boxes = det(im)
            nb = pick_subject(boxes, box, W, H)
            box = nb if nb is not None else box
            since_det = 0
        since_det += 1
        if box is None:
            continue
        k, s = pose(im, bboxes=[box])
        k, s = k[0], s[0]
        c = np.clip(s / 10.0, 0, 1) if s.max() > 1.5 else s   # rtmpose simcc scores ~0-10
        out_f.append(f); out_k.append(k); out_c.append(c)
        nb = kps_box(k, c, W, H)
        if nb is None or c.mean() < 0.35:
            since_det = det_every          # lost: re-detect next frame
        else:
            box = nb
        if log and len(out_f) % 500 == 0:
            print(f"{video}: frame {f}/{f1}", flush=True)
    return dict(frame=np.array(out_f), kps=np.array(out_k, np.float32), conf=np.array(out_c, np.float32),
                fps=fps, w=W, h=H)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=30); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float)
    a = ap.parse_args()
    r = track(a.video, a.fps, a.start, a.dur, log=True)
    np.savez_compressed(a.out, **r)
    print("saved", a.out, len(r["frame"]), "frames")
