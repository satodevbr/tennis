"""Two-player pose track for a match filmed from behind the baseline (fixed camera).

Uses per-segment court homographies (court_track.py). People are detected every few frames;
on each side of the net the player is the person whose feet are inside the court area
(+margin) — this filters umpires, line judges, ball kids and people on other courts.
Pose runs only on the two players, and boxes are carried frame to frame from keypoints.

Writes OUT_near.npz / OUT_far.npz in the same format as pose_track.py, plus court_xy
(feet on court, metres) and seg (court segment index).

python src/match_track.py VIDEO COURT.json OUT_PREFIX [--fps 15] [--start S] [--dur D]
"""
from __future__ import annotations

import argparse, json, os, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from court import L, NET_Y, W  # noqa: E402
from pose_track import kps_box  # noqa: E402

AN = (15, 16)
MIN_SCORE = 0.7


def to_court(H, pts):
    Hi = np.linalg.inv(H)
    p = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), Hi)
    return p.reshape(-1, 2)


def feet(k, c):
    ok = [i for i in AN if c[i] > 0.3]
    if ok:
        return k[ok].mean(0)
    return np.array([k[:, 0].mean(), k[:, 1].max()])


def pick(boxes, H, side, prev):
    """Best person on one side: feet inside court + margin, nearest to previous position."""
    best, bs = None, -1e9
    for b in boxes:
        fx, fy = (b[0] + b[2]) / 2, b[3]
        cx, cy = to_court(H, [[fx, fy]])[0]
        if not (-3.5 < cx < W + 3.5):
            continue
        if side == "near" and not (NET_Y + 0.5 < cy < L + 7.0):
            continue
        if side == "far" and not (-7.0 < cy < NET_Y - 0.5):
            continue
        s = (b[3] - b[1])                                   # prefer the bigger (closer to camera)
        s -= 3.0 * abs(cx - W / 2)                          # players stay near the court centre-line
        if prev is not None:
            s -= 0.5 * np.hypot(cx - prev[0], cy - prev[1]) * (b[3] - b[1])
        if s > bs:
            best, bs = b, s
    return best


def track(video, court_json, fps_out=15.0, start=0.0, dur=None, det_every=6, log=True):
    from rtmlib import Body
    body = Body(mode="balanced", backend="onnxruntime", device="cpu")
    det, pose = body.det_model, body.pose_model
    segs = json.load(open(court_json))["segments"]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    Wd, Hd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / fps_out)))
    f0 = int(start * fps); f1 = n if dur is None else min(n, int((start + dur) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = {s: dict(frame=[], kps=[], conf=[], court_xy=[], seg=[]) for s in ("near", "far")}
    box = {"near": None, "far": None}; last_xy = {"near": None, "far": None}
    since = det_every; cur_seg = -1
    for f in range(f0, f1):
        if (f - f0) % step:
            if not cap.grab():
                break
            continue
        ok, im = cap.read()
        if not ok:
            break
        t = f / fps
        si = next((i for i, s in enumerate(segs) if s["t0"] <= t < s["t1"]), None)
        if si is None or segs[si]["H"] is None or (segs[si]["score"] or 0) < MIN_SCORE:
            box = {"near": None, "far": None}; continue
        if si != cur_seg:                                   # new camera: forget tracks
            box = {"near": None, "far": None}; last_xy = {"near": None, "far": None}
            since = det_every; cur_seg = si
        H = np.array(segs[si]["H"])
        if since >= det_every or box["near"] is None or box["far"] is None:
            boxes = det(im)
            for side in ("near", "far"):
                b = pick(boxes, H, side, last_xy[side])
                if b is not None:
                    box[side] = np.asarray(b, np.float32)
            since = 0
        since += 1
        for side in ("near", "far"):
            if box[side] is None:
                continue
            k, s = pose(im, bboxes=[box[side]])
            k, s = k[0], s[0]
            c = np.clip(s / 10.0, 0, 1) if s.max() > 1.5 else s
            xy = to_court(H, [feet(k, c)])[0]
            o = out[side]
            o["frame"].append(f); o["kps"].append(k); o["conf"].append(c); o["court_xy"].append(xy); o["seg"].append(si)
            last_xy[side] = xy
            nb = kps_box(k, c, Wd, Hd)
            if nb is None or c.mean() < 0.3:
                box[side] = None
            else:
                box[side] = nb
        if log and len(out["near"]["frame"]) % 1000 == 0 and out["near"]["frame"]:
            print(f"{video}: t={t:.0f}s near {len(out['near']['frame'])} far {len(out['far']['frame'])}", flush=True)
    res = {}
    for side, o in out.items():
        res[side] = dict(frame=np.array(o["frame"]), kps=np.array(o["kps"], np.float32),
                         conf=np.array(o["conf"], np.float32), court_xy=np.array(o["court_xy"], np.float32),
                         seg=np.array(o["seg"]), fps=fps, w=Wd, h=Hd)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("court"); ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=15); ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--dur", type=float)
    a = ap.parse_args()
    r = track(a.video, a.court, a.fps, a.start, a.dur)
    for side, d in r.items():
        np.savez_compressed(f"{a.out}_{side}.npz", **d)
        print(side, len(d["frame"]), "frames")
