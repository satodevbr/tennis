"""Court homography per fixed-camera segment of a video.

Single-frame detection sometimes locks onto the wrong white structure (a scoreboard, a
wall stripe) or is shifted when a player hides a line. With a fixed camera, the right fit
is the one that matches *every* frame of the segment, so:
  1. sample a frame every `step` s; split into segments at scene cuts / camera moves;
  2. run detect_court on up to `cand` frames per segment -> candidate homographies;
  3. keep the candidate with the best median line overlap over all frames of the segment.

python src/court_track.py VIDEO OUT.json [--step 2] [--sheet OUT.jpg]
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from court import CourtFit, _score, detect_court, draw_court, line_mask  # noqa: E402

WORK = 960


def sample_frames(video, step):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    every = max(1, int(round(step * fps)))
    out = []
    for f in range(0, n, every):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            break
        s = WORK / im.shape[1]
        out.append((f / fps, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)))
    return out, fps, s


def segments(frames, thr=18.0, min_len=3):
    """Split where the static background changes (cut or camera move)."""
    th = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32) for _, im in frames]
    cuts = [0]
    for i in range(1, len(th)):
        # median-of-abs-diff ignores moving players; a cut changes most pixels
        if np.median(np.abs(th[i] - th[i - 1])) > thr / 2 or np.mean(np.abs(th[i] - th[i - 1])) > thr:
            cuts.append(i)
    cuts.append(len(th))
    segs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    # merge tiny pieces (flashes, dissolves) into neighbours
    out = []
    for a, b in segs:
        if out and b - a < min_len:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def track(video, step=2.0, cand=10):
    frames, fps, s = sample_frames(video, step)
    dists = [cv2.distanceTransform(255 - line_mask(im), cv2.DIST_L2, 3) for _, im in frames]
    res = []
    segs = segments(frames)
    # candidate pool from every segment: the same camera often appears in several segments
    # (cuts to graphics, replays), and one of them may have a clean view of all lines
    cands = []
    for a, b in segs:
        idx = list(range(a, b))
        for i in [idx[int(i)] for i in np.linspace(0, len(idx) - 1, min(cand, len(idx)))]:
            f = detect_court(frames[i][1], work_width=WORK)
            if f is not None:
                cands.append(f.H)          # already in WORK px (frame was resized to WORK)
    for a, b in segs:
        idx = list(range(a, b))
        if len(idx) > 60:                  # scoring subsample for long segments
            idx = [idx[int(i)] for i in np.linspace(0, len(idx) - 1, 60)]
        best, bestH = -1.0, None
        for H in cands:
            sc = np.median([_score(H, dists[i], dists[i].shape) for i in idx])
            if sc > best:
                best, bestH = sc, H
        S = np.diag([1 / s, 1 / s, 1.0])
        res.append(dict(t0=frames[a][0], t1=frames[b - 1][0] + step, n_frames=b - a,
                        score=round(float(best), 3) if bestH is not None else None,
                        H=(S @ bestH).tolist() if bestH is not None else None))
    return res, frames, s


def fit_at(segs, t, size):
    for sg in segs:
        if sg["t0"] <= t < sg["t1"] and sg["H"] is not None:
            return CourtFit(np.array(sg["H"]), sg["score"], size)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out"); ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--sheet")
    a = ap.parse_args()
    segs, frames, s = track(a.video, a.step)
    json.dump(dict(video=os.path.basename(a.video), segments=segs), open(a.out, "w"), indent=1)
    for sg in segs:
        print(f"{sg['t0']:7.1f}-{sg['t1']:7.1f}s  frames {sg['n_frames']:3d}  score {sg['score']}")
    if a.sheet:
        tiles = []
        for sg in segs:
            if sg["n_frames"] < 3:
                continue
            i = min(range(len(frames)), key=lambda j: abs(frames[j][0] - (sg["t0"] + sg["t1"]) / 2))
            im = frames[i][1]
            if sg["H"] is not None:
                S = np.diag([s, s, 1.0])
                im = draw_court(im, CourtFit(S @ np.array(sg["H"]), sg["score"], im.shape[1::-1]))
            cv2.putText(im, f"{sg['t0']:.0f}s {sg['score']}", (10, 30), 0, 1, (255, 255, 255), 2)
            tiles.append(cv2.resize(im, (480, 270)))
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(a.sheet, np.vstack(rows))
