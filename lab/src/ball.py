"""Classical ball candidate detection + trajectory linking (no learned model yet).

Baseline for the PoC: three-frame differencing finds small moving blobs; a
constant-velocity tracker links them into trajectories. A learned
heatmap detector (TrackNet-style) will replace `detect_candidates` once we
have labelled frames from real videos.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Candidate:
    frame: int
    xy: np.ndarray
    area: float
    yellow: float


@dataclass
class BallTrack:
    pts: list[Candidate] = field(default_factory=list)
    misses: int = 0

    def predict(self, frame: int) -> np.ndarray:
        if len(self.pts) == 1:
            return self.pts[-1].xy
        a, b = self.pts[-2], self.pts[-1]
        v = (b.xy - a.xy) / max(1, b.frame - a.frame)
        return b.xy + v * (frame - b.frame)


class BallDetector:
    def __init__(self, width: int, exclude_boxes_fn=None):
        self.width = width
        s = width / 1280
        self.min_area, self.max_area = 2 * s * s, 220 * s * s
        self.exclude_boxes_fn = exclude_boxes_fn

    def detect_candidates(self, frame_idx: int, prev, cur, nxt, exclude_boxes=()) -> list[Candidate]:
        g = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (3, 3), 0) for f in (prev, cur, nxt)]
        d1 = cv2.absdiff(g[1], g[0]); d2 = cv2.absdiff(g[1], g[2])
        m = ((d1 > 18) & (d2 > 18)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        for x1, y1, x2, y2 in exclude_boxes:
            cv2.rectangle(m, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
        hsv = cv2.cvtColor(cur, cv2.COLOR_BGR2HSV)
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if not (self.min_area <= area <= self.max_area) or max(w, h) > 6 * min(w, h) + 4:
                continue
            ys, xs = np.nonzero(lab == i)
            px = hsv[ys, xs]
            yellow = float(np.mean((px[:, 0] > 22) & (px[:, 0] < 50) & (px[:, 1] > 50) & (px[:, 2] > 90)))
            out.append(Candidate(frame_idx, cent[i].copy(), float(area), yellow))
        return out


class BallTracker:
    def __init__(self, width: int, fps: float):
        self.gate = 0.05 * width * (60 / fps)      # max px jump per frame
        self.active: list[BallTrack] = []
        self.done: list[BallTrack] = []
        self.max_miss = int(round(0.15 * fps))

    def update(self, frame: int, cands: list[Candidate]):
        used = set()
        for t in sorted(self.active, key=lambda t: -len(t.pts)):
            p = t.predict(frame)
            best, bd = None, self.gate * (1 + t.misses)
            for j, c in enumerate(cands):
                if j in used:
                    continue
                d = np.linalg.norm(c.xy - p) - 10 * c.yellow
                if d < bd:
                    best, bd = j, d
            if best is None:
                t.misses += 1
            else:
                used.add(best); t.pts.append(cands[best]); t.misses = 0
        still = []
        for t in self.active:
            (still if t.misses <= self.max_miss else self.done).append(t)
        self.active = still
        for j, c in enumerate(cands):
            if j not in used:
                self.active.append(BallTrack([c]))

    def finish(self, min_len: int = 6) -> list[BallTrack]:
        allt = self.done + self.active
        return [t for t in allt if len(t.pts) >= min_len and _moves(t)]


def _moves(t: BallTrack) -> bool:
    xy = np.array([c.xy for c in t.pts])
    return np.linalg.norm(xy[-1] - xy[0]) > 15 or np.ptp(xy, 0).max() > 25
