"""Segment the match into points (serve -> end of rally) by fusing cues."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Rally:
    start: float
    end: float
    hits: list[float]
    serve_side: str | None = None   # "near" | "far" (who served, by posture)

    @property
    def duration(self):
        return self.end - self.start


def segment(hit_times: np.ndarray, ball_active: np.ndarray, fps: float, duration: float,
            serve_events: list[tuple[float, str]], max_gap: float = 3.5,
            pre: float = 2.0, post: float = 2.5) -> list[Rally]:
    """hit_times: audio impacts (s). ball_active: bool per frame where a moving
    ball trajectory exists. serve_events: (time, side) of serve postures."""
    times = list(hit_times)
    # Ball-motion bursts are evidence too (covers videos without usable audio)
    if ball_active is not None and len(ball_active):
        act = _smooth_bool(ball_active, int(fps * 0.3))
        starts = np.flatnonzero(np.diff(np.r_[0, act.astype(int)]) == 1)
        times += list(starts / fps)
    times = np.array(sorted(times))
    if len(times) == 0:
        return []
    groups, cur = [], [times[0]]
    for t in times[1:]:
        if t - cur[-1] <= max_gap:
            cur.append(t)
        else:
            groups.append(cur); cur = [t]
    groups.append(cur)

    rallies = []
    for g in groups:
        hits_in = [t for t in hit_times if g[0] - 0.01 <= t <= g[-1] + 0.01]
        serve = [s for s in serve_events if g[0] - 3.0 <= s[0] <= g[0] + 0.5]
        if len(hits_in) < 2 and not serve and len(g) < 3:
            continue                     # isolated noise (ball bounce, shout, ...)
        start = max(0.0, (serve[0][0] - 0.8) if serve else g[0] - pre)
        end = min(duration, g[-1] + post)
        rallies.append(Rally(start, end, hits_in, serve[0][1] if serve else None))
    # padding may make neighbours overlap: split at the midpoint of the gap
    for a, b in zip(rallies, rallies[1:]):
        if b.start < a.end:
            gap_mid = (a.hits[-1] if a.hits else a.end) / 2 + (b.hits[0] if b.hits else b.start) / 2
            a.end = b.start = gap_mid
    return rallies


def _smooth_bool(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return a.astype(bool)
    c = np.convolve(a.astype(float), np.ones(k) / k, mode="same")
    return c > 0.5
