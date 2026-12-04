"""Player movement on court: denoised trajectory, distance, speed, zones.

Feet positions from pose are noisy, and the noise in meters grows with the
distance to the camera (a 1 px jitter on the far player can be ~0.3 m).
We split the track at gaps, reject outliers with a rolling median and then
low-pass it before measuring distance.
"""
from __future__ import annotations

import numpy as np

from court import L, NET_Y, W

MAX_SPEED = 9.0          # m/s, faster than any amateur sprint -> noise / id switch


def _rolling(a: np.ndarray, k: int, fn) -> np.ndarray:
    if k <= 1 or len(a) < 3:
        return a.copy()
    h = k // 2
    pad = np.pad(a, ((h, h), (0, 0)), mode="edge")
    return np.stack([fn(pad[i:i + k], axis=0) for i in range(len(a))])


def smooth_track(frames: np.ndarray, xy: np.ndarray, fps: float,
                 gap_s: float = 0.5, median_s: float = 0.5, mean_s: float = 0.4):
    """Returns list of (frames, xy_smoothed) continuous segments."""
    if len(frames) == 0:
        return []
    dt = np.median(np.diff(frames)) / fps if len(frames) > 1 else 1 / fps
    cuts = np.flatnonzero(np.diff(frames) / fps > gap_s) + 1
    segs = []
    for f, p in zip(np.split(frames, cuts), np.split(xy, cuts)):
        if len(f) < 3:
            continue
        km = max(1, int(round(median_s / dt)) | 1)
        med = _rolling(p, km, np.median)
        # outliers: far from the rolling median -> replace by the median
        err = np.linalg.norm(p - med, axis=1)
        thr = max(0.5, 3 * np.median(err) + 1e-6)
        q = np.where((err > thr)[:, None], med, p)
        ka = max(1, int(round(mean_s / dt)) | 1)
        segs.append((f, _rolling(q, ka, np.mean)))
    return segs


def movement_stats(frames: np.ndarray, xy: np.ndarray, fps: float, in_play_mask=None) -> dict:
    segs = smooth_track(frames, xy, fps)
    dist = dist_play = 0.0
    speeds = []
    all_xy = []
    for f, p in segs:
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        dt = np.diff(f) / fps
        v = d / np.maximum(dt, 1e-6)
        d = np.where(v > MAX_SPEED, 0, d)
        dist += d.sum()
        if in_play_mask is not None:
            dist_play += d[in_play_mask(f[1:])].sum()
        speeds.extend(v[v <= MAX_SPEED].tolist())
        all_xy.append(p)
    if not all_xy:
        return {}
    P = np.concatenate(all_xy)
    far = P[:, 1].mean() < NET_Y
    # depth relative to own baseline (m): 0 = on baseline, + = inside court
    depth = P[:, 1] if far else L - P[:, 1]
    return dict(
        samples=int(len(P)),
        distance_m=round(float(dist), 1),
        distance_m_in_play=round(float(dist_play), 1) if in_play_mask is not None else None,
        speed_p90_ms=round(float(np.percentile(speeds, 90)), 2) if speeds else None,
        speed_max_ms=round(float(np.max(speeds)), 2) if speeds else None,
        mean_xy=P.mean(0).round(2).tolist(),
        lateral_range_m=round(float(np.percentile(P[:, 0], 95) - np.percentile(P[:, 0], 5)), 2),
        zone_share=dict(
            behind_baseline=round(float(np.mean(depth < 0)), 3),
            baseline_to_service=round(float(np.mean((depth >= 0) & (depth < L / 2 - 6.40))), 3),
            near_net=round(float(np.mean(depth >= L / 2 - 6.40)), 3),
        ),
        heatmap=heatmap(P),
    )


def heatmap(P: np.ndarray, cell: float = 1.0) -> dict:
    """Occupancy grid over the court + 5 m margin around, row-major, normalized."""
    x0, x1, y0, y1 = -5.0, W + 5.0, -6.0, L + 6.0
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    H, _, _ = np.histogram2d(P[:, 1], P[:, 0], bins=[ny, nx], range=[[y0, y1], [x0, x1]])
    H = H / max(1, H.sum())
    return dict(origin=[x0, y0], cell=cell, shape=[ny, nx], values=H.round(4).tolist())
