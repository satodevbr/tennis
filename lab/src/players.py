"""Player detection, pose and near/far assignment using court coordinates."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from court import CourtFit, L, NET_Y, W

# COCO-17 keypoint indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


@dataclass
class PlayerObs:
    frame: int
    kps: np.ndarray            # (17, 2) image px
    conf: np.ndarray           # (17,)
    court_xy: np.ndarray       # feet position on court (m)

    @property
    def bbox(self):
        ok = self.conf > 0.3
        p = self.kps[ok] if ok.any() else self.kps
        return np.r_[p.min(0), p.max(0)]


@dataclass
class PlayerTrack:
    side: str                  # "near" | "far" (side of the net at the time)
    obs: list[PlayerObs] = field(default_factory=list)


class PoseEstimator:
    def __init__(self, mode: str = "balanced"):
        from rtmlib import Body
        self.body = Body(mode=mode, backend="onnxruntime", device="cpu")

    def __call__(self, bgr):
        return self.body(bgr)


def feet_point(kps: np.ndarray, conf: np.ndarray) -> np.ndarray:
    ank = [i for i in (L_AN, R_AN) if conf[i] > 0.3]
    if ank:
        return kps[ank].mean(0)
    ok = conf > 0.3
    p = kps[ok] if ok.any() else kps
    return np.array([p[:, 0].mean(), p[:, 1].max()])


def assign_players(frame_idx: int, kps_all, conf_all, court: CourtFit,
                   margin_x: float = 4.0, margin_y: float = 6.0) -> dict[str, PlayerObs]:
    """Keep at most one person per half of the court (the most confident one
    standing inside the playing area + margin). Filters people on other courts,
    benches, the practice wall, etc."""
    best: dict[str, tuple[float, PlayerObs]] = {}
    for kps, conf in zip(kps_all, conf_all):
        foot = feet_point(kps, conf)
        cx, cy = court.to_court(foot[None])[0]
        if not (-margin_x < cx < W + margin_x and -margin_y < cy < L + margin_y):
            continue
        side = "far" if cy < NET_Y else "near"
        score = float(conf.mean())
        if side not in best or score > best[side][0]:
            best[side] = (score, PlayerObs(frame_idx, kps, conf, np.array([cx, cy])))
    return {k: v[1] for k, v in best.items()}


def wrist_above_head(o: PlayerObs) -> bool:
    """Serve / overhead toss posture: a wrist clearly above the nose."""
    c = o.conf
    if c[NOSE] < 0.3:
        return False
    head_y = o.kps[NOSE, 1]
    body_h = max(1.0, o.bbox[3] - o.bbox[1])
    return any(c[w] > 0.3 and o.kps[w, 1] < head_y - 0.08 * body_h for w in (L_WR, R_WR))
