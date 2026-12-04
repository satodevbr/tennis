"""Classical (no-ML) tennis court detection from a single frame.

Finds white court lines, then searches for the homography that maps the
standard ITF court model onto the image with the best line overlap.
Court model units are meters; origin at the far-left doubles corner,
x across the court (0..10.97), y toward the camera (0..23.77).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

W, L = 10.97, 23.77
SGL = 1.37                       # doubles alley width
NET_Y = L / 2
SVC_FAR, SVC_NEAR = NET_Y - 6.40, NET_Y + 6.40

# (x1, y1, x2, y2) segments of the court model
MODEL_LINES = [
    (0, 0, W, 0),                    # far baseline
    (0, L, W, L),                    # near baseline
    (0, 0, 0, L), (W, 0, W, L),      # doubles sidelines
    (SGL, 0, SGL, L), (W - SGL, 0, W - SGL, L),  # singles sidelines
    (SGL, SVC_FAR, W - SGL, SVC_FAR),            # far service line
    (SGL, SVC_NEAR, W - SGL, SVC_NEAR),          # near service line
    (W / 2, SVC_FAR, W / 2, SVC_NEAR),           # center service line
]
H_LEVELS = [0.0, SVC_FAR, SVC_NEAR, L]
V_LEVELS = [0.0, SGL, W - SGL, W]


@dataclass
class CourtFit:
    H: np.ndarray            # model(m) -> image(px)
    score: float             # fraction of model line samples that hit white
    image_size: tuple[int, int]

    def to_image(self, pts_m: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(pts_m.reshape(-1, 1, 2).astype(np.float64), self.H).reshape(-1, 2)

    def to_court(self, pts_px: np.ndarray) -> np.ndarray:
        Hi = np.linalg.inv(self.H)
        return cv2.perspectiveTransform(pts_px.reshape(-1, 1, 2).astype(np.float64), Hi).reshape(-1, 2)


def _model_samples(step: float = 0.25) -> np.ndarray:
    pts = []
    for x1, y1, x2, y2 in MODEL_LINES:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / step))
        t = np.linspace(0, 1, n)
        pts.append(np.stack([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t], 1))
    return np.concatenate(pts)


SAMPLES = _model_samples()


def line_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask of thin bright (white/cream) structures."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = max(3, (bgr.shape[1] // 160) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    thin = tophat > 25
    whiteish = (hsv[..., 1] < 90) & (hsv[..., 2] > 140)
    m = (thin & whiteish).astype(np.uint8) * 255
    return m


def _hough_lines(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=40,
                           minLineLength=w // 25, maxLineGap=w // 80)
    if segs is None:
        return np.zeros((0, 4))
    return segs.reshape(-1, 4).astype(np.float64)


def _merge_lines(segs: np.ndarray, w: int) -> list[tuple[np.ndarray, float]]:
    """Cluster segments into infinite lines; returns (homog line, support length)."""
    lines = []
    for x1, y1, x2, y2 in segs:
        ang = np.arctan2(y2 - y1, x2 - x1) % np.pi
        nx, ny = -np.sin(ang), np.cos(ang)
        rho = nx * x1 + ny * y1
        lines.append([ang, rho, np.hypot(x2 - x1, y2 - y1), x1, y1, x2, y2])
    lines.sort(key=lambda l: -l[2])
    clusters: list[list] = []
    for l in lines:
        for c in clusters:
            dang = min(abs(l[0] - c[0][0]), np.pi - abs(l[0] - c[0][0]))
            # distance from this segment's endpoints to cluster's line
            a, rho = c[0][0], c[0][1]
            nx, ny = -np.sin(a), np.cos(a)
            d = max(abs(nx * l[3] + ny * l[4] - rho), abs(nx * l[5] + ny * l[6] - rho))
            if dang < np.deg2rad(2.5) and d < w * 0.006:
                c.append(l)
                break
        else:
            clusters.append([l])
    out = []
    for c in clusters:
        pts = np.array([[l[3], l[4]] for l in c] + [[l[5], l[6]] for l in c])
        wts = np.array([l[2] for l in c] * 2)
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        p1 = np.array([x0, y0, 1.0]); p2 = np.array([x0 + vx, y0 + vy, 1.0])
        out.append((np.cross(p1, p2), float(wts.sum() / 2)))
    return out


def _is_horizontal(l: np.ndarray) -> bool:
    a, b, _ = l
    ang = np.degrees(np.arctan2(-a, b)) % 180  # direction angle
    return ang < 20 or ang > 160


_LINE_IDX = np.concatenate([np.full(max(2, int(np.hypot(x2 - x1, y2 - y1) / 0.25)), i)
                            for i, (x1, y1, x2, y2) in enumerate(MODEL_LINES)])


def _score(H: np.ndarray, dist: np.ndarray, shape) -> float:
    """Mean per-line hit ratio over model lines visible in the frame."""
    p = cv2.perspectiveTransform(SAMPLES.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = shape
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if inside.mean() < 0.5:
        return 0.0
    tol = max(2.0, w / 400)
    hits = np.zeros(len(p))
    q = p[inside].astype(int)
    hits[inside] = np.clip(1 - dist[q[:, 1], q[:, 0]] / tol, 0, 1)
    scores = []
    for i in range(len(MODEL_LINES)):
        sel = _LINE_IDX == i
        vis = inside[sel]
        if vis.mean() < 0.3:
            continue
        scores.append(hits[sel][vis].mean())
    return float(np.mean(scores)) * min(1.0, len(scores) / 7)


def camera_consistency(H: np.ndarray, shape) -> tuple[float, float, float] | None:
    """Check that H is a plane->image map of a real pinhole camera
    (square pixels, principal point at the image center).
    Returns (focal_px, |cos angle between plane axes|, axis norm ratio)."""
    h, w = shape
    cx, cy = w / 2, h / 2
    cols = []
    for i in range(2):
        x, y, z = H[:, i]
        cols.append((x - cx * z, y - cy * z, z))
    (x1, y1, z1), (x2, y2, z2) = cols
    cand = []
    den = z1 * z1 - z2 * z2
    if abs(den) > 1e-12:
        cand.append((x2 * x2 + y2 * y2 - x1 * x1 - y1 * y1) / den)
    if abs(z1 * z2) > 1e-12:
        cand.append(-(x1 * x2 + y1 * y2) / (z1 * z2))
    best = None
    for f2 in cand:
        if f2 <= 0:
            continue
        f = np.sqrt(f2)
        a1 = np.array([x1 / f, y1 / f, z1]); a2 = np.array([x2 / f, y2 / f, z2])
        n1, n2 = np.linalg.norm(a1), np.linalg.norm(a2)
        cos = abs(a1 @ a2) / (n1 * n2)
        ratio = max(n1, n2) / min(n1, n2)
        err = cos + (ratio - 1)
        if best is None or err < best[3]:
            best = (f, cos, ratio, err)
    return None if best is None else best[:3]


def _plausible(H: np.ndarray, shape) -> bool:
    h, w = shape
    cam = camera_consistency(H, shape)
    if cam is None:
        return False
    f, cos, ratio = cam
    if not (0.3 * w < f < 1.6 * w) or cos > 0.06 or ratio > 1.1:
        return False
    corners = np.array([[0, 0], [W, 0], [W, L], [0, L]], np.float64)
    hom = (H @ np.c_[corners, np.ones(4)].T).T
    if np.any(hom[:, 2] <= 0) and np.any(hom[:, 2] >= 0):   # crosses the horizon
        return False
    p = hom[:, :2] / hom[:, 2:]
    fl, fr, nr, nl = p
    far_len, near_len = fr[0] - fl[0], nr[0] - nl[0]
    if far_len < 0.12 * w or near_len < far_len:            # not flipped, perspective ok
        return False
    if not (fl[1] < nl[1] - 0.1 * h and fr[1] < nr[1] - 0.1 * h):
        return False
    if not (nl[0] <= fl[0] + 0.02 * w and nr[0] >= fr[0] - 0.02 * w):  # sidelines open toward camera
        return False
    if abs(fl[1] - fr[1]) > 0.15 * h or abs(nl[1] - nr[1]) > 0.25 * h:  # roughly level camera
        return False
    if np.any(p[:, 0] < -0.6 * w) or np.any(p[:, 0] > 1.6 * w) or np.any(p[:, 1] < 0) or np.any(p[:, 1] > 1.6 * h):
        return False
    # the net (court middle) must lie between the baselines in image space
    mid = cv2.perspectiveTransform(np.array([[[W / 2, NET_Y]]]), H)[0, 0]
    return fl[1] < mid[1] < nl[1]


def detect_court(bgr: np.ndarray, work_width: int = 960, max_lines: int = 8) -> CourtFit | None:
    scale = work_width / bgr.shape[1]
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = line_mask(img)
    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
    lines = _merge_lines(_hough_lines(mask), img.shape[1])
    hs = sorted([l for l in lines if _is_horizontal(l[0])], key=lambda t: -t[1])[:max_lines]
    vs = sorted([l for l in lines if not _is_horizontal(l[0])], key=lambda t: -t[1])[:max_lines]
    if len(hs) < 2 or len(vs) < 2:
        return None

    def y_at_center(l):
        a, b, c = l
        return -(a * img.shape[1] / 2 + c) / b

    def x_at_mid(l):
        a, b, c = l
        y = img.shape[0] * 0.6
        return -(b * y + c) / a

    hs = sorted([h for h, _ in hs], key=y_at_center)
    vs = sorted([v for v, _ in vs], key=x_at_mid)

    best = (0.0, None)
    hpairs_m = list(itertools.combinations(H_LEVELS, 2))
    vpairs_m = list(itertools.combinations(V_LEVELS, 2))
    for (h1, h2) in itertools.combinations(hs, 2):
        for (v1, v2) in itertools.combinations(vs, 2):
            img_pts = []
            for h in (h1, h2):
                for v in (v1, v2):
                    p = np.cross(h, v)
                    if abs(p[2]) < 1e-9:
                        break
                    img_pts.append(p[:2] / p[2])
            if len(img_pts) != 4:
                continue
            img_pts = np.array(img_pts)
            for (ya, yb) in hpairs_m:
                for (xa, xb) in vpairs_m:
                    mdl = np.array([[xa, ya], [xb, ya], [xa, yb], [xb, yb]], np.float64)
                    H = cv2.getPerspectiveTransform(mdl.astype(np.float32), img_pts.astype(np.float32))
                    if not _plausible(H, mask.shape):
                        continue
                    s = _score(H, dist, mask.shape)
                    if s > best[0]:
                        best = (s, H)
    if best[1] is None:
        return None
    H = best[1]
    Hr = _refine(H, mask)
    if _plausible(Hr, mask.shape) and _score(Hr, dist, mask.shape) >= best[0] * 0.98:
        H = Hr
    S = np.diag([1 / scale, 1 / scale, 1.0])
    return CourtFit(S @ H, _score(H, dist, mask.shape), (bgr.shape[1], bgr.shape[0]))


def _refine(H: np.ndarray, mask: np.ndarray, iters: int = 3) -> np.ndarray:
    """Snap projected model samples to nearby white pixels and re-fit H."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return H
    white = np.stack([xs, ys], 1).astype(np.float32)
    knn = cv2.flann_Index(white, dict(algorithm=1, trees=4))
    for _ in range(iters):
        p = cv2.perspectiveTransform(SAMPLES.reshape(-1, 1, 2), H).reshape(-1, 2).astype(np.float32)
        idx, d2 = knn.knnSearch(p, 1, params={})
        ok = d2[:, 0] < (mask.shape[1] / 200) ** 2
        if ok.sum() < 20:
            break
        H2, _ = cv2.findHomography(SAMPLES[ok], white[idx[ok, 0]], cv2.RANSAC, 2.0)
        if H2 is None:
            break
        H = H2
    return H


def draw_court(bgr: np.ndarray, fit: CourtFit, color=(0, 0, 255)) -> np.ndarray:
    out = bgr.copy()
    t = max(1, bgr.shape[1] // 640)
    for x1, y1, x2, y2 in MODEL_LINES:
        p = fit.to_image(np.array([[x1, y1], [x2, y2]]))
        cv2.line(out, tuple(p[0].astype(int)), tuple(p[1].astype(int)), color, t, cv2.LINE_AA)
    net = fit.to_image(np.array([[-0.9, NET_Y], [W + 0.9, NET_Y]]))
    cv2.line(out, tuple(net[0].astype(int)), tuple(net[1].astype(int)), (0, 255, 255), t, cv2.LINE_AA)
    return out


def fit_score(bgr: np.ndarray, fit: CourtFit, work_width: int = 960) -> float:
    """How well an existing court fit still matches this frame (camera moved?)."""
    scale = work_width / bgr.shape[1]
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    dist = cv2.distanceTransform(255 - line_mask(img), cv2.DIST_L2, 3)
    S = np.diag([scale, scale, 1.0])
    return _score(S @ fit.H, dist, dist.shape)
