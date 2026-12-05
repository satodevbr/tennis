"""Stroke segmentation and body-relative technique metrics from a single-subject pose track.

Everything is measured in the player's own body frame (torso lengths, joint angles, seconds),
so it does not depend on camera distance, zoom or panning. That lets the same numbers be
compared between a pro filmed from the stands and an amateur filmed with a phone.

python src/technique.py POSE.npz VIDEO OUT_DIR      # strokes.json + summary
python src/technique.py --profile OUT.json DIR1 DIR2 ...   # merge into a reference profile
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, os.path.dirname(__file__))
from audio import detect_hits, load_audio  # noqa: E402

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16


# ---------------------------------------------------------------- signal prep
def clean(d, max_gap=8):
    """Fill low-confidence points (linear, short gaps only) and smooth. Returns t, k, c, valid."""
    f, k, c = d["frame"], d["kps"].astype(np.float64).copy(), d["conf"]
    fps = float(d["fps"])
    t = f / fps
    good = c > 0.3
    for j in range(17):
        g = good[:, j]
        if g.sum() < 2:
            continue
        for ax in range(2):
            k[:, j, ax] = np.interp(t, t[g], k[g, j, ax])
        # mark long gaps invalid
        idx = np.flatnonzero(g)
        gaps = np.diff(idx)
        for a, b in zip(idx[:-1][gaps > max_gap], idx[1:][gaps > max_gap]):
            good[a + 1:b, j] = False
    # split smoothing at time discontinuities (camera cuts / tracker restarts)
    brk = np.flatnonzero(np.diff(f) > 3 * np.median(np.diff(f))) + 1
    for s, e in zip(np.r_[0, brk], np.r_[brk, len(f)]):
        if e - s >= 7:
            k[s:e] = savgol_filter(k[s:e], 7, 2, axis=0)
    return t, k, c, good


def torso_len(k):
    sh = (k[:, L_SH] + k[:, R_SH]) / 2; hp = (k[:, L_HIP] + k[:, R_HIP]) / 2
    L = np.linalg.norm(sh - hp, axis=1)
    # robust running median over ~1 s so a bent trunk does not change the unit
    from scipy.ndimage import median_filter
    return np.maximum(median_filter(L, size=31, mode="nearest"), 1.0)


def angle(a, b, c):
    """Angle ABC in degrees, per frame."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


class Body:
    """Derived per-frame signals in body units."""

    def __init__(self, t, k, good):
        self.t, self.k, self.good = t, k, good
        self.T = torso_len(k)
        self.hip = (k[:, L_HIP] + k[:, R_HIP]) / 2
        self.sh = (k[:, L_SH] + k[:, R_SH]) / 2
        ax = k[:, R_HIP] - k[:, L_HIP]
        self.hip_axis = ax / (np.linalg.norm(ax, axis=1, keepdims=True) + 1e-9)
        dt = np.gradient(t)
        self.dt = np.where(dt > 0, dt, np.median(dt))

    def rel(self, j):
        """Joint position relative to hip centre, in torso units (x right, y UP)."""
        p = (self.k[:, j] - self.hip) / self.T[:, None]
        return np.c_[p[:, 0], -p[:, 1]]

    def speed(self, j):
        """Joint speed relative to the hips (removes camera pan and running), torso/s."""
        p = self.rel(j)
        v = np.gradient(p, axis=0) / self.dt[:, None]
        return np.linalg.norm(v, axis=1)

    def lateral(self, j):
        """Signed distance along the hip axis (toward the player's RIGHT is +), torso units."""
        d = (self.k[:, j] - self.hip) / self.T[:, None]
        return (d * self.hip_axis).sum(1)

    def lateral_ref(self, j, t0, a=-1.5, b=1.0):
        """Like lateral(), but along a hip axis fixed for the whole stroke (median over the
        window), so the trunk rotating during the swing does not flip the sign."""
        i = win(self.t, t0, a, b)
        ax = np.median(self.hip_axis[i], 0); ax /= np.linalg.norm(ax) + 1e-9
        d = (self.k[:, j] - self.hip) / self.T[:, None]
        return d @ ax

    def knee(self):
        return np.minimum(angle(self.k[:, L_HIP], self.k[:, L_KN], self.k[:, L_AN]),
                          angle(self.k[:, R_HIP], self.k[:, R_KN], self.k[:, R_AN]))

    def elbow(self, side):
        s, e, w = (R_SH, R_EL, R_WR) if side == "R" else (L_SH, L_EL, L_WR)
        return angle(self.k[:, s], self.k[:, e], self.k[:, w])

    def shoulder_width(self):
        return np.linalg.norm(self.k[:, R_SH] - self.k[:, L_SH], axis=1) / self.T

    def hip_width(self):
        return np.linalg.norm(self.k[:, R_HIP] - self.k[:, L_HIP], axis=1) / self.T

    def stance(self):
        return np.linalg.norm(self.k[:, R_AN] - self.k[:, L_AN], axis=1) / self.T


def win(t, t0, a, b):
    return np.flatnonzero((t >= t0 + a) & (t <= t0 + b))


# ---------------------------------------------------------------- strokes
def handedness(B):
    r, l = B.speed(R_WR), B.speed(L_WR)
    return "R" if np.percentile(r, 98) >= np.percentile(l, 98) else "L"


def av_offset(B, hits, hand, span=0.6):
    """Audio/video offset (s) to ADD to audio times: maximises racket-wrist speed at the hits.
    Re-encoded web videos often carry a constant A/V lag of a few hundred ms."""
    wr = R_WR if hand == "R" else L_WR
    v = B.speed(wr)
    offs = np.arange(-span, span + 1e-9, 1 / 60)
    sc = [np.mean(np.interp(hits + o, B.t, v)) for o in offs]
    return float(offs[int(np.argmax(sc))])


def find_strokes(B, hits, hand, min_peak=6.0):
    """Player's own strokes: audio impacts that coincide with a racket-wrist speed peak.
    Falls back to pure wrist-speed peaks where the sound was missed."""
    wr = R_WR if hand == "R" else L_WR
    v = B.speed(wr); t = B.t
    out = []
    for h in hits:
        i = win(t, h, -0.15, 0.10)
        if len(i) < 3 or not B.good[i, wr].mean() > 0.6:
            continue
        j = i[np.argmax(v[i])]
        if v[j] >= min_peak:
            # contact = audio time (already offset-corrected), nudged to the wrist-speed peak
            tc = h
            out.append(dict(t=float(tc), src="audio", peak=float(v[j])))
    # wrist peaks not explained by audio (e.g. weak/missing sound)
    from scipy.signal import find_peaks
    pk, _ = find_peaks(v, height=min_peak * 1.6, distance=max(1, int(0.8 / np.median(B.dt))))
    have = np.array([s["t"] for s in out])
    for p in pk:
        if len(have) and np.abs(have - t[p]).min() < 0.5:
            continue
        if B.good[p, wr]:
            out.append(dict(t=float(t[p]), src="wrist", peak=float(v[p])))
    out.sort(key=lambda s: s["t"])
    # one stroke per 0.6 s
    res = []
    for s in out:
        if res and s["t"] - res[-1]["t"] < 0.6:
            if s["peak"] > res[-1]["peak"] and s["src"] == res[-1]["src"]:
                res[-1] = s
            continue
        res.append(s)
    return res


def classify(B, s, hand):
    t0 = s["t"]; wr = R_WR if hand == "R" else L_WR
    sign = 1 if hand == "R" else -1
    ic = win(B.t, t0, -0.04, 0.04)
    if not len(ic):
        return None
    nose_up = B.rel(NOSE)[ic, 1].mean(); wr_up = B.rel(wr)[ic, 1].max()
    if wr_up > nose_up + 0.15:
        # serve vs overhead smash: serve starts from a stance with little hip motion
        ip = win(B.t, t0, -1.2, -0.3)
        move = np.ptp(B.hip[ip, 0]) / np.median(B.T[ip]) if len(ip) else 0
        return "serve" if move < 0.8 else "overhead"
    ib = win(B.t, t0, -0.3, -0.05)        # forward swing, just before contact
    lat = sign * B.lateral_ref(wr, t0)[ib]
    if not len(lat):
        return None
    m = np.median(lat)
    if abs(m) < 0.25:
        return None
    return "forehand" if m > 0 else "backhand"


def metrics(B, s, kind, hand):
    t0, t = s["t"], B.t
    wr = R_WR if hand == "R" else L_WR
    el_side = hand
    sign = 1 if hand == "R" else -1
    ic = win(t, t0, -0.02, 0.02)
    if not len(ic):
        ic = np.array([np.argmin(np.abs(t - t0))])
    c = ic[len(ic) // 2]
    m = dict(t=round(t0, 3), kind=kind, src=s["src"])
    rel = B.rel(wr)
    m["contact_height"] = rel[c, 1]                         # torso units above hip centre
    LR = sign * B.lateral_ref(wr, t0)
    m["contact_lateral"] = LR[c]          # + = racket side
    m["elbow_at_contact"] = B.elbow(el_side)[c]
    m["swing_speed"] = s["peak"]                            # racket wrist, torso/s
    m["stance_at_contact"] = B.stance()[c]
    pre = win(t, t0, -0.6, 0.0)
    knee = B.knee()
    m["knee_min_prep"] = knee[pre].min() if len(pre) else np.nan
    m["knee_at_contact"] = knee[c]
    m["knee_extension"] = knee[c] - m["knee_min_prep"]      # leg drive into the ball
    # shoulder turn via foreshortening: shoulder line looks shortest when side-on
    sw = B.shoulder_width(); hw = B.hip_width()
    around = win(t, t0, -1.0, 0.5)
    ref_w = np.percentile(sw[around], 90) if len(around) else np.nan
    if len(pre):
        m["shoulder_turn"] = 1 - sw[pre].min() / ref_w
        tmin = t[pre][np.argmin(sw[pre])]
        m["turn_lead"] = t0 - tmin                          # s between full turn and contact
        ref_h = np.percentile(hw[around], 90)
        m["hip_turn"] = 1 - hw[pre].min() / max(ref_h, 1e-6)
        m["separation"] = m["shoulder_turn"] - m["hip_turn"]
    # unit turn start: first moment (going back from contact) the shoulder line is 30% shorter
    iu = win(t, t0, -1.5, 0.0)
    if len(iu) and ref_w == ref_w:
        turned = sw[iu] < 0.7 * ref_w
        if turned.any():
            j = np.flatnonzero(turned)
            # start of the last contiguous turned run before contact
            runs = np.split(j, np.flatnonzero(np.diff(j) > 1) + 1)
            m["unit_turn_lead"] = t0 - t[iu][runs[-1][0]]   # preparation time
    if kind in ("forehand", "backhand"):
        m["wrist_lateral_prep"] = float(np.median(LR[win(t, t0, -0.3, -0.05)]))
    if kind in ("serve", "overhead"):
        nose = B.rel(NOSE)
        m["contact_above_head"] = rel[c, 1] - nose[c, 1]
        other = L_WR if hand == "R" else R_WR
        it = win(t, t0, -1.5, -0.2)
        if len(it):
            m["toss_arm_height"] = (B.rel(other)[it, 1] - nose[it, 1]).max()
            kk = knee[it]; m["trophy_knee"] = kk.min()
            m["trophy_lead"] = t0 - t[it][np.argmin(kk)]
    # follow-through: where the racket hand ends up 0.35 s after contact
    ia = win(t, t0, 0.25, 0.45)
    if len(ia):
        m["finish_height"] = rel[ia, 1].max()
        m["finish_lateral"] = LR[ia].mean()
    # split step: both ankles leave the ground together shortly before the stroke
    m.update(split_step(B, t0))
    m["quality"] = float(B.good[win(t, t0, -0.6, 0.4)].mean()) if len(win(t, t0, -0.6, 0.4)) else 0.0
    return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def split_step(B, t0, lo=-1.6, hi=-0.35):
    i = win(B.t, t0, lo, hi)
    if len(i) < 8:
        return {}
    # absolute image height of the feet (hip-relative would confuse knee bend with a jump);
    # valid with a fixed camera, which is the app's setting
    la = -B.k[i, L_AN, 1] / B.T[i]; ra = -B.k[i, R_AN, 1] / B.T[i]
    base = np.minimum(np.percentile(la, 20), np.percentile(ra, 20))
    both = np.minimum(la, ra) - base                       # both feet up at once
    j = int(np.argmax(both))
    h = both[j]
    return dict(split_height=float(h), split_lead=float(t0 - B.t[i][j]), split_step=bool(h > 0.12))


def same_subject(B, t0, a=-1.0, b=0.5):
    """Reject windows where the tracker jumped to another person: raw torso length or
    hip position changing abruptly between consecutive frames."""
    i = win(B.t, t0, a, b)
    if len(i) < 5:
        return False
    sh = (B.k[i, L_SH] + B.k[i, R_SH]) / 2; hp = B.hip[i]
    L = np.linalg.norm(sh - hp, axis=1)
    if L.max() / max(L.min(), 1) > 1.6:
        return False
    jump = np.linalg.norm(np.diff(hp, axis=0), axis=1) / np.median(L)
    return bool(jump.max() < 0.6)


# ---------------------------------------------------------------- driver
def analyse(pose_npz, video, out_dir):
    d = dict(np.load(pose_npz))
    t, k, c, good = clean(d)
    B = Body(t, k, good)
    hand = handedness(B)
    x = load_audio(video)
    hits = detect_hits(x, k=8)[0] if x is not None else np.zeros(0)
    hits = hits[(hits > t[0]) & (hits < t[-1])]
    off = av_offset(B, hits, hand) if len(hits) > 5 else 0.0
    hits = hits + off
    strokes = []
    for s in find_strokes(B, hits, hand):
        kind = classify(B, s, hand)
        if kind is None:
            continue
        m = metrics(B, s, kind, hand)
        if m["quality"] < 0.7 or not same_subject(B, s["t"]):
            continue
        strokes.append(m)
    os.makedirs(out_dir, exist_ok=True)
    res = dict(video=os.path.basename(video), hand=hand, av_offset=round(off, 3), n=len(strokes),
               counts={kk: sum(s["kind"] == kk for s in strokes) for kk in ("serve", "forehand", "backhand", "overhead")},
               strokes=strokes)
    json.dump(res, open(os.path.join(out_dir, "strokes.json"), "w"), indent=1)
    return res


def profile(dirs):
    """Reference profile: per stroke type, robust stats (median and IQR) of every metric."""
    by = {}
    for dd in dirs:
        r = json.load(open(os.path.join(dd, "strokes.json")))
        for s in r["strokes"]:
            by.setdefault(s["kind"], []).append(s)
    prof = {}
    for kind, ss in by.items():
        keys = [k for k in ss[0] if isinstance(ss[0][k], (int, float)) and not isinstance(ss[0][k], bool) and k != "t"]
        keys = sorted({k for s in ss for k in s if isinstance(s[k], (int, float)) and not isinstance(s[k], bool)} - {"t"})
        st = {}
        for key in keys:
            v = np.array([s[key] for s in ss if key in s and s[key] == s[key]], float)
            if len(v) < 5:
                continue
            p25, p50, p75 = np.percentile(v, [25, 50, 75])
            st[key] = dict(median=round(p50, 3), p25=round(p25, 3), p75=round(p75, 3), n=int(len(v)))
        sp = [s["split_step"] for s in ss if "split_step" in s]
        if sp:
            st["split_step_rate"] = round(float(np.mean(sp)), 3)
        prof[kind] = dict(n=len(ss), metrics=st)
    return prof


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("args", nargs="+"); ap.add_argument("--profile")
    a = ap.parse_args()
    if a.profile:
        p = profile(a.args)
        json.dump(p, open(a.profile, "w"), indent=1)
        print(json.dumps({k: v["n"] for k, v in p.items()}))
    else:
        r = analyse(*a.args)
        print(r["hand"], r["n"], r["counts"])
