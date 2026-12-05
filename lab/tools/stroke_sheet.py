"""Contact sheet of detected strokes: one row per stroke at fixed offsets from contact, with pose.
python tools/stroke_sheet.py STROKES.json POSE.npz VIDEO OUT.jpg [--max 12] [--kind forehand]"""
import argparse, json
import cv2, numpy as np
E = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
ap = argparse.ArgumentParser(); ap.add_argument("strokes"); ap.add_argument("pose"); ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--max", type=int, default=12); ap.add_argument("--kind"); ap.add_argument("--offs", default="-0.6,-0.3,0,0.3")
a = ap.parse_args()
S = [s for s in json.load(open(a.strokes))["strokes"] if not a.kind or s["kind"] == a.kind]
if len(S) > a.max: S = [S[i] for i in np.linspace(0, len(S) - 1, a.max).astype(int)]
d = np.load(a.pose); fps = float(d["fps"]); cap = cv2.VideoCapture(a.video)
offs = [float(x) for x in a.offs.split(",")]; rows = []
for s in S:
    row = []
    for o in offs:
        f = int(round((s["t"] + o) * fps)); cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        if not ok: im = np.zeros((int(d["h"]), int(d["w"]), 3), np.uint8)
        i = np.argmin(np.abs(d["frame"] - f)); k = d["kps"][i]
        for p, q in E: cv2.line(im, tuple(k[p].astype(int)), tuple(k[q].astype(int)), (0, 255, 255), 3)
        cv2.circle(im, tuple(k[10].astype(int)), 9, (0, 0, 255), -1); cv2.circle(im, tuple(k[9].astype(int)), 9, (255, 0, 0), -1)
        ok_ = d["conf"][i] > 0.3; p = k[ok_] if ok_.any() else k
        x0, y0 = p.min(0) - 120; x1, y1 = p.max(0) + 120
        x0, y0 = max(0, int(x0)), max(0, int(y0)); crop = im[y0:int(y1), x0:int(x1)]
        crop = cv2.resize(crop, (int(300 * crop.shape[1] / max(1, crop.shape[0])), 300))
        crop = cv2.copyMakeBorder(crop, 0, 0, 0, max(0, 300 - crop.shape[1]), cv2.BORDER_CONSTANT)[:, :300]
        cv2.putText(crop, f"{s['kind'][:4]} {s['t']:.1f} {o:+.1f}", (5, 20), 0, 0.55, (255, 255, 255), 2)
        row.append(crop)
    rows.append(np.hstack(row))
cv2.imwrite(a.out, np.vstack(rows)); print(len(rows), "rows")
