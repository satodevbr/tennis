"""Run BallNet over a video segment.

python ballnet/infer.py MODEL.pt VIDEO --start 200 --dur 60 --out out/ball_seg [--video-out]
Writes detections.json: per frame [frame, x, y, conf] in full-resolution pixels
(conf < thr -> no ball), and optionally an overlay video with the trail.
"""
import argparse, json, os, subprocess, sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from model import BallNet  # noqa: E402


def probe(path):
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,avg_frame_rate", "-of", "json", path],
                                  capture_output=True, text=True).stdout)["streams"][0]
    a, b = map(int, j["avg_frame_rate"].split("/"))
    return j["width"], j["height"], a / b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=60)
    ap.add_argument("--out", default="out/ball_seg"); ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--h", type=int, default=400); ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--crop-top", type=float, default=0.25); ap.add_argument("--video-out", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    m = BallNet(); m.load_state_dict(torch.load(a.model, map_location="cpu")); m.eval()
    W0, H0, fps = probe(a.video)
    ct = a.crop_top
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{a.start:.3f}", "-i", a.video, "-t", str(a.dur),
           "-vf", f"crop=iw:ih*{1 - ct}:0:ih*{ct},scale={a.w}:{a.h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 7)
    n = a.w * a.h * 3
    buf, dets, trail = [], [], []
    vw = None
    f0 = int(round(a.start * fps)); k = 0
    sx, sy = W0 / a.w, H0 * (1 - ct) / a.h
    while True:
        raw = p.stdout.read(n)
        if len(raw) < n:
            break
        fr = np.frombuffer(raw, np.uint8).reshape(a.h, a.w, 3)
        buf.append(fr)
        if len(buf) > 3:
            buf.pop(0)
        if len(buf) == 3:
            x = torch.from_numpy(np.stack(buf).astype(np.float32).transpose(0, 3, 1, 2).reshape(1, -1, a.h, a.w) / 255)
            with torch.no_grad():
                hm = torch.sigmoid(m(x))[0, 0].numpy()
            c = float(hm.max()); yy, xx = np.unravel_index(hm.argmax(), hm.shape)
            dets.append([f0 + k, round(xx * sx, 1), round(yy * sy + H0 * ct, 1), round(c, 3)])
            if a.video_out:
                vis = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
                trail.append((xx, yy) if c >= a.thr else None); trail = trail[-12:]
                for pt in trail:
                    if pt:
                        cv2.circle(vis, pt, 4, (0, 255, 255), 1)
                cv2.putText(vis, f"{(f0 + k) / fps:7.2f}s conf {c:.2f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if vw is None:
                    vw = cv2.VideoWriter(os.path.join(a.out, "ball.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (a.w, a.h))
                vw.write(vis)
        k += 1
    if vw:
        vw.release()
    json.dump(dict(fps=fps, thr=a.thr, detections=dets), open(os.path.join(a.out, "detections.json"), "w"))
    conf = np.array([d[3] for d in dets])
    print(f"frames {len(dets)}  with ball (conf>={a.thr}) {np.mean(conf >= a.thr):.1%}")


if __name__ == "__main__":
    main()
