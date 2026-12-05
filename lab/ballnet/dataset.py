"""Build training samples from labelled frames.

Labels come from the labelling page (db collection "labels"), exported as
labels.json: {frame_id: {state, x, y, video, frame}} with x, y normalized to
the labelling crop (lower 1-crop_top of the frame). For each labelled frame we
extract frames f-2..f (the model sees the ball's motion) at the model input
size and save one .npz per sample.

python ballnet/dataset.py labels.json manifest.json VIDEO_DIR OUT_DIR [--h 400 --w 960]
"""
import argparse, json, os, subprocess
import numpy as np


def grab(video, f0, n, fps, crop_top, w, h):
    t = f0 / fps
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", video, "-frames:v", str(n),
           "-vf", f"crop=iw:ih*{1 - crop_top}:0:ih*{crop_top},scale={w}:{h}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    a = np.frombuffer(raw, np.uint8)
    if a.size != n * h * w * 3:
        return None
    return a.reshape(n, h, w, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels"); ap.add_argument("manifest"); ap.add_argument("video_dir"); ap.add_argument("out")
    ap.add_argument("--h", type=int, default=400); ap.add_argument("--w", type=int, default=960)
    a = ap.parse_args()
    labels = json.load(open(a.labels)); man = json.load(open(a.manifest))
    a.h = man.get("model_h", a.h)          # full-frame batches use a taller input (e.g. 544)
    os.makedirs(a.out, exist_ok=True)
    kept = 0
    for fid, l in labels.items():
        if l["state"] == "unsure":
            continue
        v = man["videos"][l["video"]]
        frames = grab(os.path.join(a.video_dir, l["video"]), l["frame"] - 2, 3, v["fps"],
                      man["crop_top_frac"], a.w, a.h)
        if frames is None:
            continue
        xy = np.array([l["x"] * a.w, l["y"] * a.h], np.float32) if l["state"] == "ball" else np.array([-1, -1], np.float32)
        np.savez_compressed(os.path.join(a.out, fid + ".npz"), frames=frames, xy=xy)
        kept += 1
    print(kept, "samples")


if __name__ == "__main__":
    main()
