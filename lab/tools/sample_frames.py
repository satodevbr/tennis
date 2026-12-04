"""Sample frames for ball labelling.

python tools/sample_frames.py OUT_DIR N VIDEO [VIDEO ...]
Writes OUT_DIR/frames/<video>_<frame>.jpg (lower 75% of the frame, 1600 px wide)
and OUT_DIR/manifest.json with crop/scale info to map labels back to full res.
"""
import json, os, random, subprocess, sys
out, n, videos = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
os.makedirs(os.path.join(out, "frames"), exist_ok=True)
random.seed(42)
info = {}
for v in videos:
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:format=duration", "-of", "json", v], capture_output=True, text=True).stdout)
    a, b = map(int, j["streams"][0]["avg_frame_rate"].split("/"))
    info[v] = dict(w=j["streams"][0]["width"], h=j["streams"][0]["height"], fps=a / b, dur=float(j["format"]["duration"]))
total = sum(i["dur"] for i in info.values())
items = []
for v, i in info.items():
    k = round(n * i["dur"] / total)
    # stratified: one random time per equal slice of the video
    for s in range(k):
        t = (s + random.random()) * i["dur"] / k
        items.append((v, int(t * i["fps"])))
TOP = 0.25
OUT_W = 1600
man = dict(crop_top_frac=TOP, out_width=OUT_W, videos={os.path.basename(v): i for v, i in info.items()}, frames=[])
for v, f in items:
    i = info[v]
    name = f"{os.path.splitext(os.path.basename(v))[0]}_{f:06d}.jpg"
    path = os.path.join(out, "frames", name)
    if not os.path.exists(path):
        t = f / i["fps"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.4f}", "-i", v, "-frames:v", "1",
            "-vf", f"crop=iw:ih*{1-TOP}:0:ih*{TOP},scale={OUT_W}:-2", "-q:v", "4", path], check=True)
    man["frames"].append(dict(id=name[:-4], video=os.path.basename(v), frame=f))
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print(len(items), "frames")
