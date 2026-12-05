"""Second-batch sampler: most frames during play (near audio impacts), some random.

python tools/sample_inplay.py OUT_DIR N EXCLUDE_MANIFEST VIDEO [VIDEO ...]
Same output layout as sample_frames.py (frames/ + manifest.json).
"""
import json, os, random, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from audio import detect_hits, load_audio  # noqa: E402

out, n, excl, videos = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
os.makedirs(os.path.join(out, "frames"), exist_ok=True)
random.seed(7)
taken = {(f["video"], f["frame"]) for f in json.load(open(excl))["frames"]}
info, hits = {}, {}
for v in videos:
    j = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:format=duration", "-of", "json", v], capture_output=True, text=True).stdout)
    a, b = map(int, j["streams"][0]["avg_frame_rate"].split("/"))
    info[v] = dict(w=j["streams"][0]["width"], h=j["streams"][0]["height"], fps=a / b, dur=float(j["format"]["duration"]))
    hits[v], _ = detect_hits(load_audio(v), k=10)
total = sum(i["dur"] for i in info.values())
items = []
for v, i in info.items():
    k = round(n * i["dur"] / total)
    h = list(hits[v])
    for s in range(k):
        if h and random.random() < 0.75:
            t = random.choice(h) + random.uniform(-1.2, 1.2)
        else:
            t = random.uniform(0, i["dur"])
        f = int(min(max(t, 0.1), i["dur"] - 0.2) * i["fps"])
        if any(abs(f - g) < 30 for (vv, g) in taken if vv == os.path.basename(v)):
            continue
        taken.add((os.path.basename(v), f)); items.append((v, f))
TOP, OUT_W = float(os.environ.get("CROP_TOP", 0.25)), 1600
# model input height for this crop (multiple of 16); 400 for the default 25% crop of 16:9
MODEL_H = int(os.environ.get("MODEL_H", 400))
man = dict(crop_top_frac=TOP, out_width=OUT_W, model_h=MODEL_H, videos={os.path.basename(v): i for v, i in info.items()}, frames=[])
for v, f in sorted(items, key=lambda t: (t[0], t[1])):
    i = info[v]
    name = f"{os.path.splitext(os.path.basename(v))[0]}_{f:06d}.jpg"
    path = os.path.join(out, "frames", name)
    if not os.path.exists(path):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{f / i['fps']:.4f}", "-i", v, "-frames:v", "1",
            "-vf", f"crop=iw:ih*{1-TOP}:0:ih*{TOP},scale={OUT_W}:-2", "-q:v", "4", path], check=True)
    man["frames"].append(dict(id=name[:-4], video=os.path.basename(v), frame=f))
json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print(len(man["frames"]), "frames")
