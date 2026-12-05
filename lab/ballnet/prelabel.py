"""Add the model's guess to a labelling manifest (active-learning pre-labels).

python ballnet/prelabel.py MODEL.pt MANIFEST VIDEO_DIR
Writes f["pred"] = {x, y (normalized to the labelling crop), conf} in place.
"""
import json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from dataset import grab  # noqa: E402
from model import BallNet  # noqa: E402

H, W = 400, 960
model, man_path, vdir = sys.argv[1:4]
torch.set_num_threads(os.cpu_count())
m = BallNet(); m.load_state_dict(torch.load(model, map_location="cpu")); m.eval()
man = json.load(open(man_path))
ct = man["crop_top_frac"]
H = man.get("model_h", H)
for i, f in enumerate(man["frames"]):
    v = man["videos"][f["video"]]
    fr = grab(os.path.join(vdir, f["video"]), f["frame"] - 2, 3, v["fps"], ct, W, H)
    if fr is None:
        continue
    x = torch.from_numpy(fr.astype(np.float32).transpose(0, 3, 1, 2).reshape(1, -1, H, W) / 255)
    with torch.no_grad():
        hm = torch.sigmoid(m(x))[0, 0].numpy()
    yy, xx = np.unravel_index(hm.argmax(), hm.shape)
    f["pred"] = dict(x=round((xx + 0.5) / W, 5), y=round((yy + 0.5) / H, 5), conf=round(float(hm.max()), 3))
    if i % 50 == 0:
        print(i, flush=True)
json.dump(man, open(man_path, "w"), indent=1)
c = np.array([f["pred"]["conf"] for f in man["frames"] if "pred" in f])
print(f"{len(c)} frames, guess ball (>=0.3) in {np.mean(c >= 0.3):.0%}")
