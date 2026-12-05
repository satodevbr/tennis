"""Train BallNet on .npz samples (CPU works for a smoke test; use a GPU, e.g. Colab, for real runs).

python ballnet/train.py DATA_DIR --epochs 60 --out ballnet.pt
"""
import argparse, glob, os, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import BallNet

SIGMA = 2.5


CROP = (256, 384)   # training patch (H, W); the net is fully convolutional


class Samples(Dataset):
    def __init__(self, files, aug):
        self.files, self.aug = files, aug

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        fr = d["frames"].astype(np.float32) / 255.0      # 3,H,W,3
        xy = d["xy"].copy()
        H, W = fr.shape[1:3]
        if self.aug:
            # random patch; 70% of ball samples keep the ball inside it
            ch, cw = CROP
            if xy[0] >= 0 and random.random() < 0.7:
                y0 = int(np.clip(xy[1] - random.uniform(16, ch - 16), 0, H - ch))
                x0 = int(np.clip(xy[0] - random.uniform(16, cw - 16), 0, W - cw))
            else:
                y0, x0 = random.randint(0, H - ch), random.randint(0, W - cw)
            fr = fr[:, y0:y0 + ch, x0:x0 + cw]
            if xy[0] >= 0:
                xy = xy - np.array([x0, y0], np.float32)
                if not (0 <= xy[0] < cw and 0 <= xy[1] < ch):
                    xy = np.array([-1, -1], np.float32)
            H, W = ch, cw
            if random.random() < 0.5:                    # horizontal flip
                fr = fr[:, :, ::-1]
                if xy[0] >= 0: xy[0] = W - 1 - xy[0]
            g = random.uniform(0.7, 1.3); b = random.uniform(-0.1, 0.1)
            fr = np.clip(fr * g + b, 0, 1)
        x = torch.from_numpy(np.ascontiguousarray(fr.transpose(0, 3, 1, 2).reshape(-1, H, W)))
        yy, xx = np.mgrid[0:H, 0:W]
        if xy[0] < 0:
            hm = np.zeros((H, W), np.float32)
        else:
            cx, cy = int(round(xy[0])), int(round(xy[1]))
            hm = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * SIGMA ** 2)).astype(np.float32)
            hm[min(cy, H - 1), min(cx, W - 1)] = 1.0          # exact peak for the focal loss
        return x, torch.from_numpy(hm)[None], torch.from_numpy(xy)


def focal_bce(logits, target, alpha=2.0, beta=4.0):
    """CenterNet penalty-reduced focal loss, normalized by the number of balls."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_loss = -torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = -torch.log(1 - p) * p ** alpha * (1 - target) ** beta * (1 - pos)
    return (pos_loss.sum() + neg_loss.sum()) / max(1.0, pos.sum().item())


def evaluate(model, dl, dev, thr=0.3, tol=4.0):
    model.eval(); tp = fp = fn = tn = 0
    with torch.no_grad():
        for x, _, xy in dl:
            p = torch.sigmoid(model(x.to(dev)))[:, 0].cpu().numpy()
            for k in range(len(p)):
                m = p[k].max(); yx = np.unravel_index(p[k].argmax(), p[k].shape)
                has = xy[k, 0].item() >= 0
                if m < thr:
                    fn += has; tn += not has
                elif has and np.hypot(yx[1] - xy[k, 0].item(), yx[0] - xy[k, 1].item()) <= tol:
                    tp += 1
                else:
                    fp += 1; fn += has
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return dict(precision=round(prec, 3), recall=round(rec, 3), tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="ballnet.pt"); ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--init", help="warm-start from a checkpoint")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    random.Random(0).shuffle(files)
    nv = max(1, int(len(files) * a.val))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = DataLoader(Samples(files[nv:], True), a.bs, shuffle=True, num_workers=1, drop_last=True)
    va = DataLoader(Samples(files[:nv], False), 1, num_workers=1)
    model = BallNet().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * max(1, len(tr)))
    best = -1
    for ep in range(a.epochs):
        model.train(); tot = 0
        for x, hm, _ in tr:
            loss = focal_bce(model(x.to(dev)), hm.to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if (ep + 1) % 5 and ep + 1 != a.epochs:
            print(f"epoch {ep + 1} loss {tot / max(1, len(tr)):.4f}", flush=True)
            continue
        m = evaluate(model, va, dev)
        f1 = 2 * m["precision"] * m["recall"] / max(1e-6, m["precision"] + m["recall"])
        print(f"epoch {ep + 1} loss {tot / max(1, len(tr)):.4f} val {m} f1 {f1:.3f}", flush=True)
        torch.save(model.state_dict(), a.out.replace(".pt", "_last.pt"))
        if f1 > best:
            best = f1; torch.save(model.state_dict(), a.out)
    print("best f1", best)


if __name__ == "__main__":
    main()
