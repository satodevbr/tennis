"""PoC pipeline: video -> court, players, ball, points, cut video, report.

Usage: python src/pipeline.py VIDEO [--out DIR] [--width 1280] [--pose-stride 2]
       [--max-seconds N] [--debug-video]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from audio import detect_hits, load_audio  # noqa: E402
from ball import BallDetector, BallTracker  # noqa: E402
from court import detect_court, draw_court  # noqa: E402
from players import PoseEstimator, assign_players, wrist_above_head  # noqa: E402
from rallies import segment  # noqa: E402


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,nb_frames:stream_side_data=rotation:format=duration",
                          "-of", "json", path], capture_output=True, text=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    num, den = map(int, s["avg_frame_rate"].split("/"))
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        rot = int(sd.get("rotation", 0))
    w, h = s["width"], s["height"]
    if abs(rot) in (90, 270):
        w, h = h, w
    return dict(width=w, height=h, fps=num / den, duration=float(j["format"]["duration"]))


def frames(path, width, max_seconds=None):
    info = probe(path)
    height = int(round(info["height"] * width / info["width"] / 2) * 2)
    cmd = ["ffmpeg", "-v", "error"]
    cmd += ["-i", path]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd += ["-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    n = width * height * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    p.wait()


def best_court(path, width, info, samples=5):
    fits = []
    dur = min(info["duration"], 600)
    for k in range(samples):
        t = dur * (k + 0.5) / samples
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1",
                              "-vf", f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                             capture_output=True).stdout
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        f = detect_court(img)
        if f:
            fits.append((f.score, f, img))
    if not fits:
        return None, None
    fits.sort(key=lambda t: -t[0])
    return fits[0][1], fits[0][2]


def run(path, out_dir, width=1280, pose_stride=2, max_seconds=None, debug_video=False):
    os.makedirs(out_dir, exist_ok=True)
    T = {}
    t0 = time.time()
    info = probe(path)
    fps = info["fps"]
    duration = min(info["duration"], max_seconds or 1e9)

    # 1. audio impacts (cheap)
    t = time.time()
    audio = load_audio(path)
    if audio is not None and max_seconds:
        audio = audio[: int(max_seconds * 16000)]
    hit_t, hit_z = detect_hits(audio) if audio is not None else (np.zeros(0), np.zeros(0))
    T["audio"] = time.time() - t

    # 2. court (once per video)
    t = time.time()
    court, court_img = best_court(path, width, info)
    T["court"] = time.time() - t
    if court is None:
        raise SystemExit("court not found - camera framing/lighting check needed")
    cv2.imwrite(os.path.join(out_dir, "court.jpg"), draw_court(court_img, court))

    # 3. frame pass: ball candidates every frame, pose every `pose_stride`
    pose = PoseEstimator()
    det = BallDetector(width)
    trk = BallTracker(width, fps)
    players = defaultdict(list)          # side -> [PlayerObs]
    serve_events = []
    t_pose = t_ball = 0.0
    buf = []
    last_boxes = []
    writer = None
    n = 0
    for i, fr in enumerate(frames(path, width, max_seconds)):
        n = i + 1
        if i % pose_stride == 0:
            t = time.time()
            kps, sc = pose(fr)
            obs = assign_players(i, kps, sc, court)
            for side, o in obs.items():
                players[side].append(o)
                if wrist_above_head(o):
                    serve_events.append((i / fps, side))
            last_boxes = [o.bbox + np.array([-15, -15, 15, 15]) for o in obs.values()]
            t_pose += time.time() - t
        buf.append(fr)
        if len(buf) == 3:
            t = time.time()
            cands = det.detect_candidates(i - 1, buf[0], buf[1], buf[2], exclude_boxes=last_boxes)
            trk.update(i - 1, cands)
            t_ball += time.time() - t
            buf.pop(0)
        if debug_video:
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(out_dir, "debug.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (fr.shape[1], fr.shape[0]))
            vis = draw_court(fr, court)
            for side, lst in players.items():
                if lst and lst[-1].frame >= i - pose_stride:
                    x1, y1, x2, y2 = lst[-1].bbox.astype(int)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 128, 0), 2)
                    cv2.putText(vis, side, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
            for tr in trk.active:
                if len(tr.pts) >= 3:
                    for a, b in zip(tr.pts[-8:-1], tr.pts[-7:]):
                        cv2.line(vis, tuple(a.xy.astype(int)), tuple(b.xy.astype(int)), (0, 255, 255), 2)
            writer.write(vis)
    if writer:
        writer.release()
    T["pose"], T["ball"] = t_pose, t_ball
    tracks = trk.finish()

    ball_active = np.zeros(n, bool)
    for tr in tracks:
        ball_active[tr.pts[0].frame: tr.pts[-1].frame + 1] = True

    # serve events: keep first of each burst
    se, last = [], -10
    for ts, side in serve_events:
        if ts - last > 2.0:
            se.append((ts, side))
        last = ts
    rallies = segment(hit_t, ball_active, fps, duration, se)

    # 4. movement stats per court side
    move = {}
    for side, lst in players.items():
        xy = np.array([o.court_xy for o in lst])
        fr_idx = np.array([o.frame for o in lst])
        in_rally = np.zeros(len(lst), bool)
        for r in rallies:
            in_rally |= (fr_idx / fps >= r.start) & (fr_idx / fps <= r.end)
        d = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        d[d > 1.5 * pose_stride * 10 / fps] = 0          # drop id switches (>10 m/s)
        move[side] = dict(samples=len(lst),
                          distance_m_total=float(d.sum()),
                          distance_m_in_rallies=float(d[in_rally[1:]].sum()),
                          mean_court_xy=xy.mean(0).round(2).tolist() if len(xy) else None)

    # 5. cut video with only points (stream copy is instant but keyframe-aligned;
    #    re-encode at analysis resolution for exact cuts in the PoC)
    t = time.time()
    if rallies:
        cut_path = os.path.join(out_dir, "points_only.mp4")
        sel = "+".join(f"between(t,{r.start:.2f},{r.end:.2f})" for r in rallies)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path,
                        "-vf", f"select='{sel}',setpts=N/FRAME_RATE/TB,scale={width}:-2",
                        "-af", f"aselect='{sel}',asetpts=N/SR/TB",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", cut_path], check=False)
    T["cut"] = time.time() - t
    T["total"] = time.time() - t0

    report = dict(
        video=os.path.basename(path), info=info, analysed_seconds=duration, frames=n,
        court=dict(score=court.score, H=court.H.tolist()),
        audio_hits=[round(float(x), 2) for x in hit_t],
        ball_tracks=len(tracks),
        serve_events=[(round(a, 2), b) for a, b in se],
        rallies=[dict(start=round(r.start, 2), end=round(r.end, 2), hits=len(r.hits),
                      serve_side=r.serve_side) for r in rallies],
        points_time_s=round(sum(r.duration for r in rallies), 1),
        movement=move,
        timing_s={k: round(v, 2) for k, v in T.items()},
        speed_x_realtime=round(T["total"] / max(duration, 1e-6), 2),
    )
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="out/run")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--pose-stride", type=int, default=2)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--debug-video", action="store_true")
    a = ap.parse_args()
    r = run(a.video, a.out, a.width, a.pose_stride, a.max_seconds, a.debug_video)
    print(json.dumps({k: r[k] for k in ("rallies", "points_time_s", "movement", "timing_s", "speed_x_realtime")}, indent=1))
