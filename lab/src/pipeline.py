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
from court import detect_court, draw_court, fit_score  # noqa: E402
from movement import movement_stats  # noqa: E402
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


def frames(path, width, max_seconds=None, start=0.0, info=None):
    info = info or probe(path)
    height = int(round(info["height"] * width / info["width"] / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-threads", "0"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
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


def best_court(path, width, info, samples=5, t0=0.0, t1=None):
    fits = []
    t1 = min(info["duration"], t1 or info["duration"])
    for k in range(samples):
        t = t0 + (t1 - t0) * (k + 0.5) / samples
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


def cut_rallies(path, rallies, out_path, width):
    """Seek to each point (fast keyframe seek, exact output start), encode the
    clip, then concatenate without re-encoding."""
    tmp = out_path + ".parts"
    os.makedirs(tmp, exist_ok=True)
    parts = []
    for k, r in enumerate(rallies):
        part = os.path.join(tmp, f"{k:04d}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{r.start:.3f}", "-i", path,
                        "-t", f"{r.duration:.3f}", "-map", "0:v:0", "-map", "0:a:0?",
                        "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-c:a", "aac", part], check=False)
        parts.append(part)
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", out_path], check=False)
    for p in parts + [lst]:
        os.remove(p)
    os.rmdir(tmp)


def run(path, out_dir, width=1280, pose_stride=2, max_seconds=None, debug_video=False, full_scan=False, start=0.0, no_ball=False):
    os.makedirs(out_dir, exist_ok=True)
    T = {}
    t0 = time.time()
    info = probe(path)
    fps = info["fps"]
    duration = min(info["duration"], start + (max_seconds or 1e9))

    # 1. audio impacts (cheap)
    t = time.time()
    audio = load_audio(path)
    hit_t, hit_z = detect_hits(audio) if audio is not None else (np.zeros(0), np.zeros(0))
    keep = (hit_t >= start) & (hit_t <= duration)
    hit_t, hit_z = hit_t[keep], hit_z[keep]
    T["audio"] = time.time() - t

    # 2. court (once per video)
    t = time.time()
    court, court_img = best_court(path, width, info, t0=start, t1=duration)
    T["court"] = time.time() - t
    if court is None:
        raise SystemExit("court not found - camera framing/lighting check needed")
    cv2.imwrite(os.path.join(out_dir, "court.jpg"), draw_court(court_img, court))

    # 3. triage: audio says where play happens; only those windows get the
    #    expensive per-frame work (pose + ball). Fallback: whole video.
    if len(hit_t) and not full_scan:
        coarse = segment(hit_t, None, fps, duration, [], pre=4.0, post=3.0, max_gap=6.0)
        windows = [(max(start, r.start), r.end) for r in coarse]
    else:
        windows = [(start, duration)]
    T["windows_seconds"] = sum(e - s for s, e in windows)

    court_ref = fit_score(court_img, court)
    court_changes = []
    pose = PoseEstimator()
    det = BallDetector(width)
    trk = BallTracker(width, fps)
    players = defaultdict(list)          # side -> [PlayerObs]
    serve_events = []
    t_pose = t_ball = t_decode = 0.0
    writer = None
    n_total = int(round(duration * fps))
    for (ws, we) in windows:
        buf, last_boxes = [], []
        f0 = int(round(ws * fps))
        it = frames(path, width, we - ws, ws, info)
        k = 0
        while True:
            t = time.time()
            fr = next(it, None)
            t_decode += time.time() - t
            if fr is None:
                break
            i = f0 + k
            if k % int(round(2 * fps)) == 0:          # every 2 s: did the camera move?
                sc_now = fit_score(fr, court)
                if sc_now < 0.6 * court_ref:
                    nf = detect_court(fr)
                    if nf is not None and nf.score > sc_now:
                        court, court_ref = nf, nf.score
                        court_changes.append(round(i / fps, 2))
            if k % pose_stride == 0:
                t = time.time()
                kps, sc = pose(fr)
                obs = assign_players(i, kps, sc, court)
                for side, o in obs.items():
                    players[side].append(o)
                    if wrist_above_head(o):
                        serve_events.append((i / fps, side))
                last_boxes = [o.bbox + np.array([-15, -15, 15, 15]) for o in obs.values()]
                t_pose += time.time() - t
            if not no_ball:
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
                cv2.putText(vis, f"{i / fps:7.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                for side, lst in players.items():
                    if lst and lst[-1].frame >= i - pose_stride:
                        x1, y1, x2, y2 = lst[-1].bbox.astype(int)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 128, 0), 2)
                        cv2.putText(vis, side, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
                for tr in trk.active:
                    if len(tr.pts) >= 3:
                        for pa, pb in zip(tr.pts[-8:-1], tr.pts[-7:]):
                            cv2.line(vis, tuple(pa.xy.astype(int)), tuple(pb.xy.astype(int)), (0, 255, 255), 2)
                writer.write(vis)
            k += 1
    if writer:
        writer.release()
    n = n_total
    T["decode"] = t_decode
    T["pose"], T["ball"] = t_pose, t_ball
    tracks = trk.finish()

    ball_active = np.zeros(n + 1, bool)
    for tr in tracks:
        ball_active[tr.pts[0].frame: tr.pts[-1].frame + 1] = True

    # serve events: keep first of each burst
    se, last = [], -10
    for ts, side in serve_events:
        if ts - last > 2.0:
            se.append((ts, side))
        last = ts
    rallies = segment(hit_t, ball_active, fps, duration, se)

    # 4. movement stats per court side (players swap sides between games;
    #    identity by appearance comes later)
    def in_play(fr_idx):
        m = np.zeros(len(fr_idx), bool)
        for r in rallies:
            m |= (fr_idx / fps >= r.start) & (fr_idx / fps <= r.end)
        return m
    move = {}
    tracks_out = {}
    for side, lst in players.items():
        fidx = np.array([o.frame for o in lst])
        xy = np.array([o.court_xy for o in lst])
        move[side] = movement_stats(fidx, xy, fps, in_play)
        tracks_out[side] = dict(frames=fidx.tolist(), xy=xy.round(3).tolist(),
                                kps=[o.kps.round(1).tolist() for o in lst],
                                conf=[o.conf.round(2).tolist() for o in lst])
    with open(os.path.join(out_dir, "movement.json"), "w") as f:
        json.dump(move, f)
    with open(os.path.join(out_dir, "players.json"), "w") as f:
        json.dump(dict(fps=fps, tracks=tracks_out), f)

    # 5. cut video with only points (stream copy is instant but keyframe-aligned;
    #    re-encode at analysis resolution for exact cuts in the PoC)
    t = time.time()
    if rallies:
        cut_rallies(path, rallies, os.path.join(out_dir, "points_only.mp4"), width)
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
        movement={k: {kk: vv for kk, vv in v.items() if kk != "heatmap"} for k, v in move.items()},
        court_changes_s=court_changes,
        timing_s={k: round(v, 2) for k, v in T.items()},
        speed_x_realtime=round(T["total"] / max(duration - start, 1e-6), 2),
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
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--no-ball", action="store_true")
    ap.add_argument("--full-scan", action="store_true", help="skip audio triage")
    a = ap.parse_args()
    r = run(a.video, a.out, a.width, a.pose_stride, a.max_seconds, a.debug_video, a.full_scan, a.start, a.no_ball)
    print(json.dumps({k: r[k] for k in ("rallies", "points_time_s", "movement", "timing_s", "speed_x_realtime")}, indent=1))
