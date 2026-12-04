"""Racket/ball impact detection from the audio track (sharp broadband transients)."""
from __future__ import annotations

import subprocess

import numpy as np

SR = 16000


def load_audio(path: str) -> np.ndarray | None:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    if not raw:
        return None
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768


def detect_hits(x: np.ndarray, min_gap: float = 0.35, k: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (times_s, strengths) of impulsive onsets in the 1.5-6 kHz band."""
    hop, win = 160, 512                          # 10 ms hop
    n = 1 + (len(x) - win) // hop
    if n <= 0:
        return np.zeros(0), np.zeros(0)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx] * np.hanning(win)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(win, 1 / SR)
    band = (freqs > 1500) & (freqs < 6000)
    e = np.log1p(spec[:, band] * 50)
    flux = np.maximum(0, np.diff(e, axis=0)).sum(1)
    flux = np.r_[0, flux]
    # adaptive threshold: rolling median + k * MAD over 3 s
    w = 300
    pad = np.pad(flux, w // 2, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    sw = sliding_window_view(pad, w + 1)[: len(flux)]
    med = np.median(sw, 1)
    mad = np.median(np.abs(sw - med[:, None]), 1) + 1e-6
    z = (flux - med) / mad
    peaks = []
    gap = int(min_gap * SR / hop)
    order = np.argsort(-z)
    taken = np.zeros(len(z), bool)
    for i in order:
        if z[i] < k:
            break
        if taken[max(0, i - gap): i + gap].any():
            continue
        taken[i] = True
        peaks.append(i)
    peaks = np.array(sorted(peaks), int)
    return peaks * hop / SR, z[peaks] if len(peaks) else np.zeros(0)
