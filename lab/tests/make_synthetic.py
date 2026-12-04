"""Synthetic test clip: still court frame + moving ball + impact clicks."""
import sys, subprocess, wave, numpy as np, cv2
src, out = sys.argv[1], sys.argv[2]
img = cv2.imread(src); fps = 30; dur = 20
near, far = np.array([800., 470.]), np.array([647., 350.])
rallies = [(3.0, 8.0), (12.0, 17.0)]
period = 1.2
vw = cv2.VideoWriter("/tmp/claude-0/s/111958752436/scratchpad/syn.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, img.shape[1::-1])
hits = []
for r0, r1 in rallies:
    t = r0
    while t < r1: hits.append(t); t += period
for i in range(fps * dur):
    t = i / fps; f = img.copy()
    for r0, r1 in rallies:
        if r0 <= t < r1:
            k = int((t - r0) // period); u = ((t - r0) % period) / period
            a, b = (near, far) if k % 2 == 0 else (far, near)
            p = a + (b - a) * u; p[1] -= 60 * np.sin(np.pi * u)
            cv2.circle(f, tuple(p.astype(int)), 4, (60, 230, 220), -1)
    noise = np.random.randint(-3, 4, f.shape, dtype=np.int16)
    vw.write(np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8))
vw.release()
sr = 16000; a = np.random.randn(sr * dur) * 0.01
for h in hits:
    s = int(h * sr); n = int(0.02 * sr)
    a[s:s + n] += np.random.randn(n) * 0.6 * np.exp(-np.arange(n) / (0.004 * sr))
with wave.open("/tmp/claude-0/s/111958752436/scratchpad/syn.wav", "w") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "/tmp/claude-0/s/111958752436/scratchpad/syn.mp4", "-i", "/tmp/claude-0/s/111958752436/scratchpad/syn.wav",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", out], check=True)
print("hits", [round(h, 2) for h in hits])
