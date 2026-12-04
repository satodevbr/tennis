"""Court detection on the sample frames: python tests/test_court_frames.py"""
import glob, os, sys, time, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from court import detect_court, draw_court
os.makedirs("out", exist_ok=True)
for p in sorted(glob.glob("data/frames/*.jpg")):
    img = cv2.imread(p); t = time.time(); fit = detect_court(img)
    print(os.path.basename(p), "%.2fs" % (time.time() - t), "score", fit and round(fit.score, 3))
    if fit: cv2.imwrite("out/" + os.path.basename(p).replace(".jpg", "_court.jpg"), draw_court(img, fit))
