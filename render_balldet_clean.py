"""Ball videos for the supplementary page, rings only (no text): every method's ball as kept by our tracker, east view.
Same runs and colours as the earlier renders and balltl.js (make_balltl.py):
  clip1 / clip2 : CalTennis 1m42 / 19m51  ours (green) / YOLO11x still-free (red) / SAM 3 still ids removed (blue)
  clip3         : CalTennis 1m42          ours / TrackNetV3 still-free (magenta) / WASB still-free (orange)
  clip5_07      : 07_tennis 001-004 cam08_cam15 back to back, ours / TrackNetV3 (960 px)
  python outputs/supp_clusters/render_balldet_clean.py clip1|clip2|clip3|clip5_07
"""
import subprocess, sys
from pathlib import Path
import cv2, numpy as np
CT = Path(__file__).resolve().parents[2]; F = CT / "outputs/ball_baseline_full"; E = CT / "outputs/ball_baseline_07"
OUT = Path(__file__).resolve().parent / "balldet"
G, R, B, M, O = (0, 255, 0), (0, 0, 255), (255, 128, 0), (255, 0, 255), (0, 165, 255)     # BGR
ld = lambda p: np.load(p)["east"]
k = sys.argv[1]
if k in ("clip1", "clip2", "clip3"):
    c = "1m42" if k != "clip2" else "19m51"
    if k == "clip3":
        runs = [(ld(F / f"{c}_wasb_nostill/ball_centroids.npz"), O, 20), (ld(F / f"{c}_tracknetv3_nostill/ball_centroids.npz"), M, 15)]
    else:
        runs = [(ld(F / f"{c}_sam3_idsrun/ball_centroids.npz"), B, 18), (ld(F / f"{c}_yolo11x_nostill/ball_centroids.npz"), R, 14)]
    runs.append((ld(F / f"{c}_ours/ball_centroids.npz"), G, 10))                     # ours on top
    videos = [(str(CT / f"data/synced_clips/east_video_{c}.mp4"), runs)]; W, crf = 1280, 26
else:
    videos = [(str(CT / f"outputs/t{m}_cam08_cam15/segments/seg_00/clips/east.mp4"),
               [(ld(E / f"t{m}_cam08_cam15_tracknetv3/ball_centroids.npz"), M, 15), (ld(E / f"t{m}_cam08_cam15_ours/ball_centroids.npz"), G, 10)])
              for m in ("001", "002", "003", "004")]; W, crf = 960, 28
enc, n = None, 0
for path, runs in videos:
    cap = cv2.VideoCapture(path); fps = cap.get(5); s = W / cap.get(3); H = int(round(W * cap.get(4) / cap.get(3) / 2)) * 2
    if enc is None:
        enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps:.4f}",
                                "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", str(OUT / f"{k}.tmp.mp4")], stdin=subprocess.PIPE)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        for e, col, r in runs:
            if i < len(e) and np.isfinite(e[i, 0]):
                cv2.circle(f, (int(e[i, 0] * s), int(e[i, 1] * s)), int(round(r * W / 1280)), col, 2, cv2.LINE_AA)
        enc.stdin.write(f.tobytes()); i += 1
    n += i
enc.stdin.close()
assert enc.wait() == 0
(OUT / f"{k}.tmp.mp4").replace(OUT / f"{k}.mp4"); print(k, n, "frames")
