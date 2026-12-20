"""Text-free stroke clips for the supplementary page: the two views only (camera crop + 3D front view, half speed),
rendered with strike_explorer.render_one(..., labels=False) for every stroke in data.js.
-> outputs/supp_clusters/clips/<player>/t<frame>.mp4 (same names as data.js expects)

  sbatch --array=0-27 ... render_clips.sh     (task i: player i // 4, every 4th stroke from i % 4)
  python outputs/supp_clusters/render_clips.py <task> <ntasks_per_player>
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "scripts"), str(CT / "src")]
import strike_explorer as se  # noqa: E402

OUT = Path(__file__).resolve().parent
task, per = int(sys.argv[1]), int(sys.argv[2])
pid, part = list(se.PLAYERS)[task // per], task % per

d = (OUT / "data.js").read_text()
D = json.loads(d[d.index("=") + 1:].strip().rstrip(";"))
want = sorted({p["v"] for p in D["points"] if p["p"] == pid})[part::per]        # clips/<pid>/t<frame>.mp4

se.MODE = "compact"
strokes, meta = se.extract(pid)
by_t = {int(s["t"]): s for s in strokes}
F = se.final_dir(pid)
J = np.load(F / "joints3d.npz")["joints3d"]
B = np.load(F / "ball3d.npz")["ball3d"]
fmap = list(csv.DictReader(open(F / "frame_map.csv")))
cfg = se.PLAYERS[pid]
cap = cv2.VideoCapture(str(CT / f"data/synced_clips/east_{cfg['clip']}.mp4"))
wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
cap.release()
P_e = se.load_calib(CT / f"data/camera_calibration/{cfg['session']}/{cfg['east']}/calib.json", wh)["P"]
kp_cache: dict = {}
for k, v in enumerate(want):
    out = OUT / v
    if out.exists() and out.stat().st_size > 0:
        continue
    t = int(Path(v).stem[1:])
    s = by_t[t]
    se.render_one(pid, s, k, J, B, fmap, kp_cache, P_e, meta["fps"], out, labels=False)
    print(f"{pid} t={t} -> {out.relative_to(OUT)}", flush=True)
print(f"{pid} part {part}/{per}: {len(want)} clips done")
