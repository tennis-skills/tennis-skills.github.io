"""Per-frame ball timelines for the supplementary page's ball videos (balldet/*.mp4): for each method, the east-view frames
where our tracker kept a ball (ball_centroids.npz "east" finite), as frame runs [start, end). Same runs as the videos.
  clip1 / clip2 : CalTennis 1m42 / 19m51, ours vs YOLO11x (still balls removed) vs SAM 3 (still ids removed)
  clip3         : CalTennis 1m42, ours vs TrackNetV3 vs WASB (still balls removed)
  clip5_07      : EgoHumans 07_tennis 001-004 cam08_cam15 back to back, ours vs TrackNetV3
-> outputs/supp_clusters/balltl.js (window.BALLTL)
  python outputs/supp_clusters/make_balltl.py
"""
import json
from pathlib import Path
import numpy as np
CT = Path(__file__).resolve().parents[2]; F = CT / "outputs/ball_baseline_full"; E = CT / "outputs/ball_baseline_07"
COL = {"Ours": "#00ff00", "YOLO11x": "#ff2020", "SAM 3": "#0080ff", "TrackNetV3": "#ff00ff", "WASB": "#ffa500"}
east = lambda p: np.isfinite(np.load(p)["east"][:, 0])


def runs(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return np.c_[np.where(d == 1)[0], np.where(d == -1)[0]].tolist()


def entry(fps, lanes):
    n = max(len(m) for _, m in lanes)
    return {"fps": fps, "n": n, "lanes": [{"name": k, "color": COL[k], "count": int(m.sum()), "runs": runs(m)} for k, m in lanes]}


out = {}
for clip, c in (("clip1", "1m42"), ("clip2", "19m51")):
    out[clip] = entry(59.97, [("Ours", east(F / f"{c}_ours/ball_centroids.npz")), ("YOLO11x", east(F / f"{c}_yolo11x_nostill/ball_centroids.npz")),
                              ("SAM 3", east(F / f"{c}_sam3_idsrun/ball_centroids.npz"))])
out["clip3"] = entry(59.97, [("Ours", east(F / "1m42_ours/ball_centroids.npz")), ("TrackNetV3", east(F / "1m42_tracknetv3_nostill/ball_centroids.npz")),
                             ("WASB", east(F / "1m42_wasb_nostill/ball_centroids.npz"))])
cat = lambda k: np.concatenate([east(E / f"t{m}_cam08_cam15_{k}/ball_centroids.npz") for m in ("001", "002", "003", "004")])
out["clip5_07"] = entry(30.0, [("Ours", cat("ours")), ("TrackNetV3", cat("tracknetv3"))])
# manually counted frames with the ball (user, 2026-11-20): shown as the lane counts
MANUAL = {"1m42": {"YOLO11x": "347", "SAM 3": "660", "TrackNetV3": "778", "WASB": "754", "Ours": "833"},
          "19m51": {"YOLO11x": "361", "SAM 3": "659", "TrackNetV3": "765", "WASB": "746", "Ours": "868"}}
for clip, c in (("clip1", "1m42"), ("clip2", "19m51"), ("clip3", "1m42")):
    for l in out[clip]["lanes"]:
        l["label"] = MANUAL[c][l["name"]]
(Path(__file__).resolve().parent / "balltl.js").write_text("window.BALLTL = " + json.dumps(out, separators=(",", ":")) + ";\n")
for k, v in out.items():
    print(k, v["n"], {l["name"]: (l["count"], len(l["runs"])) for l in v["lanes"]})
