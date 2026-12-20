"""Drop non-hits among the strokes that --outgoing-optional labels without an outgoing flight (traj_out < TRAJ_MIN_M):
a hit needs the ball near the hand at contact and a swinging wrist. Both cutoffs are Otsu splits over all contacts of
players A–I (ball-to-hand distance and wrist speed, both on a log scale), not set by hand. Re-clusters A–I (cluster_ai_optout.py
pipeline) without the dropped strokes, lists them, and writes the label set <final>/skills_hit/.
  cd caltennis && python outputs/supp_clusters/drop_nonhits.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT)]
sys.argv = [sys.argv[0]]
import cluster_ai_optout as C  # noqa: E402   (prints its two tables)
from analyze_skills import TRAJ_MIN_M  # noqa: E402


def otsu(x):
    """Threshold maximising the between-class variance of x (1D)."""
    x = np.sort(x[np.isfinite(x)]); best, thr = -1.0, x[0]
    for k in range(1, len(x)):
        a, b = x[:k], x[k:]
        v = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if v > best:
            best, thr = v, 0.5 * (x[k - 1] + x[k])
    return thr


contact = {}
for p, (clip, F) in C.PLAYERS.items():
    f = F / "skills_optout" / "report.json"
    if f.exists():
        for c in json.load(open(f))["contacts"]:
            contact[(p, int(c["t"]))] = c
num = lambda v: np.nan if v is None else float(v)
cs_all = list(contact.values())
d_cut = 10 ** otsu(np.log10([num(c["dist_3d_m"]) for c in cs_all if num(c["dist_3d_m"]) > 0]))
w_cut = 10 ** otsu(np.log10([num(c["wrist_speed"]) for c in cs_all if num(c["wrist_speed"]) > 0]))   # log: a few pose glitches (60+ m/s) would set a linear split
print(f"\n### Otsu cutoffs over all {len(cs_all)} contacts: ball-to-hand distance < {d_cut:.2f} m, wrist speed > {w_cut:.2f} m/s")

S, pl, _ = C.strokes("skills_optout")
sk = np.array([s["skill"] for s in S])
mmss = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
drop = np.zeros(len(S), bool); why = {}
for i, s in enumerate(S):
    c = contact[(pl[i], int(s["t"]))]
    if sk[i] == "unknown" or num(c["traj_out_m"]) >= TRAJ_MIN_M:
        continue                                                     # tracked outgoing flight: label kept as is
    far, slow = not (num(c["dist_3d_m"]) < d_cut), not (num(c["wrist_speed"]) > w_cut)
    if far or slow:
        drop[i] = True
        why[i] = ", ".join(x for x, y in ((f"ball {num(c['dist_3d_m']):.2f} m from hand", far), (f"wrist {num(c['wrist_speed']):.2f} m/s", slow)) if y)
kn = (sk != "unknown") & ~drop
X = C.cs.feature_matrix(S, C.FEATS)
med = np.array([np.nanmedian(c) for c in X[kn].T]); Xf = np.where(np.isfinite(X), X, med); Z = (Xf - Xf[kn].mean(0)) / Xf[kn].std(0)
lab = fcluster(linkage(Z[kn], method="ward"), C.K, criterion="maxclust")
print(f"\n### --outgoing-optional, non-hits dropped: {kn.sum()} labelled strokes ({drop.sum()} dropped); "
      f"ARI with stroke type {C.cs.adjusted_rand(lab, sk[kn]):.2f}, with player {C.cs.adjusted_rand(lab, pl[kn]):.2f}")
print("labelled per player: " + ", ".join(f"{p} {int((pl[kn] == p).sum())}" for p in C.PLAYERS if (pl == p).any()))
print("| cluster | n | " + " | ".join(C.SK) + " |\n|---|---|" + "---|" * len(C.SK))
for c in range(1, C.K + 1):
    m = lab == c
    print(f"| {c} | {m.sum()} | " + " | ".join(str(int((sk[kn][m] == x).sum())) for x in C.SK) + " |")
# label set skills_hit/ (per player): the --outgoing-optional labels with the non-hits above back to "unknown"
import csv, shutil  # noqa: E402
dropped = {(pl[i], int(S[i]["t"])) for i in np.where(drop)[0]}
for p, (clip, F) in C.PLAYERS.items():
    src, dst = F / "skills_optout", F / "skills_hit"
    if not (src / "report.json").exists():
        continue
    dst.mkdir(exist_ok=True)
    rep = json.load(open(src / "report.json"))
    for c in rep["contacts"]:
        if (p, int(c["t"])) in dropped:
            c["skill"], c["confidence"], c["dropped_nonhit"] = "unknown", 0.4, True
    rep["nonhit_cutoffs"] = {"max_ball_hand_dist_m": float(d_cut), "min_wrist_speed_mps": float(w_cut)}
    json.dump(rep, open(dst / "report.json", "w"), indent=1)
    rows = list(csv.DictReader(open(src / "contacts.csv")))
    for r in rows:
        if (p, int(r["t"])) in dropped:
            r["skill"], r["confidence"] = "unknown", "0.4000"
    with open(dst / "contacts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("\nwrote skills_hit/ (report.json, contacts.csv) for " + ", ".join(p for p, (_, F) in C.PLAYERS.items() if (F / "skills_hit").exists()))
mmss = lambda t: f"{int(round(t, 1) // 60)}:{round(t, 1) % 60:04.1f}"
print(f"\n### dropped strokes ({drop.sum()})")
for i in sorted(np.where(drop)[0], key=lambda i: (pl[i], float(S[i]["t_sec"]))):
    print(f"  {pl[i]} {mmss(float(S[i]['t_sec'])):>7s}  {sk[i]:9s} {why[i]}")
