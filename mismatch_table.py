"""Mismatched strokes of the A–I --outgoing-optional clustering (cluster_ai_optout.py: the stroke's label differs from its
cluster's majority label), with the current label (skills/) and the contact measurements from skills_optout/report.json,
against the same measurements of reference strokes (labelled the same way with both label sets, ball tracked going out,
cluster agrees with the label). Writes mismatch_table.csv.
  cd caltennis && python outputs/supp_clusters/mismatch_table.py [P:m:ss.s ...]     # flagged examples, e.g. E:2:46.1
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(OUT)]
sys.argv, FLAG = [sys.argv[0]], sys.argv[1:]
import cluster_ai_optout as C  # noqa: E402   (prints its two tables)

S, pl, _ = C.strokes("skills_optout")
sk = np.array([s["skill"] for s in S]); kn = sk != "unknown"
X = C.cs.feature_matrix(S, C.FEATS)
med = np.array([np.nanmedian(c) for c in X[kn].T]); Xf = np.where(np.isfinite(X), X, med); Z = (Xf - Xf[kn].mean(0)) / Xf[kn].std(0)
lab = np.zeros(len(S), int); lab[kn] = fcluster(linkage(Z[kn], method="ward"), C.K, criterion="maxclust")
major = {c: max(C.SK, key=lambda x: int(((lab == c) & (sk == x)).sum())) for c in range(1, C.K + 1)}

contact, old = {}, {}
for p, (clip, F) in C.PLAYERS.items():
    for d, store in (("skills_optout", contact), ("skills", old)):
        f = F / d / "report.json"
        if f.exists():
            for c in json.load(open(f))["contacts"]:
                store[(p, int(c["t"]))] = c
mmss = lambda t: f"{int(t // 60)}:{t % 60:04.1f}"
rows = []
for i, s in enumerate(S):
    if not kn[i]:
        continue
    c = contact[(pl[i], int(s["t"]))]; o = old.get((pl[i], int(s["t"])), {})
    rows.append(dict(player=pl[i], time=mmss(float(s["t_sec"])), t_sec=round(float(s["t_sec"]), 2), label=sk[i], old_label=o.get("skill", "?"),
                     cluster=f"{lab[i]} ({major[lab[i]]})", mismatch=major[lab[i]] != sk[i],
                     wrist_speed=c.get("wrist_speed"), dist_3d_m=c.get("dist_3d_m"), traj_in_m=c.get("traj_in_m"), traj_out_m=c.get("traj_out_m"),
                     v_out_speed=c.get("v_out_speed"), has_toss=c.get("has_toss"), contact_height=c.get("contact_height")))
num = lambda v: np.nan if v is None else float(v)
from analyze_skills import TRAJ_MIN_M  # noqa: E402   (the skill rule's own definition of a flight)
ref = [r for r in rows if not r["mismatch"] and r["old_label"] == r["label"] and num(r["traj_out_m"]) >= TRAJ_MIN_M]
print(f"\n### reference strokes (same label with both sets, outgoing flight, cluster agrees): {len(ref)}")
for k in ("wrist_speed", "dist_3d_m", "traj_in_m", "traj_out_m", "contact_height"):
    v = np.array([num(r[k]) for r in ref]); v = v[np.isfinite(v)]
    print(f"  {k:15s} 5% {np.percentile(v, 5):6.2f}  median {np.median(v):6.2f}  95% {np.percentile(v, 95):6.2f}")
mis = [r for r in rows if r["mismatch"]]
print(f"\n### mismatched strokes: {len(mis)} of {len(rows)} labelled")
hdr = ["player", "time", "label", "old_label", "cluster", "wrist_speed", "dist_3d_m", "traj_in_m", "traj_out_m", "has_toss"]
print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
flags = {(f.split(":", 1)[0], f.split(":", 1)[1]) for f in FLAG}
for r in sorted(mis, key=lambda r: (r["player"], r["t_sec"])):
    f = lambda v: "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))
    mark = " ◀" if (r["player"], r["time"]) in flags else ""
    print("| " + " | ".join(f(r[k]) for k in hdr) + f" |{mark}")
with open(OUT / "mismatch_table.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\nwrote {OUT / 'mismatch_table.csv'} (all labelled strokes, with mismatch flag)")
