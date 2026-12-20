"""Data for the 3D stroke-cluster supplementary page (index.html, data.js; clips/ = strike explorer clips).

All players A–I pooled (recording H is player B: same person, shown and compared as B), the 5 features of cluster_strokes_4f.CLUSTER_DEFAULT with wrist_dist_during_swing cut at
contact ([-0.2, 0.0] s, as outputs/precontact_cluster), median-impute + z-score on the labelled strokes, Ward k = 3,
3D PCA of the labelled strokes. Labels: <final>/skills_hit (outgoing flight optional, non-hits dropped: the final
setting). "unknown" contacts are not part of the Ward clustering; they are
projected into the same space and assigned to the nearest cluster centroid (standardized features), field "a".
Each stroke also gets its 3 nearest strokes of other players in the standardized feature space. Field "p" is the
recording (clips/<p>/...), "o" the player it belongs to.

  cd caltennis && python outputs/supp_clusters/make_data.py      # -> outputs/supp_clusters/data.js
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "scripts"), str(CT / "src")]
import cluster_strokes as cs  # noqa: E402
import strike_explorer as se  # noqa: E402
se.LABELS = "skills_hit"                              # final stroke labels (outgoing optional, non-hits dropped)

OUT = Path(__file__).resolve().parent
K = 3
se.MODE = "compact"
se.f5.SWING = (se.f5.SWING[0], 0.0)          # pre-contact: wrist distance over [-0.2, 0.0] s
FEATS = list(se.f5.CLUSTER_DEFAULT)
LABELS = dict(se.f5.FEATURES)

SAME = {"H": "B"}                                     # recording -> player (same person)
strokes, rec = [], []
for pid in se.PLAYERS:
    ss, meta = se.extract(pid)
    strokes += ss
    rec += [pid] * len(ss)
owner = [SAME.get(q, q) for q in rec]
PLAYERS = [q for q in se.PLAYERS if q not in SAME]
pl = np.array(owner)
sk = np.array([s["skill"] for s in strokes])
X = cs.feature_matrix(strokes, FEATS)
kn = sk != "unknown"
med = np.array([np.nanmedian(c) for c in X[kn].T])
Xf = np.where(np.isfinite(X), X, med)
mu, sd = Xf[kn].mean(0), Xf[kn].std(0)
Z = (Xf - mu) / sd
lab = np.zeros(len(strokes), int)
lab[kn] = fcluster(linkage(Z[kn], method="ward"), K, criterion="maxclust")
cen = np.stack([Z[kn & (lab == c)].mean(0) for c in range(1, K + 1)])
asg = np.where(kn, lab, 1 + np.argmin(np.linalg.norm(Z[:, None] - cen[None], axis=2), axis=1))   # unknown -> nearest centroid
_, Vt, var = cs.pca(Z[kn], 3)
P = (Z - Z[kn].mean(0)) @ Vt.T
ari_s = cs.adjusted_rand(lab[kn], sk[kn])
ari_p = cs.adjusted_rand(lab[kn], pl[kn])
print(f"{len(strokes)} strokes ({kn.sum()} clustered, {(~kn).sum()} unknown); ARI stroke {ari_s:.2f}, player {ari_p:.2f}; "
      f"PCA variance {np.round(var[:3], 3).tolist()}")

D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
num = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 3)
pts = []
for g, (s, pid) in enumerate(zip(strokes, rec)):
    t = int(s["t"])
    clip = se.clip_path(pid, t)
    assert (se.OUT / clip).exists(), clip
    nn = [int(j) for j in np.argsort(D[g]) if owner[j] != owner[g]][:3]
    pts.append({"p": pid, "o": owner[g], "s": s["skill"], "c": int(lab[g]), "a": int(asg[g]), "x": [round(float(v), 4) for v in P[g]],
                "t": round(float(s["t_sec"]), 2), "v": clip, "f": [num(s.get(n)) for n in FEATS], "nn": nn})

clusters = []
for c in range(1, K + 1):
    m = lab == c
    cnt = {x: int((sk[m] == x).sum()) for x in ("forehand", "backhand", "serve", "smash")}
    top = max(cnt, key=cnt.get)
    cen = P[m].mean(0)
    rep = int(np.where(m)[0][np.argmin(np.linalg.norm(P[m] - cen, axis=1))])   # stroke nearest the centroid
    clusters.append({"id": c, "n": int(m.sum()), "n_assigned_unknown": int(((~kn) & (asg == c)).sum()), "label": f"mostly {top}", "skills": cnt,
                     "players": {q: int((pl[m] == q).sum()) for q in PLAYERS}, "rep": rep})
    print(f"cluster {c}: {m.sum()} {cnt} players {clusters[-1]['players']}, + {clusters[-1]['n_assigned_unknown']} unknown assigned")
out = {"n": len(pts), "n_unknown": int((~kn).sum()), "k": K, "ari_skill": round(ari_s, 2), "ari_player": round(ari_p, 2),
       "var": [round(float(v), 3) for v in var[:3]], "players": PLAYERS,
       "features": [{"id": n, "label": LABELS.get(n, n)} for n in FEATS], "clusters": clusters, "points": pts}
(OUT / "data.js").write_text("window.STROKES = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(f"wrote {OUT / 'data.js'}")
