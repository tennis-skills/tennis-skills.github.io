"""Pooled stroke clustering of players A–I, as outputs/precontact_cluster (the 5 features of
cluster_strokes_4f.CLUSTER_DEFAULT with the wrist window cut at contact, median-impute + z-score on the labelled strokes,
Ward, k = 3), with two stroke-label sets: the current skills/ (no outgoing flight = unknown) and skills_optout/
(analyze_skills.py --outgoing-optional). ARI of the clusters with stroke type and with player, on the labelled strokes.
H and I come from the AutoDL runs (outputs/player_{H,I}_autodl/final); a player whose labels are missing is left out.
  cd caltennis && python outputs/supp_clusters/cluster_ai_optout.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "scripts"), str(CT / "src")]
import cluster_strokes as cs  # noqa: E402
import strike_explorer as se  # noqa: E402

K = 3
se.MODE = "compact"
se.f5.SWING = (se.f5.SWING[0], 0.0)                      # pre-contact wrist window
FEATS = list(se.f5.CLUSTER_DEFAULT)
EXTRA = {"H": ("court1_0218_4m13_8m03", CT / "outputs/player_H_autodl/final"),
         "I": ("court1_0227_34m17_46m05", CT / "outputs/player_I_autodl/final")}
PLAYERS = {p: (cfg["clip"], CT / "outputs" / cfg["player"] / "final") for p, cfg in se.PLAYERS.items()} | EXTRA
SK = ("forehand", "backhand", "serve", "smash")


def strokes(labels):
    allS, owner, missing = [], [], []
    for p, (clip, F) in PLAYERS.items():
        rep = F / labels / "report.json"
        if not rep.exists():
            missing.append(p); continue
        ss, _ = se.f5.extract_strokes(cs.parse_input(f"{p},{clip},{F}/joints3d.npz,{F}/ball3d.npz,{rep}"))
        ss = [s for s in ss if s["skill"] in se.SKILLS]
        allS += ss; owner += [p] * len(ss)
    return allS, np.array(owner), missing


for labels in ("skills", "skills_optout"):
    S, pl, missing = strokes(labels)
    sk = np.array([s["skill"] for s in S]); kn = sk != "unknown"
    X = cs.feature_matrix(S, FEATS)
    med = np.array([np.nanmedian(c) for c in X[kn].T])
    Xf = np.where(np.isfinite(X), X, med); Z = (Xf - Xf[kn].mean(0)) / Xf[kn].std(0)
    lab = fcluster(linkage(Z[kn], method="ward"), K, criterion="maxclust")
    print(f"\n### labels: {labels}{' (missing: ' + ', '.join(missing) + ')' if missing else ''}")
    print(f"strokes: {len(S)} contacts, {kn.sum()} labelled, {(~kn).sum()} unknown; "
          f"ARI with stroke type {cs.adjusted_rand(lab, sk[kn]):.2f}, with player {cs.adjusted_rand(lab, pl[kn]):.2f}")
    print("labelled per player: " + ", ".join(f"{p} {int((pl[kn] == p).sum())}" for p in PLAYERS if (pl == p).any()))
    print("| cluster | n | " + " | ".join(SK) + " |\n|---|---|" + "---|" * len(SK))
    for c in range(1, K + 1):
        m = lab == c
        print(f"| {c} | {m.sum()} | " + " | ".join(str(int((sk[kn][m] == x).sum())) for x in SK) + " |")
