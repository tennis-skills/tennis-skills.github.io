"""Keep the strike-prediction clips of the strokes with the lowest ADE (mean joint error over the 0.5 s after contact,
table_agp_wilcoxon.per_stroke "mean (m)", final model eprw05e2kx<seed>): the lowest-ADE --n strokes of each set
(F, G, unseen H and I, 07_tennis cam08 player, cam19 player; default F 4, G 4, H 4, I 4, cam08 12, cam19 12). Writes pred07.js with those clips only; the other clips move to
outputs/supp_clusters_extra/pred07_rest/ (off the page, not deleted).
  python outputs/supp_clusters/select_pred_top.py [--seed 5] [--n F=4,G=4,H=4,I=4,cam08=12,cam19=12]
"""
import argparse, json, re, shutil, sys
from pathlib import Path
import numpy as np
CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "src"), str(CT / "scripts")]
import bl_common as BL  # noqa: E402
import table_agp_wilcoxon as TW  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=5); ap.add_argument("--n", default="F=4,G=4,H=4,I=4,cam08=12,cam19=12")
a = ap.parse_args()
S, OUT = CT / "outputs/strike_dataset", Path(__file__).resolve().parent
REST = CT / "outputs/supp_clusters_extra/pred07_rest"
EXTRA = [f"hi_test_{p}" for p in ("H", "I") if (S / f"hi_test_{p}" / f"pred_eprw05e2kx{a.seed}.npz").exists()]   # unseen players (pred_HI.sh)
FOLDERS = [f for f in BL.TEST["aep"] if "af07_test_07/" in f] + ["ae07_test_F", "af07_test_G"] + EXTRA
Ds, KEEP = TW.strokes(BL.TEST["aep"] + EXTRA)
NAME = lambda f: f.split("/")[-1] if "af07_test_07/" in f else f[-1]
SET = lambda f: f[-1] if "af07_test_07/" not in f else ("cam08" if "cam08_cam15" in f else "cam19")
rows = []
for f in FOLDERS:
    k = KEEP[f]; idx = np.where(k)[0]
    D = {kk: v[k] if np.ndim(v) and len(v) == len(k) else v for kk, v in Ds[f].items()}
    P = dict(np.load(S / f / f"pred_eprw05e2kx{a.seed}.npz"))
    ade = TW.per_stroke(P["det_pose"][k], P["det_launch"][k], D)["mean (m)"]
    rows += [(SET(f), f"pred07/{NAME(f)}_{i + 1:02d}.mp4", float(e), str(D["skill"][j])) for j, (i, e) in enumerate(zip(idx, ade))]
keep = []
NS = {k: int(v) for k, v in (x.split("=") for x in a.n.split(","))}
for s in ("F", "G", "H", "I", "cam08", "cam19"):
    r = sorted([x for x in rows if x[0] == s and np.isfinite(x[2])], key=lambda x: x[2])
    if s not in NS or not r: continue
    n = min(NS[s], len(r)); keep += r[:n]
    print(f"{s}: {len(r)} strokes, keep {n} (ADE {r[0][2]*100:.1f}-{r[n-1][2]*100:.1f} cm; all median {np.median([x[2] for x in r])*100:.1f} cm) "
          + ", ".join(x[3] for x in r[:n]))
order = {v: i for i, (_, v, *_) in enumerate(rows)}
keep.sort(key=lambda x: order[x[1]])
(OUT / "pred07.js").write_text("window.PRED07 = " + json.dumps([{"v": v, "set": s, "ade": round(e, 4)} for s, v, e, _ in keep]) + ";\n")
kv = {v for _, v, *_ in keep}; REST.mkdir(parents=True, exist_ok=True); moved = 0
for p in (OUT / "pred07").glob("*.mp4"):
    if f"pred07/{p.name}" not in kv:
        shutil.move(str(p), REST / p.name); moved += 1
for p in REST.glob("*.mp4"):                       # re-run with a larger --n: bring clips back
    if f"pred07/{p.name}" in kv:
        shutil.move(str(p), OUT / "pred07" / p.name)
print(f"pred07.js: {len(keep)} clips; moved {moved} others to {REST}")
