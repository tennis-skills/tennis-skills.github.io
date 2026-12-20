"""Strike prediction clips for the supplementary page: the aep test set of the final model (bl_common.TEST["aep"]: CalTennis
players F and G and EgoHumans 07_tennis 009–013; the strokes the evaluation keeps, table_agp_wilcoxon.strokes), final model eprw05e2kx<seed> (within-cluster mixup + reverse diffusion 0.5, 2000 epochs,
no ball-trajectory loss; trained on A–E + 07_tennis 001–008). No text:
  left : east camera crop, frames -30..+15 around contact (30 fps, played at half speed)
  right: the same crop faded to light grey, the ground-truth pose (our pipeline's 3D joints, the evaluation target) as a
         grey mannequin, and over +1..+15 the predicted pose as the blue mannequin (src/mesh_pose.py geometry), hip-aligned
         to the ground truth in every frame (shifted so the hip centres coincide: pose error only); predicted
         hand points pulled toward the wrist to at most the 07_tennis training players' median length, as
         outputs/pre15_vis/render_07_cards.py. A thin bar under the right panel turns blue while the model predicts.
-> pred07/<clip or F/G>_<stroke>.mp4 and pred07.js (window.PRED07 = list of {v: clip path}; 07_tennis first, then F, G)

  python outputs/supp_clusters/render_07_pred.py <task> <ntasks> [--seed 5]      # every ntasks-th stroke
  python outputs/supp_clusters/render_07_pred.py --index [--seed 5]             # pred07.js only
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "src"), str(CT / "scripts"), str(Path(__file__).resolve().parent)]
import bl_common as BL  # noqa: E402
import table_agp_wilcoxon as TW  # noqa: E402
import strike_explorer as SE  # noqa: E402
from analyze_skills import NET_X, interp_joint  # noqa: E402
from eval_drop_swaps import gap_cutoff, max_hip_step, swapped  # noqa: E402
from render_mesh_clips import FADE, PANEL_H, mesh_layer  # noqa: E402

S = CT / "outputs/strike_dataset"
OUT = Path(__file__).resolve().parent
CLIPS = [f"t{m}_{p}" for m in ("009", "010", "011", "012", "013") for p in ("cam08_cam15", "cam19_cam05")]
TAG = "eprw05e2kx"
GT_GREY, GT_ALPHA, PRED_ALPHA = "#5b6478", 0.55, 0.9
PANEL_W = 512                                                     # every clip: two PANEL_W x PANEL_H panels
BAR_H, BAR_OBS, BAR_PRED = 8, (200, 200, 200), (0xb5, 0x6d, 0x2f)     # BGR of #2f6db5

ap = argparse.ArgumentParser()
ap.add_argument("task", nargs="?", type=int, default=0)
ap.add_argument("ntasks", nargs="?", type=int, default=1)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--index", action="store_true")
ap.add_argument("--folders", default="", help="comma list of test folders instead of the aep set, e.g. hi_test_H,hi_test_I")
ap.add_argument("--from-js", action="store_true", help="render exactly the clips listed in pred07.js (aep + hi_test_*)")
ap.add_argument("--pick", default="", help="only these clips, e.g. H_03,I_12 (names as pred07/<name>.mp4)")
a = ap.parse_args()

FOLDERS = [f for f in BL.TEST["aep"] if "af07_test_07/" in f] + ["ae07_test_F", "af07_test_G"]   # 07_tennis first
if a.folders:
    FOLDERS = a.folders.split(",")
if a.from_js:
    FOLDERS += [f"hi_test_{p}" for p in ("H", "I") if (S / f"hi_test_{p}" / "strokes_eval.npz").exists()]
    _js = (OUT / "pred07.js").read_text(); a.pick = ",".join(x["v"][7:-4] for x in json.loads(_js[_js.index("["):_js.rindex("]") + 1]))
_, KEEP = TW.strokes(FOLDERS)                                # the paper's evaluated strokes
NAME = lambda f: f.split("/")[-1] if "af07_test_07/" in f else f[-1]  # t009_cam08_cam15 ... / F / G
units = [(f, int(i)) for f in FOLDERS for i in np.where(KEEP[f])[0]]
if a.pick:
    units = [(f, i) for f, i in units if f"{NAME(f)}_{i + 1:02d}" in a.pick.split(",")]


def source(f):
    """final_af07 dir, east calibration (3x4 P) and east video of a test folder."""
    if "af07_test_07/" in f:
        c = f.split("/")[-1]; take, camid = c[1:4], c.split("_")[1]
        return CT / "outputs" / c / "final_af07", CT / f"data/camera_calibration/07_tennis_{take}/{camid}/calib.json", CT / f"data/synced_clips/east_{c}.mp4"
    cfg = SE.PLAYERS[f[-1]]
    fin = "final" if f.startswith("hi_test_") else "final_af07"            # H, I: the final pipeline's outputs
    return (CT / "outputs" / cfg["player"] / fin, CT / f"data/camera_calibration/{cfg['session']}/{cfg['east']}/calib.json",
            CT / f"data/synced_clips/east_{cfg['clip']}.mp4")


if a.index:
    (OUT / "pred07.js").write_text("window.PRED07 = " + json.dumps([{"v": f"pred07/{NAME(f)}_{i + 1:02d}.mp4"} for f, i in units]) + ";\n")
    print(f"pred07.js: {len(units)} strokes"); sys.exit()

# hand lengths of the 07_tennis training players (labels, frames 0..+15), as render_07_cards.py
TRD = dict(np.load(S / "ae07_train/strokes.npz", allow_pickle=True)); _ci = int(TRD["contact_idx"])
_t = np.char.startswith(TRD["player"].astype(str), "T")
_P, _M = TRD["pose"][_t, _ci:_ci + 16], TRD["pose_mask"][_t, _ci:_ci + 16].astype(bool)
HAND = {15: (17, 19, 21), 16: (18, 20, 22)}
HAND_LEN = {(w, h): float(np.median(np.linalg.norm(_P[:, :, w] - _P[:, :, h], axis=-1)[_M[:, :, w] & _M[:, :, h]]))
            for w, hs in HAND.items() for h in hs}


def clamp_hands(Pp):
    Pp = Pp.copy()
    for (w, h), L in HAND_LEN.items():
        d = Pp[:, h] - Pp[:, w]; n = np.linalg.norm(d, axis=-1, keepdims=True)
        Pp[:, h] = Pp[:, w] + d * np.minimum(1.0, L / np.maximum(n, 1e-9))
    return Pp


cache = {}
for c, i in units[a.task::a.ntasks]:
    out = OUT / "pred07" / f"{NAME(c)}_{i + 1:02d}.mp4"
    if out.exists() and out.stat().st_size > 0:
        continue
    if c not in cache:
        D = dict(np.load(S / c / "strokes_eval.npz", allow_pickle=True))
        Fd, calp, vid = source(c); jd = np.load(Fd / "joints3d.npz")
        cal = json.loads(calp.read_text())
        cache[c] = dict(D=D, fps=float(jd["fps"]) if "fps" in jd.files else 30.0, JH={q: interp_joint(jd["joints3d"], q) for q in (23, 24)},
                        fmap={int(x["final_frame"]): int(x["east_trim_frame"]) for x in csv.DictReader(open(Fd / "frame_map.csv"))},
                        P=np.array(cal["K"]) @ np.c_[np.array(cal["R_w2c"]), np.array(cal["t_w2c"]).reshape(3)], video=vid,
                        pred=np.load(S / c / f"pred_{TAG}{a.seed}.npz")["det_pose"])
    C = cache[c]; D, Pcam = C["D"], C["P"]; ci = int(D["contact_idx"]); nw = D["pose"].shape[1]
    t = int(round(float(D["t_sec"][i]) * C["fps"]))
    hip = 0.5 * (C["JH"][23][t] + C["JH"][24][t]); fx = 1.0 if hip[0] < NET_X else -1.0
    to_c = lambda X: hip + np.asarray(X) * np.array([fx, fx, 1.0])
    gt = to_c(D["pose"][i]); gm = D["pose_mask"][i].astype(bool)                       # frames -30..+15
    gt = np.where(gm[..., None], gt, np.nan)
    pr = clamp_hands(to_c(C["pred"][i] + D["pose"][i, ci]))                             # frames +1..+15
    # hip-aligned: each predicted frame shifted so its hip centre sits on the ground truth's (pose error only, as the
    # paper's pelvis-aligned metric); frames without a ground-truth hip keep the model's own position
    ghip = 0.5 * (gt[ci + 1:ci + 16, 23] + gt[ci + 1:ci + 16, 24]); phip = 0.5 * (pr[:, 23] + pr[:, 24])
    sh = ghip - phip; pr = pr + np.where(np.isfinite(sh).all(-1, keepdims=True), sh, 0.0)[:, None]
    # one crop shape for every clip (PANEL_W x PANEL_H): centred on the ground-truth hips, height from the ground-truth
    # body's vertical extent over the window (2nd-98th percentile, so a stray joint cannot widen the crop) + margin
    proj = lambda X: (lambda h: np.where((h[:, 2:] > 0.2), h[:, :2] / h[:, 2:], np.nan))(np.c_[X.reshape(-1, 3), np.ones(X.size // 3)] @ Pcam.T)
    ug = proj(gt); ug = ug[np.isfinite(ug).all(1)]
    hc = proj(0.5 * (gt[:, 23] + gt[:, 24])); hc = hc[np.isfinite(hc).all(1)]
    v0, v1 = np.percentile(ug[:, 1], [2, 98])
    ch = (v1 - v0) * 1.35; cx, cy = np.median(hc[:, 0]), (v0 + v1) / 2
    # a player who runs sideways: widen the crop (same aspect) so the hips' whole path plus half a body height each
    # side stays in view, centred on that path
    hx0, hx1 = np.percentile(hc[:, 0], [2, 98]); need = (hx1 - hx0) + (v1 - v0)
    if need > ch * PANEL_W / PANEL_H:
        ch, cx = need * PANEL_H / PANEL_W, (hx0 + hx1) / 2
    x0, y0 = cx - ch * PANEL_W / PANEL_H / 2, cy - ch / 2
    scale = PANEL_H / ch; W = PANEL_W
    Mcrop = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    cap = cv2.VideoCapture(str(C["video"]))
    Wf, Hf = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = None
    for n in range(nw):
        k = n - ci                                                                     # frame relative to contact
        src = C["fmap"].get(t + int(round(k * C["fps"] / 30.0)))          # None: before the start of the footage
        ok = src is not None
        if ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, src); ok, img = cap.read()
        if not ok:
            img = np.zeros((Hf, Wf, 3), np.uint8)
        left = cv2.warpAffine(img, Mcrop, (W, PANEL_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(20, 20, 20))
        right = cv2.cvtColor(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * (1 - FADE) + 255 * FADE
        lay, cov = mesh_layer(gt[n], Pcam, (x0, y0), scale, (PANEL_H, W), color=GT_GREY)
        m = (GT_ALPHA * cov)[..., None]; right = right * (1 - m) + lay * m
        if k >= 1:
            lay, cov = mesh_layer(pr[k - 1], Pcam, (x0, y0), scale, (PANEL_H, W))
            m = (PRED_ALPHA * cov)[..., None]; right = right * (1 - m) + lay * m
        right = right.clip(0, 255).astype(np.uint8)
        bar = np.full((BAR_H, W, 3), BAR_PRED if k >= 1 else BAR_OBS, np.uint8)
        frame = np.concatenate([np.concatenate([left, np.full((BAR_H, W, 3), 255, np.uint8)], 0),
                                np.full((PANEL_H + BAR_H, 8, 3), 255, np.uint8), np.concatenate([right, bar], 0)], 1)
        if enc is None:
            Hh, Ww = frame.shape[:2]
            enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{Ww}x{Hh}",
                                    "-r", "15", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
                                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        enc.stdin.write(frame.tobytes())
    cap.release(); enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out}")
    print(f"{NAME(c)} stroke {i + 1} -> {out.relative_to(OUT)}", flush=True)
print(f"task {a.task}/{a.ntasks} done")
