"""Stroke clips for the supplementary page, no text: left the real camera crop, right the same crop faded to light grey
with the blue mannequin of our 3D joints (src/mesh_pose.py geometry and shading bands, #2f6db5; no body model)
drawn through the camera. Same window as the explorer clips (-0.85..+0.95 s around contact), played at half speed.
-> outputs/supp_clusters/clips/<player>/t<frame>.mp4 (the names data.js expects)

  python outputs/supp_clusters/render_mesh_clips.py <task> <ntasks_per_player>     # player task // n, every n-th stroke
  python outputs/supp_clusters/render_mesh_clips.py --preview <player> <frame>      # PNG contact sheet, no ffmpeg
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

CT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CT / "scripts"), str(CT / "src")]
import mesh_pose as MP  # noqa: E402
import strike_explorer as se  # noqa: E402

OUT = Path(__file__).resolve().parent
BLUE = "#2f6db5"
PANEL_H = 640          # each panel's height (px)
FADE = 0.5             # right panel: grey footage mixed with this much white
MESH_ALPHA = 0.92


def smooth_joints(J):
    """[N,33,4] -> [N,33,3], NaN where missing; mean over the valid frames among t-1..t+1 (less jitter)."""
    X = np.where(J[..., 3:] > 0, J[..., :3], np.nan).astype(float)
    out = X.copy()
    for t in range(len(X)):
        w = X[max(0, t - 1):t + 2]
        n = np.isfinite(w).all(-1).sum(0)
        s = np.nansum(w, 0)
        out[t] = np.where((n > 0)[:, None] & np.isfinite(X[t]).all(-1)[:, None], s / np.maximum(n, 1)[:, None], np.nan)
    return out


def mesh_layer(P, Pcam, offset, scale, size, color=BLUE):
    """Mannequin of P [33,3] (default blue) in crop pixels (crop top-left `offset` in the full frame, resized by `scale`) ->
    (BGR float layer, coverage) at `size` (h, w); the bands of mesh_pose.draw_mesh_img, filled with OpenCV."""
    Q, lab = MP.body_quads(P)
    h_, w_ = size
    lay, cov = np.zeros((h_ * 2, w_ * 2, 3), np.float32), np.zeros((h_ * 2, w_ * 2), np.float32)
    if len(Q):
        cam = -np.linalg.solve(Pcam[:, :3], Pcam[:, 3])
        n = MP._normals(Q); ctr = Q.mean(1)
        v = (cam - ctr) / np.linalg.norm(cam - ctr, axis=1, keepdims=True)
        vis = (n * v).sum(1) > 0
        Q, n, v, lab, ctr = Q[vis], n[vis], v[vis], lab[vis], ctr[vis]
        h = (np.c_[Q.reshape(-1, 3), np.ones(len(Q) * 4)] @ Pcam.T).reshape(-1, 4, 3)
        keep = (h[..., 2] > 0.2).all(1)
        h, n, v, lab, ctr = h[keep], n[keep], v[keep], lab[keep], ctr[keep]
        uv = (h[..., :2] / h[..., 2:] - np.asarray(offset, float)) * scale * 2          # 2x supersampled
        lam = np.clip((n * (.75 * v + .25 * np.array([0, 0, 1.0]))).sum(1), 0, 1)
        for _, polys in MP.bands(uv, np.linalg.norm(ctr - cam, axis=1), lab, MP._colors(color, lab, lam), eps=1.2):
            for poly, rgb in polys:
                pts = np.round(poly).astype(np.int32)
                cv2.fillPoly(lay, [pts], (float(rgb[2]) * 255, float(rgb[1]) * 255, float(rgb[0]) * 255), lineType=cv2.LINE_AA)
                cv2.fillPoly(cov, [pts], 1.0, lineType=cv2.LINE_AA)
    return cv2.resize(lay, (w_, h_), interpolation=cv2.INTER_AREA), cv2.resize(cov, (w_, h_), interpolation=cv2.INTER_AREA)


class Player:
    def __init__(self, pid):
        self.pid, cfg = pid, se.PLAYERS[pid]
        se.MODE = "compact"
        strokes, meta = se.extract(pid)
        self.by_t, self.fps = {int(s["t"]): s for s in strokes}, meta["fps"]
        F = se.final_dir(pid)
        self.J = np.load(F / "joints3d.npz")["joints3d"]
        self.fmap = list(csv.DictReader(open(F / "frame_map.csv")))
        self.video = CT / f"data/synced_clips/east_{cfg['clip']}.mp4"
        cap = cv2.VideoCapture(str(self.video))
        self.wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        self.P = se.load_calib(CT / f"data/camera_calibration/{cfg['session']}/{cfg['east']}/calib.json", self.wh)["P"]

    def frames(self, t):
        """Yield (left, right) BGR panels for the stroke with contact at final frame t."""
        T = len(self.J)
        idx = list(range(max(0, t - round(se.PRE_S * self.fps)), min(T - 1, t + round(se.POST_S * self.fps)) + 1))
        Js = smooth_joints(self.J[idx])
        h = np.c_[Js.reshape(-1, 3), np.ones(Js.shape[0] * 33)] @ self.P.T
        uv = h[:, :2] / h[:, 2:]
        uv = uv[np.isfinite(uv).all(1) & (h[:, 2] > 0.2)]
        (x0, y0), (x1, y1) = uv.min(0) - (70, 90), uv.max(0) + (70, 50)          # body over the whole window + margin
        if (x1 - x0) < 0.62 * (y1 - y0):                                          # not too narrow
            c = (x0 + x1) / 2; x0, x1 = c - 0.31 * (y1 - y0), c + 0.31 * (y1 - y0)
        x0, y0 = int(max(0, x0)), int(max(0, y0)); x1, y1 = int(min(self.wh[0], x1)), int(min(self.wh[1], y1))
        scale = PANEL_H / (y1 - y0)
        W = int(round((x1 - x0) * scale)) // 2 * 2
        cap = cv2.VideoCapture(str(self.video))
        cur = None
        for n, f in enumerate(idx):
            want = int(self.fmap[f]["east_trim_frame"])
            if want != cur:
                cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            ok, img = cap.read()
            cur = want + 1
            if not ok:
                img = np.zeros((self.wh[1], self.wh[0], 3), np.uint8)
            left = cv2.resize(img[y0:y1, x0:x1], (W, PANEL_H), interpolation=cv2.INTER_AREA)
            grey = cv2.cvtColor(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
            right = grey * (1 - FADE) + 255 * FADE
            lay, cov = mesh_layer(Js[n], self.P, (x0, y0), scale, (PANEL_H, W))
            m = (MESH_ALPHA * cov)[..., None]
            right = (right * (1 - m) + lay * m).clip(0, 255).astype(np.uint8)
            yield left, right
        cap.release()

    def render(self, t, out):
        out.parent.mkdir(parents=True, exist_ok=True)
        enc = None
        for left, right in self.frames(t):
            frame = np.concatenate([left, np.full((PANEL_H, 8, 3), 255, np.uint8), right], 1)
            if enc is None:
                H, W = frame.shape[:2]
                enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                        "-r", f"{self.fps / 2:.4f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
                                        "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
            enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {out}")


if __name__ == "__main__":
    if sys.argv[1] == "--preview":
        pl, t = Player(sys.argv[2]), int(sys.argv[3])
        fr = list(pl.frames(t))
        pick = np.linspace(0, len(fr) - 1, 6).astype(int)
        rows = [np.concatenate([fr[k][0], np.full((PANEL_H, 8, 3), 255, np.uint8), fr[k][1]], 1) for k in pick]
        sheet = np.concatenate([np.concatenate(rows[:3], 1), np.concatenate(rows[3:], 1)], 0)
        p = OUT / "logs" / f"preview_{pl.pid}_{t}.jpg"
        cv2.imwrite(str(p), cv2.resize(sheet, (sheet.shape[1] // 3, sheet.shape[0] // 3), interpolation=cv2.INTER_AREA))
        print(p)
        sys.exit()
    task, per = int(sys.argv[1]), int(sys.argv[2])
    pid, part = list(se.PLAYERS)[task // per], task % per
    d = (OUT / "data.js").read_text()
    D = json.loads(d[d.index("=") + 1:].strip().rstrip(";"))
    want = sorted({p["v"] for p in D["points"] if p["p"] == pid})[part::per]
    pl = Player(pid)
    for v in want:
        out = OUT / v
        if out.exists() and out.stat().st_size > 0:
            continue
        pl.render(int(Path(v).stem[1:]), out)
        print(f"{pid} -> {v}", flush=True)
    print(f"{pid} part {part}/{per}: {len(want)} clips done")
