"""One self-contained HTML (no folder): index.html with data.js / pred07.js / balltl.js inlined and every video it can
show (balldet/, clips/ of data.js, pred07/ of pred07.js) embedded as base64 in <script type="application/octet-stream">
blocks, turned into blob: URLs only when a video is first shown (M(path)).
  python outputs/supp_clusters/build_standalone.py [out.html]      # default outputs/supp_standalone.html
"""
import base64, json, re, sys
from pathlib import Path
D = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else D.parent / "supp_standalone.html"
s = (D / "index.html").read_text()
js = lambda n: (D / n).read_text()
load = lambda n, key: (lambda t: json.loads(t[t.index("{" if key == "{" else "["):t.rindex("}" if key == "{" else "]") + 1]))(js(n))
m_ = re.search(r'const PHIDE = new Set\(\[(.*?)\]', s, re.S)                 # forecast clips the page leaves out
hidden = {f"pred07/{n}.mp4" for n in re.findall(r'"([^"]+)"', m_.group(1))} if m_ else set()
media = sorted({p["v"] for p in load("data.js", "{")["points"]} | ({x["v"] for x in load("pred07.js", "[")} - hidden)
               | set(re.findall(r'src="(balldet/[^"]+\.mp4)"', s)) | {"teaser.mp4"})
SRC = {"teaser.mp4": D.parent / "supp_clusters_extra/teaser_embed.mp4"}    # smaller re-encode for the single file
src = lambda m: SRC.get(m, D / m)
missing = [m for m in media if not src(m).exists()]
assert not missing, missing[:5]
# 1) video sources -> M(path)
s, n1 = re.subn(r'<video class="pauto" src="(balldet/[^"]+)"', r'<video class="pauto" data-msrc="\1"', s)
assert s.count('<video src="teaser.mp4"') == 1
s = s.replace('<video src="teaser.mp4"', '<video data-msrc="teaser.mp4"')
# images as data URIs (page background in the CSS, overview figure)
for img, mime in (("page_bg.jpg", "image/jpeg"), ("overview.jpg", "image/jpeg")):
    uri = f"data:{mime};base64," + base64.b64encode((D / img).read_bytes()).decode()
    assert s.count(f'"{img}"') == 1, img
    s = s.replace(f'"{img}"', f'"{uri}"')
for a, b in (("video.src = p.v;", "video.src = M(p.v);"), ("src: x.v,", "src: M(x.v),")):
    assert s.count(a) == 1, a
    s = s.replace(a, b)
# 2) inline the data scripts; media blocks go right before them (present when the page script runs)
blocks = "".join(f'<script type="application/octet-stream" id="m:{m}">{base64.b64encode(src(m).read_bytes()).decode()}</script>\n'
                 for m in media)
loader = """<script>
// embedded videos: base64 -> blob: URL on first use
const _mc = {};
function M(p) {
  if (_mc[p]) return _mc[p];
  const el = document.getElementById("m:" + p); if (!el) return p;
  const b = atob(el.textContent), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
  el.remove();
  return (_mc[p] = URL.createObjectURL(new Blob([u], { type: "video/mp4" })));
}
</script>
"""
first = '<script src="pred07.js"></script>'
assert s.count(first) == 1
s = s.replace(first, blocks + loader + first)
for n in ("pred07.js", "balltl.js", "data.js"):
    tag = f'<script src="{n}"></script>'
    assert s.count(tag) == 1, n
    s = s.replace(tag, "<script>\n" + js(n) + "</script>")
# 3) ball videos (data-msrc) get their blob URL when the page script starts
a = 'const DATA = window.STROKES, PTS = DATA.points;'
assert s.count(a) == 1
s = s.replace(a, a + '\ndocument.querySelectorAll("video[data-msrc]").forEach(v => { v.src = M(v.dataset.msrc); });')
assert "<script src=" not in s and not re.search(r'(?<![\w-])src="(clips|pred07|balldet|teaser)', s)
out.write_text(s)
raw = sum(src(m).stat().st_size for m in media)
print(f"{len(media)} videos ({raw / 1e6:.1f} MB) + {n1} ball <video> tags -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
