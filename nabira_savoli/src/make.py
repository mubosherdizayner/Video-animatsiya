import json, os, re, sys, functools, subprocess, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.signal import butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); WORK = os.path.join(ROOT, "work")
SPEC = json.load(open(os.path.join(HERE, "spec.json"))); LOOK = json.load(open(os.path.join(HERE, "look.json")))
TIM = json.load(open(os.path.join(WORK, "words.json")))
W, H = (int(v) for v in os.environ.get("SIZE", "%dx%d" % tuple(SPEC["output"]["resolution"])).split("x"))
FPS = int(os.environ.get("FPS", SPEC["output"]["fps"])); S = W / 1080
FONT = os.path.join(ROOT, "fonts", "Nunito.ttf")
hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
GOLD, GOLD_L, DGREEN, CREAM, BROWN, YELLOW = map(hexc, ("#C9A24A", "#F3DC8E", "#1F3B2F", "#F4EDDF", "#2A2116", "#F2C14E"))
VIG = {"golden": 0.30, "sepia": 0.42, "cold": 0.52}
cv2.setNumThreads(1)

fr = lambda t: int(round(t * FPS))
norm = lambda w: re.sub(r"[^a-z]", "", w.lower())
uz = lambda s: re.sub(r"([oOgG])'", "\\1ʻ", s).replace("'", "ʼ")
smooth = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
ease_out = lambda u, p=3: 1 - (1 - np.clip(u, 0, 1)) ** p
ease_back = lambda u: (lambda v: 1 + 2.2 * (v - 1) ** 3 + 1.2 * (v - 1) ** 2)(np.clip(u, 0, 1))

AUDIO_DUR = TIM["audio_dur"]; VOICE_END = fr(AUDIO_DUR); TOTAL = fr(AUDIO_DUR + SPEC["output"]["end_card_s"])
KEYS = {norm(k) for k in SPEC["subtitles"]["key_words"]}
WORDS = [dict(w, f0=fr(w["start"]), txt=uz(re.sub(r"[.,:;!—]+$", "", w["raw"])), key=norm(w["raw"]) in KEYS) for w in TIM["words"]]
for a, b in zip(WORDS, WORDS[1:] + [None]):
    a["f1"] = max(a["f0"] + 1, min(b["f0"] if b else 10 ** 9, fr(a["end"] + 0.25)))

def word(scene, spec):
    hits = [w for w in WORDS if w["scene"] == scene and norm(w["raw"]) == norm(spec.split("(")[0])]
    return hits[1 if "second" in spec else 0]

def timeline():
    sc = SPEC["scenes"]
    starts = [0 if i == 0 else word(s["id"], s["text"].split()[0])["f0"] if s["text"] else VOICE_END for i, s in enumerate(sc)]
    shots = []
    for i, s in enumerate(sc):
        subs = s.get("shots") or [{"image": s.get("image"), "camera": s.get("camera", "")}]
        f0s = [starts[i]] + [word(s["id"], x["at_word"])["f0"] for x in subs[1:]] + [starts[i + 1] if i + 1 < len(sc) else TOTAL]
        for k, x in enumerate(subs):
            vis = (s.get("visual", "") + " " if k == 0 else "") + x.get("visual", "")
            shots.append(dict(scene=s["id"], image=x.get("image"), cam=x.get("camera", ""), vis=vis, f0=f0s[k], f1=f0s[k + 1]))
    return shots, [(s["id"], starts[i], starts[i + 1] if i + 1 < len(sc) else TOTAL) for i, s in enumerate(sc)]
SHOTS, SEGS = timeline()
shot_index = lambda n: max(i for i, s in enumerate(SHOTS) if s["f0"] <= n)

# ---------- cached assets ----------
def premul(im):
    a = np.asarray(im.convert("RGBA"), np.float32) / 255; a[..., :3] *= a[..., 3:]; return a

@functools.lru_cache(None)
def font(size, style="Black"):
    f = ImageFont.truetype(FONT, int(size)); f.set_variation_by_name(style); return f

@functools.lru_cache(None)
def src(name, grade):
    a = cv2.imread(os.path.join(ROOT, "frames", name + ".jpg"))[..., ::-1].astype(np.float32) / 255
    lum = (a @ np.float32([0.299, 0.587, 0.114]))[..., None]
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    hero = np.clip(1 - np.abs(hsv[..., 0] - 152) / 26, 0, 1) * np.clip((hsv[..., 1] - 0.18) / 0.2, 0, 1)
    hero = cv2.GaussianBlur(hero, (0, 0), 1.2)[..., None] * (grade != "sepia")
    if grade == "golden": o = a * [1.05, 1.0, 0.85] + [0.025, 0.012, 0]; k = 0.88
    elif grade == "sepia": o = 0.28 * a + 0.72 * (lum * [1.07, 0.93, 0.72] + [0.06, 0.04, 0.02]); k = 1.0
    else: o = np.clip(a * [0.76, 0.92, 1.14], 0, 1) ** 1.2; k = 0.82
    lo = (o @ np.float32([0.299, 0.587, 0.114]))[..., None]; o = lo + (o - lo) * k
    boost = (lum + (a - lum) * 1.22) * (0.9 if grade == "cold" else 1.02)
    return np.ascontiguousarray(np.clip((o * (1 - hero) + boost * hero) * 255 + 0.5, 0, 255).astype(np.uint8))

@functools.lru_cache(None)
def radial(inner, power=1.0):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)) / np.sqrt(2)
    return (smooth((r - inner) / (1 - inner)) ** power)[..., None].astype(np.float32)

vignette = functools.lru_cache(None)(lambda k: 1 - k * radial(0.3, 1.2))

@functools.lru_cache(None)
def grain(i):
    g = np.random.default_rng(500 + i).standard_normal((H, W)).astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), 0.7 * S)[..., None]

@functools.lru_cache(None)
def blob(n=96, sigma=0.36):
    y, x = np.mgrid[:n, :n].astype(np.float32); r = np.hypot(x - n / 2 + .5, y - n / 2 + .5) / (n / 2)
    g = np.exp(-0.5 * (r / sigma) ** 2) * smooth((1 - r) / 0.25)
    return np.dstack([g, g, g, g]).astype(np.float32)

def lowfreq(shape, cells, seed):
    g = np.random.default_rng(seed).random((cells, int(cells * shape[1] / shape[0]) + 1)).astype(np.float32)
    return cv2.resize(g, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)

def uz_layout(txt, f):
    x, out = 0.0, []
    for piece in filter(None, re.split(r"([ʻʼ])", txt)):
        tight = piece in "ʻʼ"; out.append((x - 0.07 * f.size * tight, piece)); x += f.getlength(piece) - 0.17 * f.size * tight
    return out, x

def uz_text(d, xy, txt, f, **kw):
    for x, piece in uz_layout(txt, f)[0]: d.text((xy[0] + x, xy[1]), piece, font=f, **kw)

def supersampled(w, h, draw, ss=2):
    im = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0)); draw(ImageDraw.Draw(im), ss)
    return premul(im.resize((w, h), Image.LANCZOS))

@functools.lru_cache(None)
def word_sprite(txt, key):
    size = 116 * S; f = font(size); st = round(size * 0.095); maxw = SPEC["subtitles"]["max_w"] * W
    tw = uz_layout(txt, f)[1] + 2 * st
    if tw > maxw: size *= maxw / tw; f = font(size); st = round(size * 0.095)
    _, t, _, b = f.getbbox(txt, stroke_width=st); pad = int(24 * S)
    w, h = int(uz_layout(txt, f)[1] + 2 * st + 2 * pad), b - t + 2 * pad; xy = (pad + st, pad - t)
    sh = Image.new("RGBA", (w, h)); uz_text(ImageDraw.Draw(sh), (xy[0], xy[1] + 7 * S), txt, f, fill=(10, 25, 18, 150), stroke_width=st, stroke_fill=(10, 25, 18, 150))
    im = sh.filter(ImageFilter.GaussianBlur(7 * S))
    fill = tuple(int(c * 255) for c in (YELLOW if key else (1, 1, 1)))
    uz_text(ImageDraw.Draw(im), xy, txt, f, fill=fill, stroke_width=st, stroke_fill=tuple(int(c * 255) for c in DGREEN))
    return premul(im)

@functools.lru_cache(None)
def plane_sprite():
    w, h = int(230 * S), int(140 * S)
    def draw(d, s):
        p = lambda pts: [(x * w / 170 * s, y * h / 104 * s) for x, y in pts]
        ol = dict(outline=(59, 42, 30, 255), width=max(2, int(3 * S * s)))
        d.polygon(p([(6, 58), (166, 48), (52, 74)]), fill=(222, 208, 180, 255), **ol)
        d.polygon(p([(4, 8), (166, 48), (40, 54)]), fill=tuple(int(c * 255) for c in CREAM) + (255,), **ol)
        d.line(p([(40, 54), (166, 48)]), fill=tuple(int(c * 255) for c in GOLD) + (255,), width=int(4 * S * s))
    return supersampled(w, h, draw)

@functools.lru_cache(None)
def dot_sprite(r):
    n = int(2 * r + 4)
    return supersampled(n, n, lambda d, s: d.ellipse([2 * s, 2 * s, (n - 2) * s, (n - 2) * s], fill=(226, 40, 34, 255)), 4)

@functools.lru_cache(None)
def screen_mask(w, h, rad):
    return supersampled(w, h, lambda d, s: d.rounded_rectangle([0, 0, w * s - 1, h * s - 1], rad * s, fill=(255, 255, 255, 255)), 4)

@functools.lru_cache(None)
def photo_sprite():
    a = src("F07", "sepia").astype(np.float32) / 255; ih, iw = a.shape[:2]; b = int(0.05 * iw)
    paper = 0.93 + 0.07 * lowfreq((ih + 2 * b, iw + 2 * b), 9, 7)[..., None] + 0.03 * np.random.default_rng(8).standard_normal((ih + 2 * b, iw + 2 * b, 1)).astype(np.float32)
    canvas = np.ones((ih + 2 * b, iw + 2 * b, 3), np.float32) * CREAM
    canvas[b:b + ih, b:b + iw] = a * 0.9 + 0.07
    rgba = np.dstack([np.clip(canvas * paper, 0, 1), np.ones(canvas.shape[:2], np.float32)])
    return rgba * screen_mask(iw + 2 * b, ih + 2 * b, 6)[..., 3:]

@functools.lru_cache(None)
def photo_shadow():
    p = photo_sprite(); pad = 60; m = np.zeros((p.shape[0] + 2 * pad, p.shape[1] + 2 * pad), np.float32)
    m[pad:-pad, pad:-pad] = p[..., 3]; m = cv2.GaussianBlur(m, (0, 0), 16) * 0.6
    return np.dstack([m * 0, m * 0, m * 0, m]), pad

@functools.lru_cache(None)
def wood():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    n = lowfreq((H, W), 6, 3) * 60 * S
    v = 0.5 + 0.5 * np.sin((y + n) / (9 * S) + 3 * lowfreq((H, W), 3, 4))
    plank = (np.abs(((y + 40 * S) % (420 * S)) - 2 * S) < 3 * S)
    c = (0.15 + 0.07 * v[..., None]) * np.float32([1.0, 0.64, 0.38]) * (1 - 0.6 * plank[..., None])
    return (c * (0.9 + 0.2 * lowfreq((H, W), 12, 5)[..., None])).astype(np.float32)

@functools.lru_cache(None)
def card_assets():
    sc = SPEC["scenes"][-1]["end_card"]
    l1 = sc["line1"].replace("[N]", str(sc["donors"])) if sc["donors"] else sc["line1_no_count"]
    assert "[N]" not in l1
    cw = int(0.84 * W); pad = int(64 * S); lines = []
    for txt, size, style in ((uz(l1), 58 * S, "Black"), (uz(sc["line2"]), 44 * S, "Bold")):
        f, cur = font(size, style), ""
        for wd in txt.split():
            if uz_layout((cur + " " + wd).strip(), f)[1] > cw - 2 * pad: lines.append((cur, f)); cur = wd
            else: cur = (cur + " " + wd).strip()
        lines += [(cur, f), ("", None)]
    lines = lines[:-1]; lh = [int((f.size if f else 26 * S) * 1.3) for _, f in lines]; ch = sum(lh) + 2 * pad
    y, x = np.mgrid[0:ch, 0:cw].astype(np.float32)
    m = 0.5 - 0.5 * np.cos(2 * np.pi * (0.55 * x / cw + 0.45 * y / ch) * 1.1 + 0.8)
    rgb = GOLD + (GOLD_L - GOLD) * m[..., None]
    shape = screen_mask(cw, ch, int(38 * S))
    txt = Image.new("RGBA", (cw, ch)); d = ImageDraw.Draw(txt); yy = pad
    d.rounded_rectangle([14 * S, 14 * S, cw - 14 * S, ch - 14 * S], int(28 * S), outline=(150, 112, 40, 200), width=max(2, int(3 * S)))
    for (s, f), h in zip(lines, lh):
        if f: uz_text(d, (cw / 2 - uz_layout(s, f)[1] / 2, yy + h / 2), s, f, fill=tuple(int(c * 255) for c in BROWN), anchor="lm")
        yy += h
    t = premul(txt); card = np.dstack([rgb * (1 - t[..., 3:]) + t[..., :3], np.ones((ch, cw), np.float32)]) * shape[..., 3:]
    sp = int(50 * S); sm = np.zeros((ch + 2 * sp, cw + 2 * sp), np.float32); sm[sp:-sp, sp:-sp] = shape[..., 3]
    sm = cv2.GaussianBlur(sm, (0, 0), 20 * S) * 0.55
    yy, xx = np.mgrid[0:int(H * 1.08), 0:int(W * 1.08)].astype(np.float32)
    jag = (lowfreq(yy.shape, 40, 9) - 0.5) * 14 * S
    tx, ty = ((xx + jag) % (180 * S)) / (180 * S) - 0.5, (yy % (300 * S)) / (300 * S) - 0.5
    dmd = np.abs(tx) * 2 + np.abs(ty) * 2
    pat = ((dmd * 3.2) % 1 < 0.5) * (dmd < 1)
    bg = DGREEN * (1 + 0.16 * pat[..., None]) + GOLD * 0.025 * pat[..., None]
    return card, (np.dstack([sm * 0, sm * 0, sm * 0, sm]), sp), bg.astype(np.float32)

# ---------- drawing helpers ----------
def T(scale=1.0, rot=0.0, src_pt=(0, 0), dst_pt=(0, 0)):
    a = np.deg2rad(rot); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32) * scale
    return np.hstack([R, (np.float32(dst_pt) - R @ np.float32(src_pt))[:, None]]).astype(np.float32)

def blit(dst, spr, M, k=1.0, mode="over", tint=None, interp=cv2.INTER_LINEAR):
    h, w = spr.shape[:2]
    c = np.float32([[-1, -1], [w, -1], [-1, h], [w, h]]) @ M[:, :2].T + M[:, 2]
    x0, y0 = np.maximum(np.floor(c.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(c.max(0)).astype(int) + 1, (dst.shape[1], dst.shape[0]))
    if x1 <= x0 or y1 <= y0 or k <= 0: return
    Mb = M.copy(); Mb[:, 2] -= (x0, y0)
    p = np.clip(cv2.warpAffine(spr, Mb, (int(x1 - x0), int(y1 - y0)), flags=interp), 0, 1)
    rgb = p[..., :3] * (tint if tint is not None else 1); roi = dst[y0:y1, x0:x1]
    if mode == "add": roi += rgb * k
    else: roi *= 1 - p[..., 3:] * k; roi += rgb * k

def view(hw, focus, z, pan=0.0, off=(0, 0), out=(W, H), center=None):
    ih, iw = hw; ow, oh = out; s = max(ow / iw, oh / ih) * z; hx, hy = ow / 2 / s, oh / 2 / s
    C = np.float64(center if center is not None else (iw / 2, ih / 2)); F = np.float64(focus)
    c = F - (F - C) / z + np.float64(off) / s
    c[0] += pan * max(0.0, iw / 2 - hx) * 0.9
    c = np.clip(c, [hx, hy], [iw - hx, ih - hy])
    return np.float32([[s, 0, ow / 2 - s * c[0] + 0.5 * s - 0.5], [0, s, oh / 2 - s * c[1] + 0.5 * s - 0.5]])

def camera(sh, n):
    c = sh["cam"]; L = max(1, sh["f1"] - sh["f0"] - 1); k = n - sh["f0"]; u = min(1.0, k / L); t = n / FPS
    m = re.search(r"(\d\.\d+) to (\d\.\d+)", c); pan = (1 if "right" in c else -1) if "pan" in c else 0
    z0, z1 = map(float, m.groups()) if m else ((1.1, 1.1) if pan else (1.0, 1.07 if "push" in c else 1.0))
    d = re.search(r"in (\d+) frames|in ([\d.]+) s", c)
    dur = (int(d[1]) if d[1] else fr(float(d[2]))) if d else (10 if "fast" in c else 0)
    z = z0 + (z1 - z0) * ease_out(k / dur) + 0.02 * max(0, k - dur) / L if dur else z0 + (z1 - z0) * u
    off = np.zeros(2)
    if "handheld" in c:
        off += np.float64([np.sin(t * 1.9) + 0.5 * np.sin(t * 3.7), 0.8 * np.sin(t * 1.3) + 0.4 * np.sin(t * 2.9)]) * 5 * S * smooth((z - 1) / 0.03)
    sk = re.search(r"(\d+)-frame soft shake on '([^']+)'", c)
    if sk and 0 <= (j := n - word(sh["scene"], sk[2])["f0"]) < int(sk[1]):
        off += np.random.default_rng(j).uniform(-1, 1, 2) * 10 * S * (1 - j / int(sk[1]))
    return z, pan * (2 * u - 1), off

def flick(n, i):
    t = n / FPS; r = np.random.default_rng(1000 + 7 * n + i).random()
    return 0.82 + 0.1 * np.sin(t * 13.7 + i) * np.sin(t * 3.1 + 2 * i) + 0.08 * (r - 0.5) - 0.22 * (r > 0.94)

def glows(img, lk, M, n, grade, grow=0.0):
    for i, (x, y, r) in enumerate(lk.get("glow", [])):
        k = 0.3 * flick(n, i) if grade == "cold" else 0.16 * (0.85 + 0.15 * np.sin(n / FPS * 2.4 + i))
        col = np.float32([0.55, 0.78, 1.0] if grade == "cold" else [0.9, 0.95, 1.0])
        rad = r * M[0, 0] * (1 + 9 * grow ** 2)
        blit(img, blob(), T(2 * rad / 96, 0, (48, 48), M @ [x, y, 1]), k + 0.7 * grow, "add", col)

def motes(img, count, seed, n):
    t = n / FPS; P = np.random.default_rng(seed).random((count, 6))
    for p in P:
        x = (p[0] * W + (p[1] - 0.5) * 40 * S * t + 14 * S * np.sin(0.7 * t + 6 * p[2])) % W
        y = (p[3] * H - (10 + 16 * p[4]) * S * t) % H
        r = (3 + 7 * p[5]) * S; a = 0.25 + 0.3 * np.sin(1.3 * t + 9 * p[2]) ** 2
        blit(img, blob(), T(2 * r / 96, 0, (48, 48), (x, y)), a, "add", np.float32([1.0, 0.88, 0.62]))

def burst(img, M, pt, j):
    age = j / FPS
    if not 0 <= age < 0.8: return
    for p in np.random.default_rng(42).random((26, 4)):
        ang = np.pi * (1.05 + 0.9 * p[0]); v = (520 + 900 * p[1]) * S; dist = v * (1 - np.exp(-4 * age)) / 4
        c = M @ [pt[0] + (p[2] - 0.5) * 160, pt[1], 1] + dist * np.array([np.cos(ang), 0.7 * np.sin(ang)])
        r = (40 + 120 * age) * S * (0.6 + 0.8 * p[3])
        blit(img, blob(96, 0.55), T(2 * r / 96, 0, (48, 48), c), 0.95 * (1 - age / 0.8) ** 1.2, "over", np.float32([0.97, 0.92, 0.8]))

def insert(img, lk, M, n):
    a = src(lk["insert"]["image"], "cold"); q = np.float32(lk["screen"]); qo = q @ M[:, :2].T + M[:, 2]
    ph = 2 * np.pi * n / FPS / 1.2; x0, y0, x1, y1 = lk["insert"]["box"]; zz = 1 + 0.05 * (0.5 - 0.5 * np.cos(ph))
    cx, cy = (x0 + x1) / 2 + 4 * np.sin(5 * ph), (y0 + y1) / 2 + 3 * np.sin(7 * ph)
    hw, hh = (x1 - x0) / 2 / zz, (y1 - y0) / 2 / zz
    box = np.float32([[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]])
    bx0, by0 = np.floor(qo.min(0)).astype(int) - 2; bx1, by1 = np.ceil(qo.max(0)).astype(int) + 2
    Hm = np.float64([[1, 0, -bx0], [0, 1, -by0], [0, 0, 1]]) @ cv2.getPerspectiveTransform(box, qo)
    patch = cv2.warpPerspective(a, Hm, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255
    mw, mh = int(q[1, 0] - q[0, 0]), int(q[2, 1] - q[1, 1]); Mm = M.copy(); Mm[:, 2] = M @ [q[0, 0], q[0, 1], 1] - (bx0, by0)
    mask = cv2.warpAffine(screen_mask(mw, mh, 10)[..., 3], Mm, (bx1 - bx0, by1 - by0), flags=cv2.INTER_LINEAR)[..., None]
    roi = img[by0:by1, bx0:bx1]; roi += (patch * (0.9 + 0.1 * flick(n, 3)) - roi) * mask
    r = 6; blit(img, dot_sprite(r), T(M[0, 0], 0, (r + 2, r + 2), M @ [q[1, 0] - 16, q[1, 1] + 16, 1]), 0.7 + 0.3 * np.sin(2 * np.pi * n / FPS))

def plane(img, sh, M, n):
    w = word(sh["scene"], re.search(r"on '([^']+)'", sh["vis"])[1]); k = n - w["f0"]
    if k < 0: return
    u = k / (0.8 * FPS); p0 = M @ [*LOOK[sh["image"]]["finger"], 1]; p1 = np.float32([W + 500 * S, p0[1] - 0.8 * (W + 500 * S - p0[0])])
    path = lambda q: p0 + (p1 - p0) * q + np.float32([-0.3, -1]) * 60 * S * np.sin(np.pi * q)
    q = u ** 3.2; pos = path(q); d = path(q + 0.02) - pos
    spr = plane_sprite(); sc = ease_back((k + 1) / 4) * (1 - 0.15 * q)
    blit(img, spr, T(sc, np.degrees(np.arctan2(d[1], d[0])), (spr.shape[1] * 0.3, spr.shape[0] * 0.5), pos)); return pos - p0

# ---------- shot renderers ----------
def plain(sh, n, grade):
    lk = LOOK[sh["image"]]; ne = min(n, sh["f1"] - 7) if "freezes" in sh["vis"] else n
    a = src(sh["image"], grade); M = view(a.shape[:2], lk["focus"], *camera(sh, ne))
    img = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    glows(img, lk, M, ne, grade, smooth((n - sh["f1"] + 7) / 6) if any("grows into" in s["vis"] and s["f0"] == sh["f1"] for s in SHOTS) else 0)
    if "insert" in lk: insert(img, lk, M, ne)
    if "burst" in lk: burst(img, M, lk["burst"], n - word(sh["scene"], re.search(r"on '([^']+)'", sh["cam"])[1])["f0"])
    if "paper airplane" in sh["vis"]: plane(img, sh, M, n)
    if lk.get("motes"): motes(img, lk["motes"], int(sh["image"][1:]), ne)
    return img

def split(sh, n):
    img = np.empty((H, W, 3), np.float32); pw = (W - round(6 * S)) // 2; z = 1 + 0.04 * (n - sh["f0"]) / max(1, sh["f1"] - sh["f0"] - 1)
    for side, name in enumerate(("F08", "F09")):
        lk = LOOK[name]; a = src(name, "cold"); ih = a.shape[0]
        M = view(a.shape[:2], (lk["crop_x"], ih / 2), z, off=((2 * side - 1) * 14 * S * (z - 1) / 0.04, 0), out=(pw, H), center=(lk["crop_x"], ih / 2))
        panel = cv2.warpAffine(a, M, (pw, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
        glows(panel, lk, M, n, "cold"); img[:, side * (W - pw):side * (W - pw) + pw] = panel
    img[:, pw:W - pw] = (0.04, 0.06, 0.08)
    return img

def photo(sh, n):
    img = wood().copy(); k = n - sh["f0"]; z, _, _ = camera(sh, n); spr = photo_sprite(); sh_spr, pad = photo_shadow()
    ih, iw = spr.shape[0] - 2 * int(0.05 * 768), spr.shape[1] - 2 * int(0.05 * 768)
    sc, rot = max(W / iw, H / ih) * 0.86 * z, -2 * smooth(k / 8)
    ctr = (spr.shape[1] / 2, spr.shape[0] / 2)
    blit(img, sh_spr, T(sc, rot, (ctr[0] + pad, ctr[1] + pad), (W / 2 + 12 * S, H / 2 + 20 * S)))
    blit(img, spr, T(sc, rot, ctr, (W / 2, H / 2)), interp=cv2.INTER_CUBIC)
    return img + (1 - img) * 0.8 * (1 - k / 6) ** 2 if k < 6 else img

def endcard(sh, n):
    k = n - sh["f0"]; t = k / FPS; card, (shd, sp), bg = card_assets()
    img = cv2.warpAffine(bg, T(1 + 0.03 * t / 3.6, 0.2 * t, (bg.shape[1] / 2, bg.shape[0] / 2), (W / 2, H / 2)), (W, H), flags=cv2.INTER_LINEAR) * vignette(0.45)
    y = H + card.shape[0] / 2 + 40 * S + (0.47 * H - H - card.shape[0] / 2 - 40 * S) * ease_back(t / 0.7) + 5 * S * np.sin(2 * np.pi * t / 2.4) * smooth((t - 0.7) / 0.4)
    c = card.copy(); hh, ww = c.shape[:2]
    if 1.1 < t < 2.2:
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        band = np.exp(-(((xx + 0.6 * yy) / (ww + 0.6 * hh)) - (-0.2 + 1.4 * (t - 1.1) / 1.1)) ** 2 / 0.003)
        c[..., :3] += band[..., None] * c[..., 3:] * 0.5
    blit(img, shd, T(1, 0, (ww / 2 + sp, hh / 2 + sp), (W / 2, y + 18 * S)))
    blit(img, c, T(1, 0, (ww / 2, hh / 2), (W / 2, y)))
    if k < 7: prev = SHOTS[shot_index(sh["f0"] - 1)]; img = render(prev, prev["f1"] - 1) * (1 - (k + 1) / 8) + img * ((k + 1) / 8)
    return img

def render(sh, n):
    v = sh["vis"]
    if sh["image"] is None: return endcard(sh, n)
    if "split screen" in v: img, g = split(sh, n), "cold"
    elif "photograph" in v: img, g = photo(sh, n), "sepia"
    else:
        g = LOOK[sh["image"]]["grade"]; img = plain(sh, n, g); k = n - sh["f0"]
        if "snaps" in v and k < 3: img = plain(sh, n, "sepia") * (1 - k / 3) + img * (k / 3)
    img *= vignette(VIG[g])
    if g == "sepia": img += grain(n % 8) * 0.03
    return img

def frame(n):
    i = shot_index(n); sh = SHOTS[i]; k = n - sh["f0"]; v = sh["vis"]; img = render(sh, n)
    if "wipe" in v and k < 8:
        prev = render(SHOTS[i - 1], SHOTS[i - 1]["f1"] - 1); fe = 120 * S; e = (k + 1) / 9 * (W + 2 * fe) - fe
        x = np.arange(W, dtype=np.float32); a = smooth((e - x) / fe + 0.5)[None, :, None]
        img = prev + (img - prev) * a + 0.35 * np.exp(-((x - e) / (45 * S)) ** 2)[None, :, None]
    if "white flash" in v and k < 9: img += (1 - img) * (1 - k / 9) ** 2
    if i + 1 < len(SHOTS) and "grows into" in SHOTS[i + 1]["vis"] and n >= sh["f1"] - 6:
        img += (1 - img) * ((n - sh["f1"] + 7) / 6) ** 2 * 0.85
    if "freezes" in v and (j := n - sh["f1"] + 6) >= 0: img += (1 - img) * radial(0.42, 1.3) * 0.75 * np.exp(-((j - 1) / 1.8) ** 2)
    sub = [w for w in WORDS if w["f0"] <= n < w["f1"]]
    if sub and sh["image"]:
        w = sub[-1]; spr = word_sprite(w["txt"], w["key"]); kk = n - w["f0"]
        blit(img, spr, T(0.86 + 0.14 * ease_back((kk + 1) / 4), 0, (spr.shape[1] / 2, spr.shape[0] / 2), (W / 2, SPEC["subtitles"]["center_y"] * H)))
    return np.clip(img * 255 + 0.5 + grain(n % 8) * 0.5, 0, 255).astype(np.uint8)

# ---------- render / encode ----------
def seg_path(sid): return os.path.join(WORK, "seg_%02d.mp4" % sid)

def render_seg(seg):
    sid, f0, f1 = seg; tmp = seg_path(sid) + ".part.mp4"; t0 = time.time()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", tmp], stdin=subprocess.PIPE)
    for n in range(f0, f1):
        p.stdin.write(frame(n).tobytes())
        if (n - f0) % 30 == 0: log(f"seg {sid}: {n - f0}/{f1 - f0}")
    p.stdin.close(); assert p.wait() == 0; os.replace(tmp, seg_path(sid))
    log(f"seg {sid} done {f1 - f0} frames in {time.time() - t0:.1f}s"); return sid

def log(s):
    with open(os.path.join(WORK, "render.log"), "a") as f: f.write(time.strftime("%H:%M:%S ") + s + "\n")

def render_all(force=()):
    from multiprocessing import Pool
    todo = sorted([s for s in SEGS if s[0] in force or not os.path.exists(seg_path(s[0]))], key=lambda s: s[1] - s[2])
    with Pool(os.cpu_count()) as pool:
        for sid in pool.imap_unordered(render_seg, todo): print("segment", sid, "ok", flush=True)
    lst = os.path.join(WORK, "segs.txt"); open(lst, "w").write("".join(f"file '{seg_path(s[0])}'\n" for s in SEGS))
    vid = os.path.join(WORK, "video.mp4"); out = os.path.join(ROOT, "nabira_savoli.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", vid], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", vid, "-i", os.path.join(WORK, "mix.wav"), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
    print(out)

def keys():
    pts = [0] + [(s["f0"] + s["f1"]) // 2 for s in SHOTS] + [word(11, "yuboring")["f0"] + d for d in (0, 6, 14)] + [s["f0"] for s in SHOTS[1:]]
    pts = sorted(set(pts)); ims = []
    for n in pts:
        t0 = time.time(); f = frame(n); print(n, "%.0f ms" % ((time.time() - t0) * 1000), flush=True)
        Image.fromarray(f).save(os.path.join(WORK, "keys", "k%04d.png" % n)); ims.append((n, Image.fromarray(f).resize((W // 4, H // 4), Image.LANCZOS)))
    for g in range(0, len(ims), 8):
        sheet = Image.new("RGB", (8 * (W // 4 + 6), H // 4 + 30), "white")
        for j, (n, im) in enumerate(ims[g:g + 8]):
            sheet.paste(im, (j * (W // 4 + 6), 30)); ImageDraw.Draw(sheet).text((j * (W // 4 + 6) + 4, 6), f"f{n} {n / FPS:.2f}s", fill="black", font=font(20, "Bold"))
        sheet.save(os.path.join(WORK, "keys", "sheet%d.png" % (g // 8)))

# ---------- audio ----------
SR = 48000
def filt(x, kind, f, order=2): return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)
def env(n, a, d): t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-np.maximum(0, t - a) / d)
def noise(d, seed=0): return np.random.default_rng(seed).standard_normal(int(d * SR))
def tone(f, d): return np.sin(2 * np.pi * np.cumsum(np.broadcast_to(f, (int(d * SR),))) / SR)
def bell(f, d=1.2, dec=0.5, parts=((1, 1), (2, 0.25), (3, 0.07))):
    n = int(d * SR); t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * m / dec) for m, a in parts) * np.minimum(1, t / 0.006)
def at(dst, x, t):
    i = int(t * SR); x = x[:max(0, len(dst) - i)]; dst[i:i + len(x)] += x

def synth(kind, d):
    t = lambda dd: np.arange(int(dd * SR)) / SR
    if kind == "accent": return bell(440, 1.2, 0.5, ((1, 1), (1.5, 0.35), (2, 0.2))) * np.minimum(1, t(1.2) / 0.02)
    if kind == "birds":
        out, rng, s = np.zeros(int(d * SR)), np.random.default_rng(3), 0.25
        while s < d - 0.4:
            for _ in range(rng.integers(2, 4)):
                dd = rng.uniform(0.06, 0.11); tt = t(dd); f = rng.uniform(2600, 3300) + 1300 * tt / dd * rng.choice([-1, 1]) + 180 * np.sin(2 * np.pi * 38 * tt)
                at(out, tone(f, dd) * np.sin(np.pi * tt / dd) ** 2, s); s += dd + 0.05
            s += rng.uniform(0.5, 1.1)
        return filt(out, "lowpass", 6000)
    if kind == "whoosh":
        x, u = noise(d, 1), t(d) / d
        return (filt(x, "bandpass", [250, 1200]) * (1 - u) + filt(x, "bandpass", [900, 3200]) * u) * np.sin(np.pi * u) ** 2
    if kind == "thud": return tone(np.geomspace(110, 45, int(0.3 * SR)), 0.3) * env(int(0.3 * SR), 0.004, 0.09) + 0.3 * filt(noise(0.3, 2), "lowpass", 300) * env(int(0.3 * SR), 0.002, 0.03)
    if kind == "clap":
        c = filt(noise(0.25, 4), "bandpass", [900, 2600]) * env(int(0.25 * SR), 0.001, 0.035); return c + 0.5 * np.roll(c, int(0.012 * SR))
    if kind == "pour":
        rng = np.random.default_rng(5); out = filt(noise(d, 6), "bandpass", [1200, 4200]) * 0.25
        for s in np.arange(0.02, d - 0.05, 0.035): at(out, bell(rng.uniform(500, 1100), 0.05, 0.012, ((1, 1),)) * rng.uniform(0.3, 1), s)
        return out * np.minimum(1, t(d) / 0.15) * np.minimum(1, (d - t(d)) / 0.3)
    if kind == "shutter":
        c = filt(noise(0.05, 7), "bandpass", [2000, 7000]) * env(int(0.05 * SR), 0.0005, 0.008); out = np.zeros(int(0.2 * SR))
        at(out, c, 0); at(out, c * 0.8, 0.07); at(out, 0.5 * tone(180, 0.06) * env(int(0.06 * SR), 0.001, 0.02), 0.07); return out
    if kind == "ping": return bell(1568, 0.5, 0.18, ((1, 1), (2, 0.2)))
    if kind == "ding_low": return bell(392, 1.6, 0.6, ((1, 1), (2.76, 0.2), (5.4, 0.05)))
    if kind == "ding": return bell(880, 1.4, 0.5)
    if kind == "tick": return tone(2200, 0.06) * env(int(0.06 * SR), 0.0005, 0.012) + 0.3 * filt(noise(0.06, 8), "bandpass", [1500, 5000]) * env(int(0.06 * SR), 0.0005, 0.006)
    if kind == "clock":
        out, s, gap, i = np.zeros(int(d * SR) + SR // 10), 0.0, 0.34, 0
        while s < d - 0.02:
            at(out, synth("tick", 0) * (0.8 if i % 2 else 1.0), s); s += gap; gap = max(0.07, gap * 0.86); i += 1
        return out
    if kind == "boing":
        tt = t(0.5); return filt(tone(200 * (1 + 0.35 * np.exp(-6 * tt) * np.sin(2 * np.pi * 11 * tt)), 0.5) * env(len(tt), 0.005, 0.18), "lowpass", 2000)
    if kind == "chime":
        out = np.zeros(int(1.8 * SR)); at(out, bell(523.25, 1.5, 0.55), 0); at(out, bell(783.99, 1.5, 0.6), 0.2); return out

RULES = [("birds", "birds"), ("clock", "clock"), ("tick", "tick"), ("whoosh", "whoosh"), ("thud", "thud"), ("clap", "clap"), ("pouring", "pour"), ("shutter", "shutter"),
         ("pings", "ping"), ("low ding", "ding_low"), ("ding", "ding"), ("boing", "boing"), ("chime", "chime")]

def events():
    ev = [(0.0, "accent", 0, -20)]
    for sc in SPEC["scenes"]:
        shots = [s for s in SHOTS if s["scene"] == sc["id"]]; t0 = shots[0]["f0"] / FPS; t1 = shots[-1]["f1"] / FPS
        for part in filter(None, sc.get("sfx", "").split(";")):
            kind = next(k for key, k in RULES if key in part); db = float(re.search(r"(-\d+) dB", part)[1]) if "dB" in part else -18
            img = re.search(r"at (F\d\d)", part); w = re.search(r"on '([^']+)'", part)
            t = (next(s["f0"] for s in shots if s["image"] == img[1]) / FPS if img else word(sc["id"], w[1])["start"] if w else
                 [x for x in WORDS if x["scene"] == sc["id"]][-1]["start"] if "last word" in part else (shots[0]["f1"] - 6) / FPS if "freeze" in part else
                 word(sc["id"], re.search(r"on '([^']+)'", sc["visual"])[1])["start"] if "airplane" in part else t0 - 1.5 if kind == "clock" else
                 t0 + 0.55 if not sc["text"] else t0 - 0.06)
            d = {"birds": t1 - t0, "whoosh": 0.8 if "airplane" in part else 0.3 if "short" in part else 0.45, "pour": 1.3, "clock": 1.5}.get(kind, 0)
            ev += [(t + (0.35 + 0.6 * i) * (kind == "ping"), kind, d, db) for i in range(3 if kind == "ping" else 1)]
    return ev

def audio():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(WORK, "voice.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.float32).astype(np.float64); N = int(round(TOTAL / FPS * SR)); voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
    vpk = np.abs(voice).max(); sfx = np.zeros(N)
    for t, kind, d, db in events():
        x = synth(kind, d); at(sfx, x / (np.abs(x).max() + 1e-9) * vpk * 10 ** (db / 20), max(0, t))
    e = filt(np.abs(voice), "lowpass", 6); duck = 1 - 0.5 * np.clip(e / (0.25 * e.max()), 0, 1); sfx *= duck
    mix = voice + sfx; mix *= min(1, 0.97 / np.abs(mix).max())
    np.save(os.path.join(WORK, "stems.npy"), np.stack([voice, sfx]).astype(np.float32))
    import wave
    with wave.open(os.path.join(WORK, "mix.wav"), "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes((np.repeat(mix[:, None], 2, 1) * 32767).astype(np.int16).tobytes())
    for e_ in events(): print("sfx %6.2fs %-8s %3d dB" % (e_[0], e_[1], e_[3]))

# ---------- qa ----------
def decode(path, ns):
    sel = "+".join(f"eq(n\\,{n})" for n in ns)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)

def psnr(a, b): return 10 * np.log10(255 ** 2 / max(1e-9, np.mean((a.astype(np.float32) - b) ** 2)))

def qa():
    out = os.path.join(ROOT, "nabira_savoli.mp4"); res = {}; ok = lambda k, c, v: res.update({k: ("PASS" if c else "FAIL", v)})
    pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", out], capture_output=True).stdout)
    v, a = [x for x in pr["streams"] if x["codec_type"] == "video"][0], [x for x in pr["streams"] if x["codec_type"] == "audio"][0]
    ok("format", (v["codec_name"], v["pix_fmt"], v["width"], v["height"], v["r_frame_rate"], a["codec_name"]) == ("h264", "yuv420p", W, H, f"{FPS}/1", "aac"), [v["codec_name"], v["pix_fmt"], v["width"], v["height"], v["r_frame_rate"], a["codec_name"]])
    ok("frames", int(v["nb_read_frames"]) == TOTAL, [int(v["nb_read_frames"]), TOTAL])
    dur = float(pr["format"]["duration"]); ok("duration", abs(dur - (AUDIO_DUR + 3.6)) <= 1.5 / FPS, [round(dur, 3), round(AUDIO_DUR + 3.6, 3)])
    voice, sfx = np.load(os.path.join(WORK, "stems.npy")); vend = int(VOICE_END / FPS * SR)
    ok("voice_ends_before_card", np.abs(voice[vend:]).max() < 1e-3 and WORDS[-1]["end"] < VOICE_END / FPS, [WORDS[-1]["end"], round(VOICE_END / FPS, 3)])
    win = int(0.05 * SR); rms = lambda x: np.sqrt(np.mean(x[: len(x) // win * win].reshape(-1, win) ** 2, 1)) + 1e-9
    vr, sr_ = rms(voice), rms(sfx); sp = vr > vr.max() * 0.1
    gap = 20 * np.log10(np.median(vr[sp]) / sr_[sp].max()); ok("voice_over_sfx_dB", gap > 6, round(float(gap), 1))
    segs = [int(json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", seg_path(sid)], capture_output=True).stdout)["streams"][0]["nb_read_frames"]) == f1 - f0 for sid, f0, f1 in SEGS]
    ok("segment_frame_counts", all(segs), segs.count(True))
    joins = [f0 for _, f0, _ in SEGS[1:]]; dec = decode(out, joins)
    m = [(round(psnr(d, frame(n)), 1), round(psnr(d, frame(n - 1)), 1)) for d, n in zip(dec, joins)]
    ok("joins_match_render_no_dup", all(x > 34 and x > y for x, y in m), m)
    boxes = []
    for w in WORDS:
        spr = word_sprite(w["txt"], w["key"]); a_ = spr[..., 3] > 0.05; ys, xs = np.where(a_)
        cx, cy = W / 2 - spr.shape[1] / 2, SPEC["subtitles"]["center_y"] * H - spr.shape[0] / 2
        boxes.append((xs.min() + cx, ys.min() + cy, xs.max() + cx, ys.max() + cy))
    b = np.array(boxes); ok("subtitles_inside_frame_low", b[:, 0].min() >= 0.06 * W and b[:, 2].max() <= 0.94 * W and b[:, 1].min() > 0.55 * H and b[:, 3].max() < 0.8 * H, [int(b[:, 0].min()), int(b[:, 2].max()), int(b[:, 1].min()), int(b[:, 3].max())])
    one = all(len([w for w in WORDS if w["f0"] <= n < w["f1"]]) <= 1 for n in range(TOTAL)); ok("one_word_at_a_time", one, one)
    sh = SHOTS[shot_index(word(11, "yuboring")["f0"])]; yw = word(11, "yuboring"); a_ = src("F14", "golden")
    d = []
    for n in range(yw["f0"], fr(yw["end"]) + 1):
        img = np.zeros((H, W, 3), np.float32); off = plane(img, sh, view(a_.shape[:2], LOOK["F14"]["focus"], *camera(sh, n)), n)
        d.append(round(float(np.hypot(*off))) if img.sum() > 0 else -1)
    img = np.zeros((H, W, 3), np.float32); plane(img, sh, view(a_.shape[:2], LOOK["F14"]["focus"], *camera(sh, sh["f1"] - 1)), sh["f1"] - 1)
    ok("plane_at_finger_during_word_then_gone", all(0 <= x < 0.1 * W for x in d) and img.sum() == 0, d)
    sh = SHOTS[shot_index(word(10, "Bobo")["f0"])]; a_ = src("F12", "golden"); q = np.float32(LOOK["F12"]["screen"])
    inside = []
    for n in range(sh["f0"], sh["f1"]):
        M = view(a_.shape[:2], LOOK["F12"]["focus"], *camera(sh, n)); qo = q @ M[:, :2].T + M[:, 2]
        inside.append(qo.min() >= 0 and qo[:, 0].max() <= W and qo[:, 1].max() <= H)
    ok("insert_inside_phone_screen", all(inside), "mask = screen rect, %d frames" % len(inside))
    jit = []
    for s_ in SHOTS:
        if not s_["image"] or re.search(r"split|photograph", s_["vis"]) or re.search(r"shake|in \d+ frames|in [\d.]+ s|fast", s_["cam"]): continue
        a_ = src(s_["image"], LOOK[s_["image"]]["grade"])
        Ms = np.array([view(a_.shape[:2], LOOK[s_["image"]]["focus"], *camera(s_, n)) for n in range(s_["f0"], s_["f1"])])
        jit.append(float(np.abs(np.diff(Ms[:, :, 2], 2, axis=0)).max()) if len(Ms) > 2 else 0)
    ok("smooth_camera_max_d2_px", max(jit) < 0.5, round(max(jit), 4))
    a1 = src("F01", "golden"); a2 = src("F15", "golden")
    M0 = view(a1.shape[:2], LOOK["F01"]["focus"], *camera(SHOTS[0], 0)); M1 = view(a2.shape[:2], LOOK["F15"]["focus"], *camera(SHOTS[-2], SHOTS[-2]["f1"] - 1))
    ok("loop_framing_matches", np.abs(M0 - M1).max() < 1e-3, [M0.tolist(), M1.tolist()])
    os.makedirs(os.path.join(WORK, "qa"), exist_ok=True)
    picks = [0, (word(1, "savol")["f0"] + word(1, "savol")["f1"]) // 2, (word(3, "kurash")["f0"] + word(3, "kurash")["f1"]) // 2,
             (word(10, "telefondagi")["f0"] + word(10, "telefondagi")["f1"]) // 2, word(11, "yuboring")["f0"] + 3, (VOICE_END + TOTAL) // 2]
    for n, im in zip(picks, decode(out, picks)):
        Image.fromarray(im).save(os.path.join(WORK, "qa", "q%04d.png" % n))
        w = [x for x in WORDS if x["f0"] <= n < x["f1"]]; res["frame_%d" % n] = ("SEE", f"{n / FPS:.2f}s shot={SHOTS[shot_index(n)]['image']} word={w[0]['txt'] if w else '-'}")
    for k, v_ in res.items(): print(f"{v_[0]:4} {k}: {v_[1]}")
    json.dump(res, open(os.path.join(WORK, "qa.json"), "w"), ensure_ascii=False, indent=1, default=float)

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "keys": os.makedirs(os.path.join(WORK, "keys"), exist_ok=True); keys()
    elif cmd == "audio": audio()
    elif cmd == "render": render_all({int(a) for a in sys.argv[2:]})
    elif cmd == "qa": qa()
    elif cmd == "frame": Image.fromarray(frame(int(sys.argv[2]))).save(sys.argv[3])
