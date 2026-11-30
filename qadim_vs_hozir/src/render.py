"""Data-driven 1080x1920 renderer: uploaded frames moved by a subpixel affine camera + flat vector overlays + word subtitles."""
import json, os, re, sys, math, subprocess
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "build"); os.makedirs(B, exist_ok=True)
W, H, FPS, COVER = 1080, 1920, 30, 1.08
SPEC = json.load(open(os.path.join(ROOT, "spec.json")))
ANIM = json.load(open(os.path.join(ROOT, "anim.json")))
TIM = json.load(open(os.path.join(B, "timing.json")))
FONT = os.path.join(ROOT, "fonts", "Nunito-Black.ttf")
hexc = lambda h, a=255: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) + (a,)
ST = {k: hexc(v) for k, v in SPEC["style"].items()}
OL, ACC = ST["outline"], ST["accent"]
WHITE, CREAM, BLUE, TEA = (255, 255, 255, 255), (247, 242, 232, 255), (143, 211, 244, 255), (194, 124, 58, 255)
NF = math.ceil(TIM["duration"] * FPS - 1e-6)
fr = lambda t: int(round(t * FPS))

def uz(s): return re.sub(r"([oOgG])'", lambda m: m.group(1) + "ʻ", s).replace("'", "ʼ")
def ease(u): u = min(max(u, 0.0), 1.0); return 0.35 * u + 0.65 * u * u * u * (u * (6 * u - 15) + 10)
def eout(u): u = min(max(u, 0.0), 1.0); return 1 - (1 - u) ** 3
def eback(u): u = min(max(u, 0.0), 1.0) - 1; return 1 + 2.7 * u ** 3 + 1.7 * u ** 2

# ---------- timeline ----------
WORDS = [dict(w, disp=uz(re.sub(r"(\.\.\.|[.,:;…])+$", "", w["text"]))) for w in TIM["words"]]
first = {w["scene"]: w["start"] for w in WORDS if w["first"]}
SCENES = []
for k, s in enumerate(SPEC["scenes"]):
    SCENES.append(dict(s, **ANIM[str(s["id"])], f0=0 if k == 0 else fr(first[s["id"]])))
for a, b in zip(SCENES, SCENES[1:] + [None]): a["f1"] = b["f0"] if b else NF
for s in SCENES: s["d"] = (s["f1"] - s["f0"]) / FPS; s["words"] = [w for w in WORDS if w["scene"] == s["id"]]
for w, n in zip(WORDS, WORDS[1:] + [None]):
    w["f0"] = fr(w["start"]); w["f1"] = NF if n is None else (fr(n["start"]) if n["start"] - w["end"] < 0.7 else fr(w["end"] + 0.25))

def ts(sc, v):
    if v == "end": return sc["d"]
    if isinstance(v, str): return next(w["start"] for w in sc["words"] if w["text"] == v[2:]) - sc["f0"] / FPS
    return v

# ---------- sprites (drawn 2x, box-reduced, premultiplied) ----------
def cv(w, h): im = Image.new("RGBA", (int(2 * w), int(2 * h)), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
def fin(im): return im.convert("RGBa").resize((im.width // 2, im.height // 2), Image.BOX)
@lru_cache(None)
def font(sz): return ImageFont.truetype(FONT, int(sz))

def poly(d, pts, fill, ow):
    d.polygon(pts, fill=fill); d.line(pts + pts[:1], fill=OL, width=int(ow), joint="curve")
    for p in pts: d.ellipse([p[0] - ow / 2, p[1] - ow / 2, p[0] + ow / 2, p[1] + ow / 2], fill=OL)
def oline(d, pts, col, w, ow):
    d.line(pts, fill=OL, width=int(w + 2 * ow), joint="curve"); d.line(pts, fill=col, width=int(w), joint="curve")
    for p in (pts[0], pts[-1]):
        d.ellipse([p[0] - w / 2 - ow, p[1] - w / 2 - ow, p[0] + w / 2 + ow, p[1] + w / 2 + ow], fill=OL)
        d.ellipse([p[0] - w / 2, p[1] - w / 2, p[0] + w / 2, p[1] + w / 2], fill=col)
def arcpts(cx, cy, r, a0, a1, n=24): return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]
def star(cx, cy, r1, r2, n, rot=0): return [(cx + (r1 if i % 2 == 0 else r2) * math.cos(rot + math.pi * i / n), cy + (r1 if i % 2 == 0 else r2) * math.sin(rot + math.pi * i / n)) for i in range(2 * n)]
def drop(cx, cy, r, ang=-90): return [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in range(int(ang) + 40, int(ang) + 321, 10)] + [(cx + 2.1 * r * math.cos(math.radians(ang)), cy + 2.1 * r * math.sin(math.radians(ang)))]

def face(d, S, o, kind):
    d.ellipse([o, o, S - o, S - o], fill=ACC, outline=OL, width=int(0.06 * S))
    lw = int(0.055 * S); c = S / 2
    for ex in (0.34, 0.66):
        d.line(arcpts(ex * S, 0.43 * S, 0.1 * S, *((200, 340) if kind == "sweat" else (20, 160))), fill=OL, width=lw, joint="curve")
        d.ellipse([ex * S - 0.09 * S, 0.56 * S, ex * S + 0.07 * S, 0.62 * S], fill=(236, 128, 96, 150))
    if kind == "calm": d.line(arcpts(c, 0.6 * S, 0.14 * S, 25, 155), fill=OL, width=lw, joint="curve")
    else:
        m = [(0.28 * S, 0.6 * S)] + arcpts(c, 0.6 * S, 0.22 * S, 0, 180)
        d.polygon(m, fill=OL); d.polygon([(0.31 * S, 0.62 * S), (0.69 * S, 0.62 * S), (0.66 * S, 0.68 * S), (0.34 * S, 0.68 * S)], fill=WHITE)
        poly(d, drop(0.82 * S, 0.3 * S, 0.075 * S, -100), BLUE, 0.03 * S)

@lru_cache(None)
def icon(kind, h):
    S = 2 * h; im, d = cv(h, h); o = 0.05 * S
    if kind in ("calm", "sweat"): face(d, S, o, kind)
    elif kind == "eyes":
        for ex in (0.27, 0.73):
            d.ellipse([ex * S - 0.21 * S, 0.12 * S, ex * S + 0.21 * S, 0.88 * S], fill=WHITE, outline=OL, width=int(0.05 * S))
            d.ellipse([ex * S + 0.0 * S, 0.38 * S, ex * S + 0.18 * S, 0.62 * S], fill=OL)
            d.ellipse([ex * S + 0.06 * S, 0.42 * S, ex * S + 0.11 * S, 0.48 * S], fill=WHITE)
    elif kind == "spears":
        for sgn in (1, -1):
            a = math.radians(45 * sgn); dx, dy = math.sin(a), -math.cos(a); x0, y0 = S / 2 - dx * 0.42 * S, S / 2 - dy * 0.42 * S
            oline(d, [(x0, y0), (S / 2 + dx * 0.22 * S, S / 2 + dy * 0.22 * S)], (138, 90, 60, 255), 0.07 * S, 0.025 * S)
            tx, ty = S / 2 + dx * 0.46 * S, S / 2 + dy * 0.46 * S; nx, ny = -dy, dx; bx, by = S / 2 + dx * 0.18 * S, S / 2 + dy * 0.18 * S
            poly(d, [(tx, ty), (bx + nx * 0.09 * S, by + ny * 0.09 * S), (bx + dx * 0.05 * S, by + dy * 0.05 * S), (bx - nx * 0.09 * S, by - ny * 0.09 * S)], (222, 228, 233, 255), 0.03 * S)
    elif kind == "slipper":
        rot = lambda pts: [(S / 2 + (x - S / 2) * 0.9 - (y - S / 2) * 0.44, S / 2 + (x - S / 2) * 0.44 + (y - S / 2) * 0.9) for x, y in pts]
        sole = [(S * (0.5 + (0.17 - 0.05 * math.sin(t)) * math.cos(t)), S * (0.5 + 0.42 * math.sin(t))) for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
        poly(d, rot(sole), (198, 70, 62, 255), 0.05 * S); d.polygon(rot([((x - S / 2) * 0.72 + S / 2, (y - S / 2) * 0.82 + S / 2) for x, y in sole]), fill=(232, 120, 100, 255))
        oline(d, rot([(0.33 * S, 0.6 * S), (0.5 * S, 0.24 * S), (0.67 * S, 0.6 * S)]), ACC, 0.065 * S, 0.022 * S)
    elif kind == "repost":
        d.ellipse([o, o, S - o, S - o], fill=ACC, outline=OL, width=int(0.06 * S))
        for a0 in (200, 20):
            pts = arcpts(S / 2, S / 2, 0.27 * S, a0, a0 + 125)
            oline(d, pts, WHITE, 0.075 * S, 0.022 * S)
            ex, ey = pts[-1]; a = math.radians(a0 + 125); tx, ty = -math.sin(a), math.cos(a); nx, ny = math.cos(a), math.sin(a)
            poly(d, [(ex + tx * 0.14 * S, ey + ty * 0.14 * S), (ex + nx * 0.11 * S, ey + ny * 0.11 * S), (ex - nx * 0.11 * S, ey - ny * 0.11 * S)], WHITE, 0.022 * S)
    elif kind == "plane":
        poly(d, [(0.06 * S, 0.5 * S), (0.94 * S, 0.12 * S), (0.42 * S, 0.62 * S)], WHITE, 0.04 * S)
        poly(d, [(0.42 * S, 0.62 * S), (0.94 * S, 0.12 * S), (0.5 * S, 0.9 * S)], (214, 226, 236, 255), 0.04 * S)
        poly(d, [(0.42 * S, 0.62 * S), (0.5 * S, 0.9 * S), (0.36 * S, 0.74 * S)], (190, 205, 220, 255), 0.04 * S)
    return fin(im)

@lru_cache(None)
def ink(f, ch):
    m = Image.new("L", (4 * f.size, 2 * f.size)); ImageDraw.Draw(m).text((f.size, 0), ch, font=f, fill=255); bb = m.getbbox()
    return bb[0] - f.size, bb[2] - f.size

def pieces(f, s, size):
    x = 0.0
    for p in re.split(r"([ʻʼ])", s):
        if p in ("ʻ", "ʼ"): x0, x1 = ink(f, p); yield p, x - x0 + 0.04 * size; x += x1 - x0 + 0.1 * size
        elif p: yield p, x; x += f.getlength(p)
    yield "", x

@lru_cache(None)
def text_sprite(s, size, col, shadow, ico=None, maxw=0.88 * W):
    while True:
        f = font(size); tw = list(pieces(f, s, size))[-1][1] if s else 0; ih = int(size * (0.95 if s else 1.7)) if ico else 0
        gap = int(size * 0.22) if s and ico else 0
        if tw + gap + ih + 12 <= maxw or size < 40: break
        size -= 4
    asc, desc = f.getmetrics(); pad = 24; w, h = int(tw + gap + ih) + 2 * pad, max(asc + desc, ih) + 2 * pad
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for sw, c in ((6, ST["text_outline"]), (0, col)):
        for p, x in pieces(f, s, size): d.text((pad + x, pad), p, font=f, fill=c, stroke_width=sw, stroke_fill=c)
    if ico: im.alpha_composite(icon(ico, ih).convert("RGBA"), (int(pad + tw + gap), int(pad + (max(asc + desc, ih) - ih) / 2 + (size * 0.05 if s else 0))))
    if shadow:
        a = im.getchannel("A").filter(ImageFilter.GaussianBlur(7)).point(lambda v: v * 0.5)
        sh = Image.new("RGBA", im.size, (20, 12, 8, 0)); sh.putalpha(a); base = Image.new("RGBA", im.size, (0, 0, 0, 0))
        base.alpha_composite(sh, (0, 6)); base.alpha_composite(im); im = base
    return im.convert("RGBa")

@lru_cache(None)
def sprite(kind, *a):
    if kind == "steam":
        im, d = cv(70, 150); pts = [(70 + 26 * math.sin(i / 10 * 2.6), 280 - 26 * i) for i in range(11)]
        d.line(pts, fill=(255, 255, 255, 200), width=26, joint="curve")
        return im.filter(ImageFilter.GaussianBlur(9)).convert("RGBa").resize((70, 150), Image.BOX)
    if kind == "glow":
        r = 300; y, x = np.mgrid[-r:r, -r:r]; g = np.clip(1 - np.hypot(x, y) / r, 0, 1) ** 2
        c = np.array(ST["tv"][:3], np.float32); arr = np.zeros((2 * r, 2 * r, 4), np.uint8); arr[..., :3] = (g[..., None] * c).astype(np.uint8)
        return Image.fromarray(arr, "RGBa")
    if kind == "roar":
        im, d = cv(260, 160)
        for sgn in (-1, 1):
            for k, r in enumerate((70, 110, 150)):
                oline(d, arcpts(260 + sgn * 40, 160, r, (-40 if sgn > 0 else 140), (40 if sgn > 0 else 220), 12), WHITE, 10, 5)
        return fin(im)
    if kind == "qmark":
        f = font(240); im = Image.new("RGBA", (220, 300), (0, 0, 0, 0)); ImageDraw.Draw(im).text((110, 150), "?", font=f, anchor="mm", fill=ACC, stroke_width=10, stroke_fill=OL)
        return im.convert("RGBa")
    if kind == "spark":
        im, d = cv(64, 64); d.polygon(star(64, 64, 60, 14, 4, -math.pi / 2), fill=WHITE)
        g = im.filter(ImageFilter.GaussianBlur(10)); g.alpha_composite(im); return fin(g)
    if kind == "puff":
        im, d = cv(120, 100)
        for cx, cy, r in ((80, 120, 56), (140, 90, 66), (170, 135, 48), (120, 140, 52)): d.ellipse([cx - r - 6, cy - r - 6, cx + r + 6, cy + r + 6], fill=OL)
        for cx, cy, r in ((80, 120, 56), (140, 90, 66), (170, 135, 48), (120, 140, 52)): d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(232, 210, 174, 255))
        d.ellipse([110, 50, 170, 92], fill=(246, 234, 210, 255)); return fin(im)
    if kind == "burst":
        im, d = cv(420, 300); poly(d, [(420 + x * 1.45, 300 + y) for x, y in star(0, 0, 280, 190, 13, 0.2)], ACC, 12)
        d.polygon([(420 + x * 1.45, 300 + y) for x, y in star(0, 0, 200, 150, 13, 0.2)], fill=(250, 214, 120, 255))
        im = fin(im).convert("RGBA"); ImageDraw.Draw(im).text((210, 150), a[0], font=font(100), anchor="mm", fill=WHITE, stroke_width=7, stroke_fill=OL)
        return im.convert("RGBa")
    if kind == "speed":
        w, h, v, dr = a; im, d = cv(w, h); rnd = np.random.default_rng(7 + v)
        for k in range(5):
            y = 2 * h * (0.1 + 0.8 * k / 4) + rnd.uniform(-12, 12); x0 = rnd.uniform(0.02, 0.25) * 2 * w; x1 = x0 + rnd.uniform(0.5, 0.72) * 2 * w; th = rnd.uniform(7, 11)
            poly(d, arcpts(x0 + th, y, th, 90, 270, 8) + [(x1, y)], (255, 255, 255, 235), 4)
        return fin(im if dr > 0 else im.transpose(Image.FLIP_LEFT_RIGHT))
    if kind == "drop":
        col, r = a; im, d = cv(4 * r, 5 * r); poly(d, drop(4 * r, 5.6 * r, 1.6 * r, -90), col, max(3, r * 0.4))
        d.ellipse([3.2 * r, 5.2 * r, 3.8 * r, 5.9 * r], fill=(255, 255, 255, 200)); return fin(im)
    if kind == "ring":
        r = a[0]; im, d = cv(2 * r + 20, 2 * r + 20); c = r + 10
        d.ellipse([2 * (c - r), 2 * (c - r), 2 * (c + r), 2 * (c + r)], outline=OL, width=14)
        d.ellipse([2 * (c - r) + 4, 2 * (c - r) + 4, 2 * (c + r) - 4, 2 * (c + r) - 4], outline=WHITE, width=6); return fin(im)
    if kind == "motion":
        im, d = cv(260, 200)
        for k, r in enumerate((120, 165, 210)): oline(d, arcpts(60, 320, r, -75, -20, 14), WHITE, 11, 5)
        return fin(im)

def put(cnv, spr, x, y, sc=1.0, rot=0.0, alpha=1.0):
    if alpha <= 0.003 or sc <= 0.01: return
    if sc < 0.8:
        w0 = spr.width; spr = spr.resize((max(1, round(spr.width * sc * 1.25)), max(1, round(spr.height * sc * 1.25))), Image.BOX); sc *= w0 / spr.width
    w, h = spr.size; c, s = math.cos(rot), math.sin(rot)
    hw, hh = (abs(c) * w + abs(s) * h) / 2 * sc + 2, (abs(s) * w + abs(c) * h) / 2 * sc + 2
    x0, y0, x1, y1 = max(int(x - hw), 0), max(int(y - hh), 0), min(int(math.ceil(x + hw)), W), min(int(math.ceil(y + hh)), H)
    if x1 <= x0 or y1 <= y0: return
    ox, oy = x0 - x, y0 - y; a, b, d, e = c / sc, s / sc, -s / sc, c / sc
    p = np.asarray(spr.transform((x1 - x0, y1 - y0), Image.AFFINE, (a, b, w / 2 + a * ox + b * oy, d, e, h / 2 + d * ox + e * oy), resample=Image.BICUBIC), np.float32) * (alpha / 255)
    reg = cnv[y0:y1, x0:x1].astype(np.float32)
    cnv[y0:y1, x0:x1] = np.clip(p[..., :3] * 255 + reg * (1 - np.clip(p[..., 3:], 0, 1)), 0, 255).astype(np.uint8)

# ---------- camera ----------
@lru_cache(None)
def img(name):
    im = Image.open(os.path.join(ROOT, "frames", name)).convert("RGB"); s = COVER * W / im.width
    return im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)

def noise(t, f, ph): return (math.sin(2 * math.pi * f * t + ph) + 0.6 * math.sin(2 * math.pi * f * 1.73 * t + 2 * ph) + 0.3 * math.sin(2 * math.pi * f * 2.9 * t + 3 * ph)) / 1.9

def clampc(im, cx, cy, z, rot, m):
    r = math.radians(rot); co, si = abs(math.cos(r)), abs(math.sin(r))
    ex, ey = (co * W / 2 + si * H / 2 + m) / z / im.width, (si * W / 2 + co * H / 2 + m) / z / im.height
    return min(max(cx, ex), 1 - ex), min(max(cy, ey), 1 - ey)

def camera(sc, t):
    im = img(sc["frame"]); m = max([s[2] for s in sc.get("shake", [])], default=0.0)
    keys = [[ts(sc, k[0]), *clampc(im, *k[1:], m), *k[3:]] for k in sc["cam"]]; v = keys[-1][1:]
    if t <= keys[0][0]: v = keys[0][1:]
    for a, b in zip(keys, keys[1:]):
        if a[0] < t <= b[0]: u = ease((t - a[0]) / (b[0] - a[0])); v = [p + (q - p) * u for p, q in zip(a[1:], b[1:])]; break
    cx, cy, z, rot = v; dx = dy = 0.0
    for s0, dur, amp, *f in sc.get("shake", []):
        s0 = ts(sc, s0); dur = sc["d"] - s0 if dur == "end" else dur; u = (t - s0) / dur
        if 0 <= u <= 1:
            env = 1.0 if f else (1 - u) ** 2; fq = f[0] if f else 17
            dx += amp * env * noise(t, fq, 0.7); dy += amp * env * noise(t, fq * 1.11, 2.3)
    cx, cy = clampc(im, cx, cy, z, rot, m); r = math.radians(rot)
    return dict(C=(cx * im.width, cy * im.height), z=z, co=math.cos(r), si=math.sin(r), sh=(dx, dy), size=im.size, rot=r)

def inv(c, extra=(0.0, 0.0)):
    (Cx, Cy), z, co, si = c["C"], c["z"], c["co"], c["si"]; ox, oy = W / 2 + c["sh"][0] + extra[0], H / 2 + c["sh"][1] + extra[1]
    return (co / z, si / z, Cx - (co * ox + si * oy) / z, -si / z, co / z, Cy - (-si * ox + co * oy) / z)

def to_screen(c, nx, ny):
    (Cx, Cy), z, co, si = c["C"], c["z"], c["co"], c["si"]; px, py = nx * c["size"][0] - Cx, ny * c["size"][1] - Cy
    return W / 2 + c["sh"][0] + z * (co * px - si * py), H / 2 + c["sh"][1] + z * (si * px + co * py)

def background(sc, t):
    c = camera(sc, t); im = img(sc["frame"])
    return np.asarray(im.transform((W, H), Image.AFFINE, inv(c), resample=Image.BICUBIC)).copy(), c

# ---------- effects ----------
STEAM_RATE = round(NF / FPS * 0.55 * 3) / 3 / (NF / FPS)

def fx(cnv, sc, c, t, T, e):
    k, P = e["type"], lambda nx, ny: to_screen(c, nx, ny)
    u = c["z"] * c["size"][0] / 1000.0
    t0 = ts(sc, e.get("t", 0)) if not isinstance(e.get("t"), list) else 0
    if k == "steam":
        for i in range(3):
            ph = (T * STEAM_RATE + i / 3) % 1; x, y = P(e["at"][0] + 0.012 * math.sin(6.3 * ph), e["at"][1] - 0.075 * ph)
            put(cnv, sprite("steam"), x, y, u * (0.55 + 0.5 * ph), 0.25 * math.sin(4 * ph), math.sin(math.pi * ph) ** 1.5)
    elif k == "roar" and 0 <= t - t0 <= 1.6:
        x, y = P(*e["at"])
        for i in range(2):
            ph = ((t - t0) / 0.45 + i / 2) % 1
            put(cnv, sprite("roar"), x, y, u * (0.75 + 0.55 * ph), 0, math.sin(math.pi * ph) * min(1, (1.6 - (t - t0)) / 0.3))
    elif k == "tremble" and 0 <= t - t0 <= e["dur"]:
        env = math.sin(math.pi * (t - t0) / e["dur"]) ** 0.5 * e["amp"]; ofs = (env * noise(t, 19, 0.3), env * noise(t, 23, 1.9))
        x0, y0 = P(e["box"][0], e["box"][1]); x1, y1 = P(e["box"][2], e["box"][3])
        bx0, by0, bx1, by1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), W), min(int(y1), H)
        if bx1 - bx0 < 8 or by1 - by0 < 8: return
        a, b, cc, d, ee, f = inv(c, ofs); cc += a * bx0 + b * by0; f += d * bx0 + ee * by0
        patch = np.asarray(img(sc["frame"]).transform((bx1 - bx0, by1 - by0), Image.AFFINE, (a, b, cc, d, ee, f), resample=Image.BICUBIC), np.float32)
        yy, xx = np.mgrid[by0:by1, bx0:bx1]; fe = 60.0
        m = np.clip(np.minimum.reduce([xx - x0, x1 - xx, yy - y0, y1 - yy]) / fe, 0, 1)[..., None]
        m = m * m * (3 - 2 * m); reg = cnv[by0:by1, bx0:bx1].astype(np.float32)
        cnv[by0:by1, bx0:bx1] = (patch * m + reg * (1 - m)).astype(np.uint8)
    elif k == "tvglow":
        x, y = P(*e["at"]); put(cnv, sprite("glow"), x, y, u * e["r"] * 1000 / 300 * 1.0, 0, 0.55 + 0.35 * noise(T, 2.3, 1.1) + 0.1 * noise(T, 9, 0.2))
    elif k == "qmark":
        x, y = P(*e["at"]); b = abs(math.sin(math.pi * t / 0.42)); s = eback(t / 0.25)
        put(cnv, sprite("qmark"), x, y - 26 * u * b, u * 0.85 * s * (1 + 0.06 * (1 - b)), 0.12 * math.sin(2 * math.pi * t / 0.84))
    elif k == "shimmer":
        (ax, ay), (bx, by) = e["from"], e["to"]
        for i in range(3):
            ph = (t * 1.6 + i / 3) % 1; x, y = P(ax + (bx - ax) * ph, ay + (by - ay) * ph)
            put(cnv, sprite("spark"), x, y, u * 0.32 * (0.6 + 0.6 * math.sin(math.pi * ph)), t * 3, math.sin(math.pi * ph))
    elif k == "glint" and 0 <= t - t0 <= e["dur"]:
        ph = (t - t0) / e["dur"]; (ax, ay), (bx, by) = e["from"], e["to"]; x, y = P(ax + (bx - ax) * ph, ay + (by - ay) * ph)
        put(cnv, sprite("spark"), x, y, u * 0.75 * math.sin(math.pi * ph), 0.15 * ph, 1.0)
    elif k == "burst" and 0 <= t - t0 <= 1.1:
        a = t - t0; x, y = P(*e["at"])
        put(cnv, sprite("burst", e["text"]), x, y, u * 0.85 * eback(a / 0.22), -0.12, min(1, (1.1 - a) / 0.25))
    elif k == "dust" and 0 <= t - t0 <= 1.3:
        a = (t - t0) / 1.3; rnd = np.random.default_rng(11)
        for i in range(e["n"]):
            ang = 2 * math.pi * i / e["n"] + rnd.uniform(-0.4, 0.4); dist = e["size"] * (0.4 + 1.4 * eout(a)) * rnd.uniform(0.7, 1.2)
            x, y = P(e["at"][0] + dist * math.cos(ang), e["at"][1] + 0.55 * dist * math.sin(ang) - 0.03 * a)
            put(cnv, sprite("puff"), x, y, u * e["size"] * 9 * (0.45 + 0.75 * eout(a * 1.4)), rnd.uniform(-0.5, 0.5), min(1, a * 8) * (1 - a) ** 0.7)
    elif k == "speed":
        x, y = P(*e["at"]); al = min(1, t / 0.08) * min(1, (e.get("until", sc["d"]) - t) / 0.3)
        spr = sprite("speed", int(e["w"] * 1000), int(e["h"] * 1000), (int(t * FPS) // 3) % 2, e["dir"])
        put(cnv, spr, x + e["dir"] * u * 18 * ((int(t * FPS) % 4) / 3), y, u, 0, al)
    elif k == "sweat":
        for i, (ax, ay) in enumerate(e["at"]):
            ph = ((t - 0.15 - 0.2 * i) / 1.3) % 1
            if t < 0.15 + 0.2 * i: continue
            x, y = P(ax, ay + 0.03 * ph); put(cnv, sprite("drop", BLUE, 10), x, y, u * eback(ph * 5) * 1.25, 0, min(1, (1 - ph) / 0.25))
    elif k == "splash" and 0 <= t - t0 <= 0.7:
        a = t - t0; rnd = np.random.default_rng(5)
        for i in range(9):
            vx, vy = rnd.uniform(-0.12, 0.16), rnd.uniform(-0.2, -0.08)
            x, y = P(e["at"][0] + vx * a, e["at"][1] + vy * a + 0.5 * 0.55 * a * a)
            put(cnv, sprite("drop", TEA, 8), x, y, u * rnd.uniform(0.8, 1.3) * min(1, a * 10), math.atan2(vy + 0.55 * a, vx) + math.pi / 2, min(1, (0.7 - a) / 0.2))
    elif k == "circle" and t >= t0:
        a = t - t0; x, y = P(*e["at"]); r = int(e["r"] * 1000)
        put(cnv, sprite("ring", r), x, y, u * (1 + 0.4 * (1 - eout(a / 0.25)) + 0.04 * math.sin(6 * a)), 0, min(1, a / 0.2))
    elif k == "gleam":
        for tg in e["t"]:
            a = (t - tg) / 0.45
            if 0 <= a <= 1:
                for (ax, ay) in e["at"]: x, y = P(ax, ay); put(cnv, sprite("spark"), x, y, u * 0.75 * math.sin(math.pi * a), 0.3 * a, 1)
    elif k == "motion" and -0.15 <= t - t0 <= 0.55:
        x, y = P(*e["at"]); put(cnv, sprite("motion"), x, y, u * 0.9, 0, min(1, (t - t0 + 0.15) / 0.08) * min(1, (0.55 - t + t0) / 0.25))
    elif k == "repost" and t >= t0:
        x, y = P(*e["at"]); put(cnv, icon("repost", 150), x, y + 4 * u * math.sin(4 * (t - t0)), u * (0.45 + 0.55 * eback((t - t0) / 0.25)), -0.6 * (t - t0))
    elif k == "plane":
        a = (t - t0) / 0.75; (ax, ay), (mx, my), (bx, by) = e["at"], e["ctrl"], e["to"]
        if -0.35 <= a <= 1:
            q = max(a, 0) ** 1.5
            x, y = P((1 - q) ** 2 * ax + 2 * (1 - q) * q * mx + q * q * bx, (1 - q) ** 2 * ay + 2 * (1 - q) * q * my + q * q * by)
            put(cnv, icon("plane", 130), x, y, u * (0.6 + 0.4 * q) * eback((a + 0.35) / 0.3), -0.2 - 0.45 * q, 1.0)

def wipe(cnv, sc, t, dur):
    if t >= dur: return
    prev = SCENES[SCENES.index(sc) - 1]; old, _ = background(prev, prev["d"] - 1 / FPS)
    p = -0.12 + 1.5 * eout(t / dur); yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s = (xx / W * 0.8 + yy / H * 0.6) / 1.4 - p
    m = np.clip(s / 0.06, 0, 1)[..., None]; band = np.exp(-(s / 0.05) ** 2)[..., None] * 0.55
    out = old * m + cnv * (1 - m); out = out * (1 - band) + np.array(ST["tv"][:3], np.float32) * band
    cnv[:] = np.clip(out, 0, 255).astype(np.uint8)

ICON_RE = re.compile(r"[^\w\s'ʻʼ?!.,\-]")
def frame(i):
    sc = next(s for s in SCENES if s["f0"] <= i < s["f1"]); t, T = (i - sc["f0"]) / FPS, i / FPS
    cnv, c = background(sc, t)
    for e in sorted(sc["fx"], key=lambda e: e["type"] not in ("tremble", "wipe")):
        if e["type"] == "wipe": wipe(cnv, sc, t, e["dur"])
        else: fx(cnv, sc, c, t, T, e)
    txt = uz(ICON_RE.sub("", sc.get("on_screen_text", "")).strip())
    if txt or sc.get("icon"):
        put(cnv, text_sprite(txt, 118, WHITE, True, sc.get("icon")), W / 2, sc.get("text_y", 0.19) * H, 0.8 + 0.2 * eback(t / 0.22), 0, 1)
    w = next((w for w in WORDS if w["f0"] <= i < w["f1"]), None)
    if w:
        key = re.sub(r"[^\wʻ]", "", w["disp"].lower()); col = ACC if key in SPEC["highlight_words"] else WHITE
        put(cnv, text_sprite(w["disp"], 116, col, True), W / 2, 0.725 * H, 0.9 + 0.1 * eout((i - w["f0"]) / 4), 0, 1)
    return cnv

# ---------- segments ----------
def seg_path(sid): return os.path.join(B, f"seg_{sid:02d}.mp4")
def render_seg(sid):
    sc = next(s for s in SCENES if s["id"] == sid); tmp = seg_path(sid) + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp], stdin=subprocess.PIPE)
    for i in range(sc["f0"], sc["f1"]): p.stdin.write(frame(i).tobytes())
    p.stdin.close(); p.wait(); os.replace(tmp, seg_path(sid))
    with open(os.path.join(B, "progress.log"), "a") as f: f.write(f"scene {sid} done: {sc['f1'] - sc['f0']} frames\n")
    return sid

def assemble():
    lst = os.path.join(B, "concat.txt")
    open(lst, "w").write("".join(f"file '{seg_path(s['id'])}'\n" for s in SCENES))
    vid = os.path.join(B, "video.mp4"); subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", vid], check=True)
    import sfx; wav = sfx.mix(SCENES, ts, NF / FPS, TIM["trim"])
    out = os.path.join(ROOT, "qadim_vs_hozir.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", vid, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-t", f"{NF / FPS:.6f}", out], check=True)
    print("wrote", out)

if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "stills":
        for t in args: Image.fromarray(frame(min(fr(float(t)), NF - 1))).save(os.path.join(B, f"still_{float(t):06.2f}.png"))
    elif cmd in ("all", "segs"):
        ids = [int(a) for a in args] or [s["id"] for s in SCENES if not os.path.exists(seg_path(s["id"]))]
        ids.sort(key=lambda s: -next(x["f1"] - x["f0"] for x in SCENES if x["id"] == s))
        with Pool(os.cpu_count()) as pool:
            for sid in pool.imap_unordered(render_seg, ids): print("done", sid, flush=True)
        assemble()
    elif cmd == "assemble": assemble()
