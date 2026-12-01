import json, os, re, sys, math, subprocess, wave
import numpy as np
from functools import lru_cache
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("WORK", os.path.join(HERE, "work"))
FONT_PATH = os.path.join(WORK, "Nunito.ttf")
VOICE = os.path.join(WORK, "voice48.wav")
W, H, FPS, SS = 1080, 1920, 30, 2
SPEC = json.load(open(os.path.join(HERE, "spec.json")))
WORDS = json.load(open(os.path.join(HERE, "timing.json")))
with wave.open(VOICE) as wf: DUR = wf.getnframes() / wf.getframerate()
N = round(DUR * FPS)
SIDS = [s["id"] for s in SPEC["scenes"]]
T0 = {s: 0.0 if s == 1 else min(w["start"] for w in WORDS if w["scene"] == s) for s in SIDS}
F0 = {s: round(T0[s] * FPS) for s in SIDS}
F1 = {s: F0.get(s + 1, N) for s in SIDS}
GOLD, NAVY, CREAM, COOL, WARM, AMBER = (242, 184, 75), (20, 26, 46), (255, 246, 224), (207, 227, 255), (255, 213, 138), (240, 165, 74)
SUB_Y, MARGIN = 0.745 * H, 0.07 * W
GOLD_WORDS = {re.sub(r"[^a-z]", "", w.lower()) for w in SPEC["subtitles"]["look"].split("words ")[1].split(" in gold")[0].split(", ")}

# ---------- scene layout: image(s), camera keys (time, zoom, u, v[, ease]) and overlay effects in source coords ----------
L = {
    1: dict(img="1a", cam=[(0, 1.0, .5, .62), (1, 1.06, .5, .62)], fx=[("fall", dict(at=.55, img="1b")),
        ("glow", dict(img="1a", at=(.47, .46), r=.30, k=.5, warm=1)), ("glow", dict(img="1b", at=(.48, .43), r=.2, k=.3)), ("hook", {})]),
    2: dict(img="2", cam=[(0, 1.0, .5, .5), (1, 1.16, .70, .55)], fx=[
        ("sweep", dict(quad=[(.672, .470), (.803, .478), (.778, .637), (.618, .618)], dur=.45)),
        ("caption", dict(text="2009", at="@15", pos=(.698, .597), rot=11.7, size=32))]),
    3: dict(img="3", cam=[(0, 1.0, .5, .5), (1, 1.12, .43, .47)], fx=[("glow", dict(at=(.5, .53), r=.27, k=.45))]),
    4: dict(img="4", cam=[(0, 1.03, .5, .5), (1, 1.07, .62, .5)], fx=[("bump", dict(at="oninchi", amp=.04)), ("swipe", dict(prev=3)),
        ("caption", dict(text="2010", at="oninchi", pos=(.688, .612), rot=3, size=50))]),
    5: dict(img="5", cam=[(0, 1.0, .5, .5), (1, 1.07, .48, .42)], fx=[("cloud", dict(box=(.335, .09, .66, .21))), ("rain", dict(n=42))]),
    6: dict(img="6", cam=[(0, 1.1, .6, .5), (1, 1.1, .42, .48)], fx=[("dust", dict(box=(.62, .45, 1.0, .76), n=30)), ("vignette", {}), ("whitein", {})]),
    7: dict(img="7", cam=[(0, 1.03, .48, .48), ("@6", 1.03, .48, .48), ("aldov", 1.045, .46, .48), ("aldov+.17", 1.12, .45, .47, "o"), (1, 1.135, .45, .47)],
        fx=[("freeze", dict(n=6)), ("shake", dict(at="@0", n=2, amp=14)), ("puf", dict(at="@6", pos=(.6, .16)))]),
    8: dict(img="8", cam=[(0, 1.0, .5, .52), (1, 1.07, .5, .5)], fx=[("spoton", {})]),
    9: dict(img="9", cam=[(0, 1.8, .5, .63), (1, 1.0, .5, .55, "o")], fx=[("twinkle", dict(pts=[(.353, .414), (.647, .414), (.315, .505), (.686, .505), (.264, .627), (.736, .626)]))]),
    10: dict(img="10", cam=[(0, 1.0, .5, .45), (1, 1.06, .48, .45)], fx=[("bubble", dict(at="izohga", pos=(.5, .185), tip=(.22, .335), w=.84))]),
    11: dict(img="11", cam=[(0, 1.12, .52, .58), (1, 1.12, .52, .44)], fx=[("lanterns", dict(pts=[(.423, .46), (.546, .465), (.689, .461), (.815, .466), (.541, .562), (.673, .562), (.814, .567)]))]),
    12: dict(img="12", cam=[(0, 1.15, .5, .56), (1, 1.15, .5, .40)], fx=[("stars", dict(n=80, pts=[(.555, .429), (.351, .439), (.651, .439), (.26, .531), (.743, .531), (.561, .525), (.308, .661), (.692, .661), (.574, .661)]))]),
    13: dict(img="13", cam=[(0, 1.1, .46, .47), ("yuboring", 1.1, .6, .47), (1, 1.1, .61, .47)], fx=[("plane", dict(a=(.49, .455), c=(.575, .345), b=(.655, .462), at="yuboring"))]),
    14: dict(img="14", cam=[(0, 1.0, .5, .5), (1, 1.08, .4, .55)], fx=[("sand", dict(neck=(.236, .607), to=[(.255, .627), (.262, .63), (.27, .632), (.278, .632), (.266, .624), (.284, .628)], at="muhim"))]),
    15: dict(img="15", cam=[(0, 1.0, .5, .55), (1, 1.08, .49, .6)], fx=[("pulse", dict(pts=[(.439, .668), (.508, .668), (.561, .666), (.473, .641)], house=(.49, .66)))]),
    16: dict(img="16", cam=[(0, 1.03, .5, .45), (1, 1.06, .5, .44)], fx=[("shake", dict(at="ajrimlar", n=6, amp=12)), ("crack", dict(at="ajrimlar", pos=(.505, .42)))]),
    17: dict(img="17", cam=[(0, 1.0, .5, .55), (1, 1.06, .49, .62)], fx=[("ping", dict(at=-1, pos=(.893, .672)))]),
}

# ---------- time helpers ----------
def key(w): return re.sub(r"[^a-z]", "", w.lower())
def disp(w): return re.sub(r"([oOgG])'", "\\1ʻ", w).replace("'", "ʼ").strip("\".,:;—")
def swords(sid): return [w for w in WORDS if w["scene"] == sid]
def wt(sid, k): return swords(sid)[k]["start"] if isinstance(k, int) else next(w["start"] for w in swords(sid) if key(w["text"]).startswith(k))
def sdur(sid): return (F1[sid] - F0[sid]) / FPS
def TT(sid, r):
    if not isinstance(r, str): return T0[sid] + r * sdur(sid)
    k, _, off = r.partition("+")
    return (T0[sid] + int(k[1:]) / FPS if k[0] == "@" else wt(sid, k)) + float(off or 0)
def ease(x, kind="io"):
    x = min(max(x, 0.0), 1.0)
    return {"io": x * x * (3 - 2 * x), "o": 1 - (1 - x) ** 3, "i": x ** 2, "l": x}[kind]
def lerp(a, b, e): return a + (b - a) * e

# ---------- images ----------
def zmax(sid): return round(max(k[1] for k in L[sid]["cam"]) * 1.07, 3)
def cover_path(name, zm): return os.path.join(WORK, "cache", f"{name}_{zm}.png")
@lru_cache(None)
def cover(name, zm):
    src = Image.open(os.path.join(WORK, "frames", f"{name}.png")).convert("RGB")
    Wc, Hc = round(W * zm), round(H * zm); sc = max(Wc / src.width, Hc / src.height)
    dx, dy = (src.width * sc - Wc) / 2, (src.height * sc - Hc) / 2
    p = cover_path(name, zm)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        src.resize((round(src.width * sc), round(src.height * sc)), Image.LANCZOS).crop((round(dx), round(dy), round(dx) + Wc, round(dy) + Hc)).save(p)
    return Image.open(p).convert("RGB"), (src.width * sc, src.height * sc, dx, dy)

class Cam:
    def __init__(s, name, zm, z, u, v, sx=1, sy=1, ox=0, oy=0):
        s.im, (s.iw, s.ih, s.dx, s.dy) = cover(name, zm)
        Wc, Hc = s.im.size; s.bw, s.bh = Wc / (z * sx), Hc / (z * sy)
        cx = min(max(u * s.iw - s.dx, s.bw / 2), Wc - s.bw / 2) - ox * s.bw / W
        cy = min(max(v * s.ih - s.dy, s.bh / 2), Hc - s.bh / 2) - oy * s.bh / H
        cx, cy = min(max(cx, s.bw / 2), Wc - s.bw / 2), min(max(cy, s.bh / 2), Hc - s.bh / 2)
        s.box = (cx - s.bw / 2, cy - s.bh / 2, cx + s.bw / 2, cy + s.bh / 2)
    def frame(s): return np.array(s.im.resize((W, H), Image.BICUBIC, box=s.box))
    def P(s, u, v): return ((u * s.iw - s.dx - s.box[0]) * W / s.bw, (v * s.ih - s.dy - s.box[1]) * H / s.bh)

# ---------- sprites and compositing ----------
def rgba_ss(w, h, fn):
    im = Image.new("RGBA", (round(w * SS), round(h * SS)), (0, 0, 0, 0)); fn(ImageDraw.Draw(im), SS, im)
    return im.convert("RGBa").resize((round(w), round(h)), Image.LANCZOS)

def put(fr, spr, x, y, s=1.0, a=1.0, rot=0.0, add=False):
    if a <= 0.003 or s <= 0.01: return
    w, h = spr.size; c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    hw, hh = (abs(w * c) + abs(h * sn)) * s / 2 + 2, (abs(w * sn) + abs(h * c)) * s / 2 + 2
    X0, Y0, X1, Y1 = max(math.floor(x - hw), 0), max(math.floor(y - hh), 0), min(math.ceil(x + hw), W), min(math.ceil(y + hh), H)
    if X0 >= X1 or Y0 >= Y1: return
    px, py, A, B, D, E = x - X0, y - Y0, c / s, sn / s, -sn / s, c / s
    p = np.asarray(spr.transform((X1 - X0, Y1 - Y0), Image.AFFINE, (A, B, w / 2 - A * px - B * py, D, E, h / 2 - D * px - E * py), resample=Image.BICUBIC), np.float32) * (a / 255)
    d = fr[Y0:Y1, X0:X1].astype(np.float32)
    d = 255 - (255 - d) * (1 - p[..., :3]) if add else d * (1 - p[..., 3:]) + p[..., :3] * 255
    fr[Y0:Y1, X0:X1] = np.clip(d + 0.5, 0, 255)

@lru_cache(None)
def glow(r, col, aspect=1.0, core=0.0):
    r = max(2, int(r)); h = max(2, int(r * aspect)); y, x = np.mgrid[-h:h, -r:r] + 0.5
    d = np.sqrt((x / r) ** 2 + (y / h) ** 2); g = np.exp(-(d * 2.2) ** 2) + core * np.exp(-(d * 7) ** 2)
    g = np.clip(g, 0, 1)[..., None]; c = np.array(col, np.float32) / 255
    c = np.clip(c + core * np.exp(-(d * 7) ** 2)[..., None] * (1 - c), 0, 1)
    return Image.fromarray(np.uint8(np.concatenate([c * g, g], 2) * 255 + 0.5), "RGBa")

@lru_cache(None)
def font(size):
    f = ImageFont.truetype(FONT_PATH, int(size)); f.set_variation_by_axes([900]); return f

def runs(text, f):
    x, out = 0.0, []
    for piece in filter(None, re.split("([ʻʼ])", text)):
        if piece in "ʻʼ": l, r = ink(piece, f); g = f.size * .05; out.append((piece, x + g - l)); x += 2 * g + r - l
        else: out.append((piece, x)); x += f.getlength(piece)
    return out, x

@lru_cache(None)
def ink(ch, f):
    im = Image.new("L", (f.size * 2, f.size * 2)); ImageDraw.Draw(im).text((f.size // 2, 0), ch, font=f, fill=255); b = im.getbbox()
    return b[0] - f.size // 2, b[2] - f.size // 2

def tlen(text, size): return runs(text, font(size))[1]
def draw_t(d, org, text, f, **kw):
    for piece, x in runs(text, f)[0]: d.text((org[0] + x, org[1]), piece, font=f, **kw)
def bbox_t(text, f, stroke=0):
    b = [(x + q[0], q[1], x + q[2], q[3]) for p, x in runs(text, f)[0] for q in [f.getbbox(p, stroke_width=stroke)]]
    return tuple(round(v) for v in (min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b)))

@lru_cache(None)
def text_spr(text, size, col=(255, 255, 255), outline=6, shadow=True):
    f = font(size * SS); o = outline * SS; x0, y0, x1, y1 = bbox_t(text, f, o); pad = 14 * SS
    im = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad + 8 * SS), (0, 0, 0, 0)); org = (pad - x0, pad - y0)
    if shadow:
        sh = Image.new("L", im.size, 0); draw_t(ImageDraw.Draw(sh), (org[0], org[1] + 5 * SS), text, f, fill=150, stroke_width=o, stroke_fill=150)
        im.putalpha(sh.filter(ImageFilter.GaussianBlur(5 * SS)))
    draw_t(ImageDraw.Draw(im), org, text, f, fill=col, stroke_width=o, stroke_fill=NAVY)
    return im.convert("RGBa").resize((im.width // SS, im.height // SS), Image.LANCZOS)

def comp(dst, src, xy):
    a = Image.new("RGBa", dst.size); a.paste(src, xy); a = np.asarray(a, np.float32)
    return Image.fromarray(np.uint8(np.clip(np.asarray(dst, np.float32) * (1 - a[..., 3:] / 255) + a + .5, 0, 255)), "RGBa")

def fit_size(text, size, maxw, **kw):
    while text_spr(text, size, **kw).width - 28 > maxw: size -= 2
    return size

# ---------- icons (flat, gold) ----------
@lru_cache(None)
def ring_icon(s):
    def fn(d, k, im):
        r, t = s * .34 * k, s * .085 * k; cx, cy = s * .5 * k, s * .62 * k
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=GOLD, width=round(t))
        g = s * .17 * k; d.polygon([(cx, cy - r - g * 1.25), (cx + g, cy - r - g * .2), (cx, cy - r + g * .75), (cx - g, cy - r - g * .2)], fill=(250, 250, 255), outline=GOLD, width=round(t * .55))
    return rgba_ss(s, s, fn)

@lru_cache(None)
def caption_spr(text, size):
    ts, ic = text_spr(text, size, outline=0, shadow=False), ring_icon(round(size * 1.05)); pad, gap = round(size * .45), round(size * .12)
    w, h = ts.width - 28 + gap + ic.width + 2 * pad, round(size * 1.45)
    out = rgba_ss(w, h, lambda d, k, im: d.rounded_rectangle((k, k, (w - 1) * k, (h - 1) * k), radius=h * k / 2, fill=NAVY + (230,), outline=GOLD, width=round(3 * k)))
    out = comp(out, ts, (pad - 14, (h - ts.height) // 2 + 2))
    return comp(out, ic, (w - pad - ic.width, (h - ic.height) // 2 - round(size * .08)))

def bubble_shape(d, k, w, h, tail, ow, fill=CREAM):
    d.polygon([(p[0] * k, p[1] * k) for p in tail], fill=GOLD)
    d.rounded_rectangle((ow / 2 * k, ow / 2 * k, (w - ow / 2) * k, (h - ow / 2) * k), radius=min(h, w) * .32 * k, fill=fill, outline=GOLD, width=round(ow * k))
    d.polygon([((p[0] + (ow * .9 if i == 0 else -ow * .9 if i == 2 else 0)) * k, (p[1] - (ow * 1.2 if i != 1 else ow * 1.7)) * k) for i, p in enumerate(tail)], fill=fill)

@lru_cache(None)
def comment_spr(text, w, tdx, tdy):
    size = fit_size(text, 58, w * .86, col=NAVY, outline=0, shadow=False); ts = text_spr(text, size, col=NAVY, outline=0, shadow=False)
    h = round(ts.height - 28 + size + 44); tipx, tiph = w / 2 + tdx, round(tdy - h / 2); tail = [(tipx - 40, h - 6), (tipx, h + tiph), (tipx + 34, h - 6)]
    out = rgba_ss(w, h + tiph + 4, lambda d, k, im: bubble_shape(d, k, w, h, tail, 7))
    return comp(out, ts, ((w - ts.width) // 2, 16)), h, 16 + ts.height - 22 + size * .5 - h / 2

@lru_cache(None)
def lantern():
    w, h = 64, 46; tail = [(16, h - 4), (14, h + 12), (32, h - 4)]
    return rgba_ss(w, h + 16, lambda d, k, im: bubble_shape(d, k, w, h, tail, 4))

@lru_cache(None)
def dot(s, col, edge=None):
    return rgba_ss(s, s, lambda d, k, im: d.ellipse((.5 * k, .5 * k, (s - .5) * k, (s - .5) * k), fill=col, outline=edge, width=round(k) if edge else 0))

@lru_cache(None)
def drop():
    def fn(d, k, im):
        d.ellipse((1 * k, 9 * k, 11 * k, 19 * k), fill=(176, 208, 242, 235)); d.polygon([(6 * k, 0), (1.3 * k, 13 * k), (10.7 * k, 13 * k)], fill=(176, 208, 242, 235))
        d.ellipse((3.5 * k, 11 * k, 6 * k, 14.5 * k), fill=(240, 248, 255, 230))
    return rgba_ss(12, 20, fn)

@lru_cache(None)
def plane():
    def fn(d, k, im):
        P = lambda pts: [(x * k, y * k) for x, y in pts]
        d.polygon(P([(92, 26), (2, 2), (30, 26)]), fill=(248, 211, 128)); d.polygon(P([(92, 26), (30, 26), (2, 50)]), fill=GOLD)
        d.polygon(P([(92, 26), (30, 26), (24, 40)]), fill=(201, 143, 46))
    return rgba_ss(94, 52, fn)

@lru_cache(None)
def puff(s):
    return rgba_ss(s, s, lambda d, k, im: d.ellipse((1 * k, 1 * k, (s - 1) * k, (s - 1) * k), fill=(168, 176, 186, 230), outline=(130, 138, 150, 230), width=round(2 * k)))

# ---------- effects: (phase, fn); phase 0 = time, 1 = camera, 2 = draw ----------
def rnd(seed, n, *cols): return np.random.RandomState(seed).rand(n, cols[0]) if cols else np.random.RandomState(seed).rand(n)

def fx_freeze(c, p):
    if c.k < p["n"]: c.tc = T0[c.sid]

def fx_fall(c, p):
    k = c.f - round(TT(c.sid, p["at"]) * FPS)
    if 0 <= k < 4: c.oy += .03 * H * ease((k + 1) / 4, "i")
    elif k >= 4:
        c.img, q = p["img"], k - 4
        if q < 3: c.sx *= 1 + .06 * (1 - q / 3); c.sy *= 1 - .03 * (1 - q / 3)

def fx_bump(c, p):
    x = (c.t - TT(c.sid, p["at"])) * FPS
    if 0 <= x < 10: c.z *= 1 + p["amp"] * math.sin(math.pi * x / 10)

def fx_shake(c, p):
    k = c.f - round(TT(c.sid, p["at"]) * FPS)
    if 0 <= k < p["n"]:
        a = p["amp"] * (1 - k / p["n"] * .6); c.ox += a * (1, -.8, .6, -.5, .35, -.2)[k % 6]; c.oy += a * (-.6, .5, -.4, .45, -.3, .2)[k % 6]
        c.z = max(c.z, 1 + 2.4 * p["amp"] / W)

def flick(t, seed=0):
    return .5 + .25 * math.sin(2 * math.pi * 5.3 * t + seed) * math.sin(2 * math.pi * 1.1 * t) + .25 * math.sin(2 * math.pi * 2.7 * t + 1.7 + seed)

def fx_glow(c, p):
    if p.get("img", c.img) != c.img: return
    w = .5 + .5 * math.sin(2 * math.pi * 1.3 * c.t + 2 * math.sin(2 * math.pi * .45 * c.t)) if p.get("warm") else .15
    col = tuple(round(lerp(a, b, w)) for a, b in zip(COOL, WARM)); x, y = c.P(*p["at"])
    put(c.fr, glow(round(p["r"] * W * c.s), col), x, y, a=p["k"] * (.55 + .45 * flick(c.t)), add=True)

def fx_hook(c, p):
    a, b = SPEC["hook"]["on_screen_text"].split(". ")
    s = 1 + .012 * math.sin(2 * math.pi * c.t / 1.4)
    put(c.fr, text_spr(a + ".", fit_size(a + ".", 80, W - 2 * MARGIN)), W / 2, .135 * H, s)
    put(c.fr, text_spr(b, 108, GOLD), W / 2, .2 * H, s)

def fx_sweep(c, p):
    x = (c.t - T0[c.sid]) / p["dur"]
    if not 0 <= x <= 1.2: return
    q = np.array([c.P(*uv) for uv in p["quad"]]); x0, y0 = q.min(0).astype(int) - 2; x1, y1 = q.max(0).astype(int) + 3
    m = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS)); ImageDraw.Draw(m).polygon([((a - x0) * SS, (b - y0) * SS) for a, b in q], fill=255)
    m = np.asarray(m.resize((x1 - x0, y1 - y0), Image.LANCZOS), np.float32) / 255
    yy, xx = np.mgrid[y0:y1, x0:x1] + .5; top, bot = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2; ax = bot - top
    s = ((xx - top[0]) * ax[0] + (yy - top[1]) * ax[1]) / (ax @ ax)
    band = np.exp(-((s - (1.15 - 1.3 * ease(x, "io"))) / .09) ** 2) * .85 + .12 * (s > 1.15 - 1.3 * ease(x, "io"))
    g = (m * band)[..., None] * min(1, (1.2 - x) * 5); sub = c.fr[y0:y1, x0:x1].astype(np.float32)
    c.fr[y0:y1, x0:x1] = np.clip(255 - (255 - sub) * (1 - g * np.array([.92, .96, 1.0])), 0, 255)

def pop(x): return 0 if x < 0 else (1.12 * ease(x / 4, "o") if x < 4 else 1.12 - .12 * ease((x - 4) / 3)) if x < 7 else 1

def fx_caption(c, p):
    x = (c.t - TT(c.sid, p["at"])) * FPS
    if x >= 0: put(c.fr, caption_spr(p["text"], p["size"]), *c.P(*p["pos"]), s=c.s * pop(x), rot=p["rot"])

@lru_cache(None)
def swipe_prev(sid): return render_scene(sid, (F1[sid] - 1) / FPS)

def fx_swipe(c, p):
    if c.k >= 6: return
    d = round(H * ease((c.k + 1) / 7, "io")); prev = swipe_prev(p["prev"])
    c.fr[:] = np.concatenate([prev[d:], c.fr[:d]])

@lru_cache(None)
def cloud_sprite(name, zm, box):
    im, (iw, ih, dx, dy) = cover(name, zm); b = (round(box[0] * iw - dx), round(box[1] * ih - dy), round(box[2] * iw - dx), round(box[3] * ih - dy))
    a = np.asarray(im.crop(b).convert("HSV"), np.float32) / 255
    m = ndimage.binary_fill_holes(ndimage.binary_closing((a[..., 1] < .3) & (a[..., 2] > .25), iterations=4))
    lab, n = ndimage.label(m); m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = ndimage.gaussian_filter(ndimage.binary_dilation(m, iterations=3).astype(np.float32), 1.5)
    rgba = np.dstack([np.asarray(im.crop(b), np.float32) * m[..., None], m * 255])
    return Image.fromarray(np.uint8(rgba + .5), "RGBa"), ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def cloud_bob(t): return 1.045 + .015 * math.sin(2 * math.pi * t / 1.7), 2.2 * math.sin(2 * math.pi * t / 1.7 + 1.2)

def fx_cloud(c, p):
    spr, cen = cloud_sprite(c.img, c.zm, p["box"]); s, dy = cloud_bob(c.t); x, y = c.P(*cen)
    put(c.fr, spr, x, y + dy * c.s, s=s * c.s / c.zm)

def fx_rain(c, p):
    r = rnd(5, p["n"], 4); s, dy = cloud_bob(c.t); spr = drop()
    for u, ph, per, end in r:
        x = ((c.t - T0[c.sid]) / (.75 + .45 * per) + ph) % 1
        v = .195 + (.34 + .08 * end) * x * x + 0.012 * (1 - x) * (s - 1.045) / .015
        X, Y = c.P(.37 + .27 * u, v); put(c.fr, spr, X, Y + dy * c.s * (1 - x), s=c.s * (.8 + .4 * per), a=min(1, x * 8, (1 - x) * 6) * .85)

def fx_dust(c, p):
    u0, v0, u1, v1 = p["box"]; spr = glow(15, (255, 238, 200), core=1.0)
    for i, (a, b, sp, ph, sz) in enumerate(rnd(6, p["n"], 5)):
        x = (a - (c.t * (.025 + .03 * sp))) % 1; y = b + .03 * math.sin(2 * math.pi * (c.t * (.2 + .2 * sp) + ph))
        X, Y = c.P(u0 + (u1 - u0) * x, v0 + (v1 - v0) * y); put(c.fr, spr, X, Y, s=c.s * (.6 + .9 * sz), a=.85 * min(1, x * 6, (1 - x) * 6), add=True)

@lru_cache(None)
def vignette():
    y, x = np.mgrid[0:H, 0:W] + .5; r = np.sqrt(((x - W / 2) / (W * .62)) ** 2 + ((y - H / 2) / (H * .58)) ** 2)
    a = (.42 * np.clip((r - .55) / .6, 0, 1) ** 1.6).astype(np.float32)[..., None]; return 1 - a, a * np.array([226, 150, 80], np.float32)

def fx_vignette(c, p):
    m, add = vignette(); c.fr[:] = np.clip(c.fr * m + add, 0, 255)

def fx_whitein(c, p):
    if c.k < 4: c.fr[:] = c.fr * (1 - (.85, .6, .35, .12)[c.k]) + 255 * (.85, .6, .35, .12)[c.k]

def fx_puf(c, p):
    x = c.t - TT(c.sid, p["at"])
    if not 0 <= x < .6: return
    X, Y = c.P(*p["pos"]); e = ease(x / .6, "o")
    for i, (ang, sp, sz) in enumerate(rnd(7, 14, 3)):
        a = 2 * math.pi * (i / 14 + ang * .07); d = (40 + 110 * sp) * e * c.s
        put(c.fr, puff(round(26 + 30 * sz)), X + d * math.cos(a), Y + d * math.sin(a) * .8, s=c.s * (.5 + .7 * e), a=(1 - e) ** 1.3)
    put(c.fr, puff(70), X, Y, s=c.s * (.6 + 1.2 * e), a=(1 - e) ** 2 * .9)

def fx_spoton(c, p):
    if c.k < 3: c.fr[:] = c.fr * (0, .5, 1)[c.k]

def fx_twinkle(c, p):
    for i, uv in enumerate(p["pts"]):
        X, Y = c.P(*uv); put(c.fr, glow(round(44 * c.s), COOL, core=.6), X, Y, a=.35 + .35 * (.5 + .5 * math.sin(2 * math.pi * c.t * (1.1 + .23 * i) + i * 1.9)), add=True)

def fx_bubble(c, p):
    x = (c.t - TT(c.sid, p["at"])) * FPS
    if x < 0: return
    w = round(p["w"] * W); X, Y = c.P(*p["pos"]); tx, ty = c.P(*p["tip"])
    spr, h, dy = comment_spr(SPEC["scenes"][c.sid - 1]["on_screen_text"], w, round((tx - X) / c.s), round((ty - Y) / c.s))
    s = c.s * pop(x); cy = Y + (spr.height / 2 - h / 2) * s
    put(c.fr, glow(round(w * .55 * c.s), WARM, .4), X, Y, a=.25 * min(1, x / 4), add=True); put(c.fr, spr, X, cy, s=s)
    for i in range(3):
        b = max(0, math.sin(2 * math.pi * (c.t * 1.6 - i * .18))) ** 2
        put(c.fr, dot(18, (120, 110, 100)), X + (i - 1) * 34 * s, Y + (dy - 8 * b) * s, s=s, a=min(1, x / 4) * (.55 + .45 * b))

def fx_lanterns(c, p):
    times = [w["start"] for w in swords(c.sid)]; spr, halo = lantern(), glow(70, WARM)
    for i, uv in enumerate(p["pts"]):
        x = c.t - (times[i % len(times)] + (i // len(times)) * .12)
        if x < 0: continue
        X, Y = c.P(uv[0] + .012 * math.sin(2 * math.pi * (x * .7 + i * .3)), uv[1] - .045 - .11 * x - .01 * x * x)
        put(c.fr, halo, X, Y, s=c.s, a=.45, add=True); put(c.fr, spr, X, Y, s=c.s * pop(x * FPS) * .9)

def fx_stars(c, p):
    T = sdur(c.sid); spr, star = lantern(), glow(20, CREAM, core=1.0)
    for i, (a, b, d, ph, tu, tv) in enumerate(rnd(12, p["n"], 6)):
        ts = T * .95 * (i / p["n"]) ** .5; x = (c.t - T0[c.sid] - ts) / (1.1 + .6 * d)
        if x < 0: continue
        su, sv = p["pts"][i % len(p["pts"])]; e = ease(min(x, 1), "io"); gu, gv = .04 + .92 * tu, .02 + .36 * tv
        X, Y = c.P(lerp(su, gu, e) + .02 * math.sin(6 * x + i), lerp(sv - .04, gv, e))
        tw = .65 + .35 * math.sin(2 * math.pi * (c.t * (.8 + .5 * ph)) + 7 * i)
        put(c.fr, star, X, Y, s=c.s * (.6 + .5 * a), a=min(1, x * 1.5) * tw, add=True)
        if x < 1: put(c.fr, spr, X, Y, s=c.s * lerp(.75, .12, e) * pop(x * 40), a=1 - ease(max(0, x - .6) / .4))

def bez(a, b, cc, e): return [(1 - e) ** 2 * a[i] + 2 * (1 - e) * e * cc[i] + e * e * b[i] for i in (0, 1)]

def fx_plane(c, p):
    t0, t1 = T0[c.sid], TT(c.sid, p["at"]); x = min(1, (c.t - t0) / (t1 - t0))
    for j in range(1, 9):
        q = x - j * .035
        if q > 0: put(c.fr, dot(9, CREAM), *c.P(*bez(p["a"], p["b"], p["c"], ease(q, "io"))), s=c.s * (1 - j / 10), a=.4 * (1 - j / 9) * (1 if x < 1 else max(0, 1 - (c.t - t1) * 3)))
    e = ease(x, "io"); X, Y = c.P(*bez(p["a"], p["b"], p["c"], e)); e2 = min(1, e + .01); X2, Y2 = c.P(*bez(p["a"], p["b"], p["c"], e2))
    rot = math.degrees(math.atan2(Y2 - Y, X2 - X)) if x < 1 else 8 + 3 * math.sin(c.t * 4)
    put(c.fr, glow(round(60 * c.s), WARM), X, Y, a=.3, add=True); put(c.fr, plane(), X, Y + (0 if x < 1 else 3 * math.sin(c.t * 5)), s=c.s, rot=rot)

def fx_sand(c, p):
    t1 = TT(c.sid, p["at"]); spr = dot(9, (232, 190, 92), (168, 120, 42))
    for i, to in enumerate(p["to"]):
        ts = T0[c.sid] + .1 + i * .12; x = ease((c.t - ts) / (t1 - ts), "o")
        if c.t >= ts: put(c.fr, spr, *c.P(lerp(p["neck"][0], to[0], x), lerp(p["neck"][1], to[1], x) + .002 * math.sin(math.pi * x)), s=c.s)

def fx_pulse(c, p):
    k = .5 + .5 * math.sin(2 * math.pi * c.t / 1.6)
    put(c.fr, glow(round(150 * c.s), AMBER), *c.P(*p["house"]), a=.18 + .12 * k, add=True)
    for i, uv in enumerate(p["pts"]): put(c.fr, glow(round(34 * c.s), AMBER, core=.5), *c.P(*uv), a=.35 + .4 * k, add=True)

def fx_crack(c, p):
    x = c.t - TT(c.sid, p["at"]); X, Y = c.P(*p["pos"])
    a = .25 + .1 * flick(c.t, 2) if x < 0 else 1.0 * math.exp(-x / .18) + (.3 + .3 * flick(c.t * 1.6, 1)) * min(1, x / .25)
    put(c.fr, glow(round(95 * c.s), AMBER, 2.6, core=.8), X, Y, a=min(1, a), add=True)

def fx_ping(c, p):
    x = c.t - wt(c.sid, p["at"])
    if 0 <= x < .7: put(c.fr, glow(round(120 * c.s), COOL, core=.4), *c.P(*p["pos"]), a=math.sin(math.pi * x / .7) ** 1.5 * .9, add=True)

FX = {n[3:]: (0 if n == "fx_freeze" else 1 if n in ("fx_fall", "fx_bump", "fx_shake") else 2, f) for n, f in globals().items() if n.startswith("fx_")}

# ---------- frame ----------
class Ctx: pass

def cam_at(sid, t):
    keys = [(TT(sid, k[0]),) + tuple(k[1:]) for k in L[sid]["cam"]]
    if t <= keys[0][0]: return keys[0][1:4]
    for a, b in zip(keys, keys[1:]):
        if t <= b[0]: e = ease((t - a[0]) / max(b[0] - a[0], 1e-6), b[4] if len(b) > 4 else "io"); return tuple(lerp(a[i], b[i], e) for i in (1, 2, 3))
    return keys[-1][1:4]

def render_scene(sid, t):
    c = Ctx(); c.sid, c.t, c.tc, c.f = sid, t, t, round(t * FPS); c.k = c.f - F0[sid]; c.img, c.zm = L[sid]["img"], zmax(sid)
    c.sx = c.sy = 1.0; c.ox = c.oy = 0.0; fx = [(FX[n], p) for n, p in L[sid]["fx"]]
    for ph in (0, 1, 2):
        if ph == 1: c.z, c.u, c.v = cam_at(sid, c.tc)
        if ph == 2:
            cam = Cam(c.img, c.zm, c.z, c.u, c.v, c.sx, c.sy, c.ox, c.oy); c.fr, c.P, c.s = cam.frame(), cam.P, cam.im.width / cam.bw
        for (q, fn), p in fx:
            if q == ph: fn(c, p)
    return c.fr

def subtitle(fr, t):
    ws = [w for w in WORDS if round(w["start"] * FPS) <= round(t * FPS)]
    if not ws or ws[-1]["scene"] == 18: return
    w = ws[-1]; nxt = WORDS[WORDS.index(w) + 1]["start"] if w is not WORDS[-1] else DUR
    if t > min(nxt, w["end"] + .6): return
    text = disp(w["text"]); col = GOLD if key(w["text"]) in GOLD_WORDS else (255, 255, 255)
    k = round(t * FPS) - round(w["start"] * FPS); put(fr, text_spr(text, fit_size(text, 104, W - 2 * MARGIN, col=col), col), W / 2, SUB_Y, .92 + .08 * min(1, k / 2))

# ---------- end card ----------
@lru_cache(None)
def gold_spr(text, size):
    f = font(size * SS); x0, y0, x1, y1 = bbox_t(text, f); pad = 16 * SS; w, h = x1 - x0 + 2 * pad, y1 - y0 + 2 * pad; org = (pad - x0, pad - y0)
    mask = Image.new("L", (w, h)); draw_t(ImageDraw.Draw(mask), org, text, f, fill=255)
    sh = Image.new("L", (w, h)); draw_t(ImageDraw.Draw(sh), (org[0], org[1] + 4 * SS), text, f, fill=170, stroke_width=3 * SS, stroke_fill=170)
    stops = np.array([(138, 106, 31), (247, 231, 161), (201, 162, 39)], np.float32); ys = np.clip((np.arange(h) - pad) / (h - 2 * pad), 0, 1)
    grad = np.stack([np.interp(ys, [0, .5, 1], stops[:, i]) for i in range(3)], -1)[:, None, :] * np.ones((1, w, 1))
    out = Image.new("RGBA", (w, h)); out.putalpha(sh.filter(ImageFilter.GaussianBlur(6 * SS)))
    for col, off in (((92, 70, 20), (2 * SS, 2 * SS)), ((255, 246, 214), (-1.5 * SS, -1.5 * SS))):
        lay = Image.new("RGBA", (w, h), col); lay.putalpha(mask.transform(mask.size, Image.AFFINE, (1, 0, -off[0], 0, 1, -off[1]), resample=Image.BICUBIC)); out = Image.alpha_composite(out, lay)
    fill = Image.fromarray(np.uint8(grad), "RGB").convert("RGBA"); fill.putalpha(mask); out = Image.alpha_composite(out, fill)
    m = mask.resize((w // SS, h // SS), Image.LANCZOS)
    return out.convert("RGBa").resize((w // SS, h // SS), Image.LANCZOS), np.asarray(m, np.float32) / 255

def wrap2(words, size):
    best = min(range(1, len(words)), key=lambda i: max(tlen(" ".join(words[:i]), size), tlen(" ".join(words[i:]), size)))
    return [words[:best], words[best:]]

@lru_cache(None)
def end_layout():
    ec = SPEC["end_card"]; names, (l1, _, l3) = ec["names"], ec["lines"]; lim = W - 2 * MARGIN
    text1 = re.sub(r"\d+", str(len(names)), disp(l1["text"])).split()
    fits = lambda size, lines: max(gold_spr(" ".join(l), size)[0].width - 32 for l in lines) <= lim
    s1 = 78
    while not fits(s1, wrap2(text1, s1)): s1 -= 2
    s2 = 66
    while not fits(s2, [[n] for n in names]): s2 -= 2
    w3 = [disp(w) for w in l3["text"].split()]; s3 = 72
    while not fits(s3, wrap2(w3, s3)): s3 -= 2
    els, sp = [], swords(18); tch, tr, tk = wt(18, "chiqdi"), wt(18, "rahmat"), wt(18, "keyingisida")
    for i, l in enumerate(wrap2(text1, s1)): els.append((gold_spr(" ".join(l), s1), W / 2, .19 * H + i * s1 * 1.18, tch, None))
    for i, n in enumerate(names): els.append((gold_spr(n, s2), W / 2, .46 * H + (i - 2) * s2 * 1.32, tr + i * (tk - tr) / len(names), i))
    times = iter(w["start"] for w in sp[[key(w["text"]) for w in sp].index("rahmat"):])
    for i, l in enumerate(wrap2(w3, s3)):
        x = W / 2 - tlen(" ".join(l), s3) / 2
        for wd in l:
            g = gold_spr(wd, s3); wl = tlen(wd, s3); els.append((g, x + wl / 2, .70 * H + i * s3 * 1.22, next(times), None)); x += wl + tlen(" ", s3)
    return els

@lru_cache(None)
def end_bg():
    im = Image.fromarray(render_scene(17, (F1[17] - 1) / FPS)).filter(ImageFilter.GaussianBlur(.02 * W))
    return np.uint8(np.asarray(im, np.float32) * .45)

def sparks(fr, x0, y0, w, age, seed):
    if age > .6: return
    cols = [GOLD, (232, 145, 58), (255, 250, 235)]
    for i, (px, py, ang, sp, ci, sz) in enumerate(rnd(100 + seed, 26, 6)):
        d = (140 + 300 * sp) * age; a = 2 * math.pi * ang
        X, Y = x0 + (px - .5) * w * .9 + d * math.cos(a), y0 + (py - .5) * 40 + d * math.sin(a) + 260 * age * age
        put(fr, glow(round(9 + 9 * sz), cols[0 if ci < .5 else 1 if ci < .85 else 2], core=1.0), X, Y, a=(1 - age / .6) ** 1.2, add=True)

def end_card(t):
    fr = end_bg().copy(); ts = N / FPS - .8
    for (spr, m), x, y, ta, sp in end_layout():
        k = round(t * FPS) - round(ta * FPS)
        if k < 0: continue
        e = ease(min(1, (k + 1) / 6), "o"); yy = y + .03 * H * (1 - e); put(fr, spr, x, yy, a=e)
        if sp is not None: sparks(fr, x, y, spr.width, t - ta, sp)
        if t >= ts:
            h, w = m.shape; X0, Y0 = round(x - w / 2), round(yy - h / 2); yg, xg = np.mgrid[Y0:Y0 + h, X0:X0 + w]
            band = np.exp(-(((xg + yg) - lerp(-400, W + H + 400, (t - ts) / .8)) / 130) ** 2) * m * e * .8
            sub = fr[max(Y0, 0):Y0 + h, max(X0, 0):X0 + w]; b = band[max(0, -Y0):max(0, -Y0) + sub.shape[0], max(0, -X0):max(0, -X0) + sub.shape[1], None]
            sub[:] = np.clip(255 - (255 - sub.astype(np.float32)) * (1 - b * np.array([1, .93, .75])), 0, 255)
    return fr

def frame(f):
    t = f / FPS; sid = max(s for s in SIDS if F0[s] <= f)
    fr = end_card(t) if sid == 18 else render_scene(sid, t)
    subtitle(fr, t); return fr

# ---------- segments, audio, mux ----------
def seg_path(sid): return os.path.join(WORK, "segs", f"s{sid:02d}.mp4")

def render_seg(sid):
    n = F1[sid] - F0[sid]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1", seg_path(sid) + ".part.mp4"], stdin=subprocess.PIPE)
    for f in range(F0[sid], F1[sid]): p.stdin.write(frame(f).tobytes())
    p.stdin.close(); p.wait(); os.replace(seg_path(sid) + ".part.mp4", seg_path(sid))
    print(f"seg {sid} done ({n} frames)", flush=True); return sid

SR = 48000
def tone(f, d, dec, h=((1, 1),), att=.004):
    t = np.arange(int(d * SR)) / SR; return sum(a * np.sin(2 * np.pi * f * m * t) for m, a in h) * np.exp(-t / dec) * np.minimum(1, t / att)
def noise(d, lo, hi, seed=0):
    x = np.random.RandomState(seed).randn(int(d * SR)); F = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / SR); F[(fr < lo) | (fr > hi)] = 0
    y = np.fft.irfft(F, len(x)); return y / (np.abs(y).max() + 1e-9)
def env(n, a, r): t = np.arange(n) / SR; return np.minimum(1, t / a) * np.exp(-t / r)
def sweep(f0, f1, d, dec): t = np.arange(int(d * SR)) / SR; return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR) * env(len(t), .003, dec)
def whoosh(d, lo=300, hi=2500, seed=1): x = noise(d, lo, hi, seed); return x * np.sin(np.pi * np.arange(len(x)) / len(x)) ** 2
def melody():
    out = np.zeros(int(1.2 * SR))
    for i, (f, st) in enumerate(zip((587, 740, 880, 988, 880, 740, 880), np.arange(7) * .16)):
        n = tone(f, .2, .12, ((1, 1), (2, .5), (3, .3), (4, .15)), .01); o = int(st * SR); out[o:o + len(n)] += n
    return np.convolve(out, np.ones(8) / 8, "same")

def sfx_events():
    ev = [(0.0, tone(196, 1.0, .35, ((1, 1), (1.5, .4), (2, .25)), .02), .7), (0.0, melody(), .35)]
    cut = (round(TT(1, .55) * FPS) + 4) / FPS; ev.append((cut, sweep(140, 60, .22, .06), 1.0))
    ev += [(T0[2], whoosh(.3, 500, 3500), .5), (wt(3, "uylanyapti"), sweep(95, 50, .6, .2), 1.0), (T0[4], whoosh(.25, 500, 3500, 2), .5),
           (wt(4, "oninchi"), tone(1318, .8, .25, ((1, 1), (2.76, .15))), .35)]
    ev += [(T0[5] + i * .21 + .07 * math.sin(i * 7), tone(1500 + 500 * math.sin(i * 3.1), .08, .02) * .6, .3) for i in range(int(sdur(5) / .21))]
    ev += [(T0[6], noise(sdur(6), 150, 900, 3) * np.sin(np.pi * np.arange(int(sdur(6) * SR)) / int(sdur(6) * SR)), .3)]
    ev += [(T0[6] + .35 + i * .22, tone(415, .14, .08, ((1, 1), (1.26, .6), (2, .2)), .01), .4) for i in range(2)]
    ev += [(T0[7], noise(.05, 1500, 6000, 4) * env(int(.05 * SR), .002, .015), .5), (TT(7, "@6"), noise(.3, 80, 900, 5) * env(int(.3 * SR), .02, .08), .8)]
    ev += [(T0[8], noise(.03, 800, 5000, 6) * env(int(.03 * SR), .001, .006) + .6 * tone(2200, .03, .006), .6), (T0[9], whoosh(.6, 250, 1800, 7), .6)]
    ev += [(T0[10] + .15 + i * .13 + .03 * math.sin(i * 5), noise(.03, 1500, 5000, 20 + i % 5) * env(int(.03 * SR), .001, .006), .25) for i in range(int((sdur(10) - .3) / .13))]
    ev += [(w["start"] + j * .12, sweep(500, 900, .09, .03), .45) for w in swords(11) for j in range(4 if w is swords(11)[0] else 3)]
    ev += [(T0[12] + .1 + i * .18, tone(f, 1.2, .5, ((1, 1), (2, .1))), .16) for i, f in enumerate((1568, 1976, 2349, 2637))]
    ev += [(T0[13], whoosh(wt(13, "yuboring") - T0[13], 300, 2000, 8), .45), (T0[14], noise(wt(14, "muhim") - T0[14], 2000, 7000, 9) * np.random.RandomState(9).rand(int((wt(14, "muhim") - T0[14]) * SR)) ** 3 * np.linspace(1, .6, int((wt(14, "muhim") - T0[14]) * SR)), .25)]
    ev += [(T0[15], tone(110, sdur(15), 1.2, ((1, 1), (1.5, .5), (2, .3)), .4), .55), (wt(16, "ajrimlar"), noise(.25, 1000, 6000, 10) * (np.random.RandomState(10).rand(int(.25 * SR)) > .97) * env(int(.25 * SR), .001, .08) * 3, .5)]
    bz = np.sign(np.sin(2 * np.pi * 170 * np.arange(int(.45 * SR)) / SR)) * (np.sin(np.pi * np.arange(int(.45 * SR)) / (.15 * SR)) > 0)
    ev += [(wt(17, -1), np.convolve(bz, np.ones(40) / 40, "same") * env(len(bz), .01, .3), .3)]
    tn = [w for _, _, _, w, i in end_layout() if i is not None]
    ev += [(t, tone(2637, .5, .12, ((1, 1), (1.5, .3))) + tone(3520, .5, .08) * .5, .2) for t in tn]
    sh = noise(.9, 3000, 9000, 11) * np.sin(np.pi * np.arange(int(.9 * SR)) / int(.9 * SR)) * .6 + sum(tone(f, .9, .5) for f in (2093, 2637, 3136)) * .3
    return ev + [(N / FPS - .8, sh, .3)]

def audio():
    with wave.open(VOICE) as wf: v = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
    s = np.zeros(len(v) + SR)
    for t, x, g in sfx_events():
        o = int(t * SR); x = x / (np.abs(x).max() + 1e-9) * g; s[o:o + len(x)] += x[:len(s) - o]
    e = np.convolve(np.abs(v), np.ones(int(.05 * SR)) / int(.05 * SR), "same"); duck = 1 - .5 * np.clip(e / (e.max() * .25), 0, 1)
    mix = v + s[:len(v)] * duck * np.abs(v).max() * 10 ** (-15 / 20)
    mix = mix * .89 / np.abs(mix).max()
    with wave.open(os.path.join(WORK, "mix.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(np.int16(mix * 32767).tobytes())

def join(out):
    lst = os.path.join(WORK, "segs", "list.txt"); open(lst, "w").write("".join(f"file '{seg_path(s)}'\n" for s in SIDS))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", os.path.join(WORK, "video.mp4")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(WORK, "video.mp4"), "-i", os.path.join(WORK, "mix.wav"), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)

if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    for s in L: cover(L[s]["img"], zmax(s)); [cover(p["img"], zmax(s)) for n, p in L[s]["fx"] if n == "fall"]
    if cmd == "stills":
        os.makedirs(os.path.join(WORK, "stills"), exist_ok=True)
        for a in args: Image.fromarray(frame(round(float(a) * FPS))).save(os.path.join(WORK, "stills", f"t{float(a):06.2f}.png"))
    elif cmd == "segs":
        os.makedirs(os.path.join(WORK, "segs"), exist_ok=True)
        todo = [int(a) for a in args] or [s for s in SIDS if not os.path.exists(seg_path(s))]
        with Pool(os.cpu_count()) as pool: list(pool.imap_unordered(render_seg, sorted(todo, key=lambda s: F0[s] - F1[s])))
    elif cmd == "final":
        audio(); join(args[0])
