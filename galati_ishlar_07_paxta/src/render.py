import hashlib, json, math, os, re, subprocess, sys, time
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage, signal
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
EP = json.load(open(os.path.join(HERE, "episode.json")))
WORK = os.environ.get("WORK", os.path.join(HERE, "..", "work"))
W, H, FPS = EP["output"]["W"], EP["output"]["H"], EP["output"]["fps"]
T = json.load(open(os.path.join(WORK, "timing.json")))
N = T["frames"]
SCN = {s["id"]: s for s in EP["scenes"]}
RNG = {s["id"]: (s["f0"], s["f1"]) for s in T["scenes"]}
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
SR = 48000


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


PAL = {k: hexc(v) for k, v in EP["palette"].items()}
SNOWC, PUFFC, FLUFFC, DUSTC = np.float32([244, 246, 248]), np.float32([236, 240, 244]), np.float32([247, 246, 241]), np.float32([150, 156, 162])


def uz(s):
    return re.sub(r"([oOgG])'", "\\1ʻ", s).replace("'", "ʼ")


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def clamp01(u):
    return min(max(u, 0.0), 1.0)


def glide(u):
    u = clamp01(u)
    return 0.55 * u + 0.45 * u * u * (3 - 2 * u)


def out3(u):
    return 1 - (1 - clamp01(u)) ** 3


def words_of(sid):
    return [w for w in T["words"] if w["scene"] == sid]


def word_t(sid, phrase):
    ws, key = words_of(sid), [norm(x) for x in phrase.split() if norm(x)]
    for i in range(len(ws)):
        if [norm(w["raw"]) for w in ws[i:i + len(key)]] == key:
            return ws[i]["s"]
    raise KeyError(f"{phrase} not in scene {sid}")


def rel(s, v):
    return v if isinstance(v, (int, float)) else word_t(s["id"], v) - RNG[s["id"]][0] / FPS


# ---------- cached assets ----------
@lru_cache(None)
def source(name):
    im = Image.open(os.path.join(HERE, EP["frames_dir"], name + ".jpg")).convert("RGB")
    return im.resize((im.width * 2, im.height * 2), Image.LANCZOS)


@lru_cache(None)
def light_mask(name, kind):
    a = np.asarray(source(name), np.float32)
    lum = a.mean(-1)
    m = np.clip((a[..., 0] + a[..., 1] - 2 * a[..., 2]) / 70, 0, 1) * np.clip((lum - 50) / 110, 0, 1) if kind == "warm" \
        else np.clip((lum - 120) / 90, 0, 1) * np.clip(1 - np.abs(a[..., 0] - a[..., 2]) / 40, 0, 1)
    return Image.fromarray((ndimage.gaussian_filter(m, 5) * 255).astype(np.uint8), "L")


@lru_cache(None)
def vignette():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((x - W / 2) / (W * 0.62)) ** 2 + ((y - H / 2) / (H * 0.6)) ** 2)
    return (1 - 0.3 * np.clip((r - 0.55) / 0.6, 0, 1) ** 1.6)[..., None]


@lru_cache(None)
def grain():
    rng = np.random.default_rng(11)
    return [ndimage.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 0.7)[..., None] * 9.0 for _ in range(6)]


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size)


def premul(im):
    a = np.asarray(im, np.float32)
    al = a[..., 3:] / 255
    return np.concatenate([a[..., :3] * al, al], -1)


@lru_cache(None)
def text_sprite(text, size, color, maxw=0.86):
    f, ss = font(size * 2), 2
    lines, cur = [], ""
    for wd in text.split():
        if cur and f.getlength(cur + " " + wd) > maxw * W * ss:
            lines.append(cur); cur = wd
        else:
            cur = (cur + " " + wd).strip()
    lines.append(cur)
    lh, pad = int(size * ss * 1.14), int(size * ss * 0.7)
    tw = int(max(f.getlength(l) for l in lines)) + 2 * pad
    th = lh * len(lines) + 2 * pad
    mask = Image.new("L", (tw, th))
    d = ImageDraw.Draw(mask)
    for i, l in enumerate(lines):
        d.text((tw / 2, pad + lh * (i + 0.5)), l, font=f, fill=255, anchor="mm")
    sh = ImageChops.lighter(mask.filter(ImageFilter.GaussianBlur(size * ss * 0.2)).point(lambda v: min(255, int(v * 1.6))),
                            mask.filter(ImageFilter.GaussianBlur(size * ss * 0.045)))
    im = Image.new("RGBA", (tw, th), (8, 10, 14, 0))
    im.putalpha(shifted(sh, int(size * ss * 0.05)))
    im.alpha_composite(Image.merge("RGBA", (*Image.new("RGB", (tw, th), tuple(int(c) for c in hexc(color))).split(), mask)))
    return premul(im.resize((tw // ss, th // ss), Image.LANCZOS))


def shifted(im, dy):
    out = Image.new("L", im.size)
    out.paste(im, (0, dy))
    return out


@lru_cache(None)
def sub_sprite(word, key):
    cfg, ss = EP["subtitles"], 2
    size = int(cfg["size"] * W)
    f = font(size * ss)
    while f.getlength(word) > 0.8 * W * ss:
        size -= 2; f = font(size * ss)
    px, py = int(0.04 * W * ss), int(0.02 * W * ss)
    tw, th = int(f.getlength(word)) + 2 * px, int(size * ss * 1.18) + 2 * py
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, tw - 1, th - 1), radius=th * 0.32, fill=tuple(int(c) for c in PAL["plate"]) + (int(255 * cfg["plate_alpha"]),))
    d.text((tw / 2, th / 2), word, font=f, fill=tuple(int(c) for c in (PAL["key"] if key else (255, 255, 255))) + (255,), anchor="mm")
    return premul(im.resize((tw // ss, th // ss), Image.LANCZOS))


@lru_cache(None)
def bubble_sprite():
    ss, bw, bh = 3, int(0.46 * W), int(0.23 * W)
    tail = int(0.12 * W)
    cw, ch = bw + 40, bh + tail + 40
    im = Image.new("RGBA", (cw * ss, ch * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cream, dark, key = (tuple(int(c) for c in PAL[k]) for k in ("cream", "plate", "key"))
    x0, y0 = 20 * ss, 20 * ss
    d.rounded_rectangle((x0, y0, x0 + bw * ss, y0 + bh * ss), radius=bh * ss * 0.28, fill=cream)
    tip = (x0 + int(bw * 0.9) * ss, y0 + (bh + tail) * ss)
    d.polygon([(x0 + int(bw * 0.64) * ss, y0 + bh * ss - 2), (x0 + int(bw * 0.82) * ss, y0 + bh * ss - 2), tip], fill=cream)
    f = font(int(0.075 * W) * ss)
    for i, (txt, bg, fg) in enumerate((("Ha", key, dark), (uz("Yo'q"), dark, cream))):
        cx = x0 + int(bw * (0.27 + 0.46 * i)) * ss
        pw, ph = int(bw * 0.38) * ss, int(bh * 0.56) * ss
        d.rounded_rectangle((cx - pw / 2, y0 + bh * ss / 2 - ph / 2, cx + pw / 2, y0 + bh * ss / 2 + ph / 2), radius=ph * 0.5, fill=bg)
        d.text((cx, y0 + bh * ss / 2), txt, font=f, fill=fg, anchor="mm")
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    shadow.putalpha(im.getchannel("A").filter(ImageFilter.GaussianBlur(9 * ss)).point(lambda v: int(v * 0.55)))
    shadow.alpha_composite(im)
    return premul(shadow.resize((cw, ch), Image.LANCZOS)), (tip[0] / ss, tip[1] / ss)


@lru_cache(None)
def bell_sprite():
    ss, s = 4, int(0.11 * W)
    im = Image.new("RGBA", (s * ss, s * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c, u = tuple(int(v) for v in PAL["cream"]), s * ss / 100
    d.ellipse((44 * u, 6 * u, 56 * u, 18 * u), fill=c)
    d.chord((22 * u, 12 * u, 78 * u, 64 * u), 180, 360, fill=c)
    d.polygon([(22 * u, 38 * u), (78 * u, 38 * u), (86 * u, 74 * u), (14 * u, 74 * u)], fill=c)
    d.rounded_rectangle((8 * u, 70 * u, 92 * u, 80 * u), radius=5 * u, fill=c)
    d.ellipse((40 * u, 80 * u, 60 * u, 96 * u), fill=c)
    sh = Image.new("RGBA", im.size, (8, 10, 14, 0))
    sh.putalpha(im.getchannel("A").filter(ImageFilter.GaussianBlur(4 * ss)).point(lambda v: int(v * 0.7)))
    sh.alpha_composite(im)
    return premul(sh.resize((s, s), Image.LANCZOS)), (s / 2, s * 0.1)


# ---------- compositing helpers ----------
def put(out, spr, ax, ay, anchor=None, scale=1.0, rot=0.0, alpha=1.0):
    h, w = spr.shape[:2]
    au, av = anchor if anchor else (w // 2, h // 2)
    if scale == 1.0 and rot == 0.0 and float(ax - au).is_integer() and float(ay - av).is_integer():
        blend(out, spr, int(ax - au), int(ay - av), alpha)
        return
    ca, sa = math.cos(rot) * scale, math.sin(rot) * scale
    corners = [(ax + ca * (x - au) - sa * (y - av), ay + sa * (x - au) + ca * (y - av)) for x in (0, w) for y in (0, h)]
    x0, y0 = int(math.floor(min(c[0] for c in corners))), int(math.floor(min(c[1] for c in corners)))
    x1, y1 = int(math.ceil(max(c[0] for c in corners))), int(math.ceil(max(c[1] for c in corners)))
    inv = 1 / scale
    data = (math.cos(rot) * inv, math.sin(rot) * inv, 0, -math.sin(rot) * inv, math.cos(rot) * inv, 0)
    ox, oy = x0 - ax, y0 - ay
    data = (data[0], data[1], data[0] * ox + data[1] * oy + au, data[3], data[4], data[3] * ox + data[4] * oy + av)
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(spr[..., i]), "F").transform((x1 - x0, y1 - y0), Image.AFFINE, data, Image.BICUBIC))
             for i in range(4)]
    a = np.clip(chans[3], 0, 1)
    blend(out, np.dstack([np.clip(c, 0, 255 * a) for c in chans[:3]] + [a]), x0, y0, alpha)


def blend(out, spr, x0, y0, alpha=1.0):
    h, w = spr.shape[:2]
    sx0, sy0, dx0, dy0 = max(-x0, 0), max(-y0, 0), max(x0, 0), max(y0, 0)
    dx1, dy1 = min(x0 + w, W), min(y0 + h, H)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    s = spr[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0]
    o = out[dy0:dy1, dx0:dx1]
    o *= 1 - s[..., 3:] * alpha
    o += s[..., :3] * alpha


def blob(out, x, y, sig, color, a):
    r = int(3 * sig) + 1
    xi, yi = int(x), int(y)
    x0, x1, y0, y1 = max(xi - r, 0), min(xi + r + 1, W), max(yi - r, 0), min(yi + r + 1, H)
    if x1 <= x0 or y1 <= y0 or a <= 0:
        return
    gx = np.exp(-((np.arange(x0, x1) + 0.5 - x) ** 2) / (2 * sig * sig))
    gy = np.exp(-((np.arange(y0, y1) + 0.5 - y) ** 2) / (2 * sig * sig))
    g = (a * gy[:, None] * gx[None, :])[..., None]
    o = out[y0:y1, x0:x1]
    o += (color - o) * g


def screen_glow(out, x, y, sig, color, a):
    r = int(3 * sig) + 1
    x0, x1, y0, y1 = max(int(x) - r, 0), min(int(x) + r + 1, W), max(int(y) - r, 0), min(int(y) + r + 1, H)
    if x1 <= x0 or y1 <= y0:
        return
    gx = np.exp(-((np.arange(x0, x1) + 0.5 - x) ** 2) / (2 * sig * sig))
    gy = np.exp(-((np.arange(y0, y1) + 0.5 - y) ** 2) / (2 * sig * sig))
    g = (a * gy[:, None] * gx[None, :])[..., None] * (color / 255)
    o = out[y0:y1, x0:x1]
    o[:] = 255 - (255 - o) * (1 - g)


# ---------- camera ----------
def camera(s, tau, dur):
    c, src = s["cam"], source(s["image"])
    sw, sh = src.size
    s0 = max(W / sw, H / sh)
    (z0, z1), (fx, fy) = c["z"], c["f"]
    if c.get("ease") == "punch":
        u = out3((tau - rel(s, c.get("at", 0))) / c["dur"])
        z = (z0 + (z1 - z0) * u) * (1 + 0.012 * tau / dur)
    else:
        u = glide(tau / dur)
        z = z0 + (z1 - z0) * u
    (px0, py0), (px1, py1) = c.get("pan", [[0, 0], [0, 0]])
    k = 1 / (s0 * z)
    hx, hy = W / 2 * k / sw, H / 2 * k / sh
    cx = np.clip(fx + (0.5 - fx) / z + px0 + (px1 - px0) * u, hx, 1 - hx) * sw
    cy = np.clip(fy + (0.5 - fy) / z + py0 + (py1 - py0) * u, hy, 1 - hy) * sh
    if "shake" in s:
        d = tau - rel(s, s["shake"]["at"])
        if 0 <= d < s["shake"]["dur"]:
            e = W * s["shake"]["amp"] * math.exp(-d / 0.16) * k
            cx += e * math.sin(2 * math.pi * 11 * d); cy += 0.7 * e * math.sin(2 * math.pi * 15 * d + 1)
    return k, cx - W / 2 * k, cy - H / 2 * k, sw, sh


def to_screen(cam, p):
    k, ox, oy, sw, sh = cam
    return (p[0] * sw - ox) / k, (p[1] * sh - oy) / k


# ---------- scene effects ----------
def warp(out, cam, s, w, tau):
    k, sw, sh = cam[0], cam[3], cam[4]
    cx, cy = to_screen(cam, w["c"])
    rx, ry = w["r"][0] * sw / k, w["r"][1] * sh / k
    d = tau - (rel(s, w["at"]) if "at" in w else w.get("from", 0.0))
    kind, amp = w["kind"], w["amp"]
    if kind == "shake_head":
        off, mag = amp * sw / k * math.sin(2 * math.pi * w["hz"] * d) * math.sin(math.pi * clamp01(d / 1.6)), 1.0
    elif kind == "grip":
        off, mag = amp * sw / k * (1 - out3(d / w["dur"])), 1.0
    elif kind == "squeeze":
        off, mag = 0.0, 1 - amp * 0.5 * (1 - math.cos(2 * math.pi * w["hz"] * max(d, 0)))
    elif kind == "pop":
        off, mag = 0.0, 1 - amp * (1 if d < 0 else math.cos(2 * math.pi * d / 0.3) * math.exp(-d / 0.25))
    else:
        off, mag = 0.0, 1 + amp * 0.5 * (1 - math.cos(2 * math.pi * d / w["period"]))
    if abs(off) < 1e-3 and abs(mag - 1) < 1e-4:
        return
    m = 6
    x0, x1, y0, y1 = max(int(cx - rx), 0), min(int(cx + rx) + 1, W), max(int(cy - ry), 0), min(int(cy + ry) + 1, H)
    if x1 <= x0 or y1 <= y0:
        return
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    wt = np.clip(1 - ((X - cx) / rx) ** 2 - ((Y - cy) / ry) ** 2, 0, 1) ** 2
    mm = 1 + (mag - 1) * wt
    bx0, by0 = max(x0 - m, 0), max(y0 - m, 0)
    sub = out[by0:min(y1 + m, H), bx0:min(x1 + m, W)].copy()
    sx, sy = cx + (X - cx) / mm + off * wt - bx0, cy + (Y - cy) / mm - by0
    for ch in range(3):
        out[y0:y1, x0:x1, ch] = ndimage.map_coordinates(sub[..., ch], [sy, sx], order=3, mode="nearest")


def flicker(tau):
    return 0.5 * math.sin(2 * math.pi * 5.3 * tau) + 0.3 * math.sin(2 * math.pi * 11.7 * tau + 1.3) + 0.2 * math.sin(2 * math.pi * 2.1 * tau + 0.4)


def light(out, s, tau, affine):
    L = s["light"]
    kind = L.get("mask", "warm")
    f = L["flicker"] * flicker(tau) if "flicker" in L else L["amp"] * 0.5 * (1 - math.cos(2 * math.pi * tau / L["period"]))
    m = np.asarray(light_mask(s["image"], kind).transform((W, H), Image.AFFINE, affine, Image.BILINEAR), np.float32)[..., None] / 255
    out *= 1 + f * m


def led(out, cam, s, tau, t):
    L = s["led"]
    x, y = to_screen(cam, L["at"])
    r = L["r"] * cam[3] / cam[0]
    if "off" in L and t >= word_t(s["id"], L["off"]):
        blob(out, x, y, r * 0.55, np.float32([52, 50, 52]), 0.9)
        return
    p = 0.55 + 0.45 * math.sin(math.pi * tau / L["pulse"]) ** 2
    screen_glow(out, x, y, r * 0.7, PAL["led"], 0.85 * p)
    screen_glow(out, x, y, r * 2.6, PAL["led"], 0.35 * p)


def breath(out, cam, s, tau):
    k = cam[0]
    for e in s["breath"]:
        P, life, sc = e["period"], 1.5, e["scale"]
        dx, dy = e["dir"]; n = math.hypot(dx, dy); dx, dy = dx / n, dy / n
        mx, my = to_screen(cam, e["at"])
        for j in range(int((tau - life) // P), int(tau // P) + 1):
            age = tau - (j * P + 0.3)
            if not 0 <= age < life:
                continue
            rng = np.random.default_rng(1000 + j)
            dist = (40 + 70 * age) * sc / k * 0.75
            for q in range(3):
                jx, jy = rng.normal(0, 8, 2) * sc
                blob(out, mx + dx * dist * (1 + 0.15 * q) + jx * age, my + dy * dist * (1 + 0.15 * q) + jy * age,
                     (6 + 26 * age / life) * sc / k * 0.8 + 2, PUFFC, 0.2 * min(sc * 1.6, 1) * math.sin(math.pi * age / life) ** 1.5)


def particles(out, cam, s, tau):
    p = s["particles"]
    fx, fy = to_screen(cam, p["from"]); tx, ty = to_screen(cam, p["to"])
    rng = np.random.default_rng(5)
    per = 3.2
    for i in range(p["n"]):
        oy, ox, sg, ph = rng.uniform(-0.17, 0.17), rng.uniform(-0.03, 0.03), rng.uniform(1.6, 4.2), rng.uniform(0, per)
        age = (tau + ph) % per
        u = age / per
        x0, y0 = to_screen(cam, (p["from"][0] + ox, p["from"][1] + oy))
        x = x0 + (tx - fx) * 0.75 * u + 10 * math.sin(2 * math.pi * (0.6 * age + ph))
        y = y0 + (ty - fy) * 0.75 * u - 30 * u + 6 * math.sin(2 * math.pi * (0.4 * age + ph * 2))
        blob(out, x, y, sg / cam[0] * 1.4, DUSTC, 0.6 * math.sin(math.pi * u))


def burst(out, cam, s, tau):
    b = s["burst"]
    d = tau - rel(s, b["at"])
    if d < 0:
        return
    cx, cy = to_screen(cam, b["c"])
    rng = np.random.default_rng(9)
    for i in range(b["n"]):
        ang, v, life, sg = rng.uniform(-2.7, 0.2), rng.uniform(260, 700), rng.uniform(0.7, 1.3), rng.uniform(5, 13)
        if d >= life:
            continue
        drag = (1 - math.exp(-2.2 * d)) / 2.2
        x = cx + math.cos(ang) * v * drag
        y = cy + math.sin(ang) * v * drag + 420 * d * d
        a = (1 - d / life) ** 1.5
        for q in range(2):
            blob(out, x + q * sg * 0.7, y - q * sg * 0.4, sg * (1 - 0.3 * q), FLUFFC, a)


@lru_cache(None)
def flakes():
    rng = np.random.default_rng(7)
    layers = []
    for n, v, A, sg, al in ((150, (60, 110), (4, 14), (1.0, 1.9), (0.45, 0.8)), (34, (170, 260), (10, 30), (3.2, 6.5), (0.35, 0.6))):
        layers.append([rng.uniform(*r, n) for r in ((0, W), (0, H + 80), v, A, (2.5, 7), (0, 6.3), sg, al)])
    return layers


def snow(out, t):
    for x0, y0, v, A, om, ph, sg, al in flakes():
        ys = (y0 + v * t) % (H + 80) - 40
        xs = (x0 + A * np.sin(om * 0.25 * t + ph) + 22 * t) % (W + 40) - 20
        for x, y, g, a in zip(xs, ys, sg, al):
            blob(out, x, y, g, SNOWC, a)


# ---------- overlays ----------
def ost(s):
    o = s.get("on_screen_text")
    return o if isinstance(o, dict) or o is None else {"text": o}


def overlay_spans():
    spans = []
    for s in EP["scenes"]:
        o = ost(s)
        if not o or "bubble" in s:
            continue
        f0, f1 = RNG[s["id"]]
        start = int(round((f0 / FPS + rel(s, o["at"])) * FPS)) if "at" in o else f0
        if spans and spans[-1]["text"] == o["text"] and spans[-1]["f1"] == f0:
            spans[-1]["f1"] = f1
        else:
            spans.append({"text": o["text"], "f0": start, "f1": f1, "big": o.get("big", 1.0), "y": o.get("y", EP["on_screen"]["y"])})
    return spans


SPANS = overlay_spans()


def sub_spans():
    out, ends = [], {s["id"]: s["f1"] for s in T["scenes"]}
    ws = T["words"]
    for i, w in enumerate(ws):
        f0 = int(round(w["s"] * FPS))
        nxt = ws[i + 1]["s"] if i + 1 < len(ws) else N / FPS
        stop = nxt if nxt - w["e"] < 0.5 else w["e"] + 0.3
        text = uz(re.sub(r"[«»,.:;—]", "", w["raw"]))
        key = any(norm(k) in norm(w["raw"]) for k in EP["subtitles"]["key_words"])
        out.append({"text": text, "key": key, "f0": f0, "f1": min(int(round(stop * FPS)), ends[w["scene"]]) if i + 1 < len(ws) else N})
    return out


SUBS = sub_spans()


def overlays(out, s, f, tau, cam):
    t = f / FPS
    for sp in SPANS:
        if sp["f0"] <= f < sp["f1"]:
            size = int(EP["on_screen"]["size"] * W * sp["big"])
            spr = text_sprite(uz(sp["text"]), size, EP["palette"]["cream"])
            d = (f - sp["f0"]) / FPS
            y = round(sp["y"] * H)
            if sp["f0"] == 0:
                put(out, spr, W // 2, y)
            elif sp["big"] > 1:
                put(out, spr, W / 2, y, scale=1 + 0.6 * (1 - out3(d / 0.16)), alpha=clamp01(d / 0.07 + 0.3))
            else:
                put(out, spr, W // 2, y + 0.014 * H * (1 - out3(d / 0.3)), alpha=clamp01(d / 0.2))
    if "bubble" in s:
        spr, tip = bubble_sprite()
        x, y = to_screen(cam, s["bubble"]["tip"])
        d = tau
        sc = 0.001 + out3(d / 0.22) * (1 + 0.1 * math.sin(math.pi * clamp01(d / 0.34)))
        put(out, spr, x - 14, y - 26 + 5 * math.sin(2 * math.pi * 0.7 * tau), anchor=tip, scale=sc)
    if "bell" in s:
        d = t - word_t(s["id"], s["bell"])
        if d >= 0:
            spr, piv = bell_sprite()
            o, size = ost(s), int(EP["on_screen"]["size"] * W)
            tw = text_sprite(uz(o["text"]), size, EP["palette"]["cream"]).shape[1] - 1.4 * size
            put(out, spr, W / 2 + tw / 2 + spr.shape[1] * 0.75, o["y"] * H - spr.shape[0] * 0.45, anchor=piv,
                scale=0.001 + out3(d / 0.2), rot=0.3 * math.exp(-d / 0.5) * math.sin(2 * math.pi * 2.2 * d))
    for sp in SUBS:
        if sp["f0"] <= f < sp["f1"]:
            put(out, sub_sprite(sp["text"], sp["key"]), W // 2, round(EP["subtitles"]["y"] * H))


# ---------- frame ----------
def scene_of(f):
    return next(SCN[s["id"]] for s in T["scenes"] if s["f0"] <= f < s["f1"])


def frame(f):
    s = scene_of(f)
    f0, f1 = RNG[s["id"]]
    t, tau, dur = f / FPS, (f - f0) / FPS, (f1 - f0) / FPS
    cam = camera(s, tau, dur)
    k, ox, oy = cam[:3]
    affine = (k, 0, ox, 0, k, oy)
    out = np.asarray(source(s["image"]).transform((W, H), Image.AFFINE, affine, Image.BICUBIC), np.float32)
    for w in s.get("warp", []):
        warp(out, cam, s, w, tau)
    if "light" in s:
        light(out, s, tau, affine)
    if "lamp" in s:
        x, y = to_screen(cam, s["lamp"]["at"])
        screen_glow(out, x, y, s["lamp"]["r"] * W, np.float32([225, 232, 255]), 0.22 + 0.05 * flicker(tau * 0.7))
    if "led" in s:
        led(out, cam, s, tau, t)
    if "particles" in s:
        particles(out, cam, s, tau)
    if "burst" in s:
        burst(out, cam, s, tau)
    if "breath" in s:
        breath(out, cam, s, tau)
    if s["id"] in EP["snow"]:
        snow(out, t)
    out *= vignette()
    out += grain()[f % 6] * np.clip(out.mean(-1, keepdims=True) / 70, 0.12, 1)
    if "black_tail" in s and tau >= dur - s["black_tail"] - 1e-6:
        out[:] = 0
    if "fade_out" in s:
        out *= 1 - glide((t - word_t(s["id"], s["fade_out"])) / 1.1)
    overlays(out, s, f, tau, cam)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ---------- audio ----------
def sfx_event(kind, dur, rng):
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)

    def bp(x, lo, hi, o=2):
        return signal.sosfilt(signal.butter(o, [lo, hi], "band", fs=SR, output="sos"), x)

    def lp(x, fc, o=2):
        return signal.sosfilt(signal.butter(o, fc, "low", fs=SR, output="sos"), x)

    def fade(x, a=0.01, r=0.05):
        e = np.minimum(1, np.minimum(t / max(a, 1e-4), (dur - t) / max(r, 1e-4)))
        return x * np.clip(e, 0, 1)

    def am(rate, depth):
        g = lp(rng.standard_normal(n), rate, 1)
        return 1 - depth + depth * np.abs(g) / (np.abs(g).max() + 1e-9)

    if kind == "static":
        x = fade(bp(noise, 900, 3200) * am(60, 0.6), 0.005, 0.8)
    elif kind == "wind":
        x = fade(lp(noise, 520) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.23 * t) * np.sin(2 * np.pi * 0.11 * t + 1)), 0.001, 0.4)
    elif kind == "splash":
        x = bp(noise, 250, 2500) * np.exp(-t / 0.18) + 0.6 * np.sin(2 * np.pi * 90 * t) * np.exp(-t / 0.08)
        for b in rng.uniform(0.05, 0.6, 6):
            m = (t >= b) & (t < b + 0.04)
            x[m] += 0.25 * np.sin(2 * np.pi * (500 + 9000 * (t[m] - b)) * (t[m] - b)) * np.hanning(m.sum())
        x = fade(x, 0.003, 0.2)
    elif kind == "paper":
        x = np.zeros(n)
        for g0 in np.sort(rng.uniform(0, dur - 0.05, 16)):
            m = (t >= g0) & (t < g0 + rng.uniform(0.015, 0.045))
            x[m] += noise[m] * np.hanning(m.sum()) * rng.uniform(0.3, 1)
        x = lp(bp(x, 1800, 6500), 7000)
    elif kind == "creak":
        rate = 38 + 34 * np.sin(np.pi * t / dur) ** 2
        imp = np.diff(np.floor(np.cumsum(rate / SR)), prepend=0) * (0.6 + 0.4 * am(8, 0.5))
        x = fade(bp(bp(imp, 450, 1100), 380, 1300) * np.sin(np.pi * t / dur), 0.05, 0.1)
    elif kind == "steps":
        x = np.zeros(n)
        for s0 in (0.0, 0.55, 1.1):
            tt = t - s0; m = tt >= 0
            x[m] += np.sin(2 * np.pi * 78 * tt[m]) * np.exp(-tt[m] / 0.05) + 0.5 * lp(noise, 900)[m] * np.exp(-tt[m] / 0.02)
    elif kind == "tear":
        x = fade(bp(noise, 900, 4500) * am(70, 0.85) * np.clip(t / dur * 1.6, 0.2, 1), 0.02, 0.08)
    elif kind == "hit":
        f = 42 + 80 * np.exp(-t / 0.09)
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.35) + 0.35 * lp(noise, 2500) * np.exp(-t / 0.012)
    elif kind == "wire":
        x = sum(a * np.sin(2 * np.pi * fr * t) for fr, a in ((2150, 1), (3420, 0.6), (5230, 0.3))) * np.exp(-t / 0.1) + 0.1 * bp(noise, 3000, 7000) * np.exp(-t / 0.02)
    elif kind == "breath":
        x = fade(bp(noise, 180, 900) * (0.5 - 0.5 * np.cos(2 * np.pi * t / 2.0)) ** 1.5, 0.05, 0.3)
    elif kind == "click":
        x = bp(noise, 1500, 4000) * np.exp(-t / 0.003) * 2 + 0.6 * bp(noise, 900, 2800) * np.exp(-t / 0.05)
    else:
        raise ValueError(kind)
    return x / (np.abs(x).max() + 1e-9)


SFX_DB = {"static": -20, "wind": -24, "splash": -17, "paper": -19, "creak": -20, "steps": -18, "tear": -18, "hit": -13,
          "wire": -22, "breath": -21, "click": -14}
SFX_LEN = {"static": 1.9, "splash": 0.9, "paper": 0.8, "creak": 1.1, "steps": 1.5, "tear": 1.2, "hit": 1.3, "wire": 0.45, "click": 0.25}


def sfx_cues():
    cues = []
    for s in EP["scenes"]:
        f0, f1 = RNG[s["id"]]
        for kind, at in s.get("sfx", []):
            start = f0 / FPS + rel(s, at)
            if kind not in SFX_LEN and cues and cues[-1][0] == kind and abs(cues[-1][1] + cues[-1][2] - start) < 1e-6:
                cues[-1] = (kind, cues[-1][1], f1 / FPS - cues[-1][1])
            else:
                cues.append((kind, start, SFX_LEN.get(kind, f1 / FPS - start)))
    return cues


def build_audio():
    from timing import load_audio
    v = load_audio(os.path.join(HERE, EP["audio"]))[int(T["trim"] * SR):].astype(np.float64)
    for ins in sorted(T["inserts"], key=lambda i: -i["t"]):
        v = np.insert(v, int(round(ins["t"] * SR)), np.zeros(int(round(ins["dur"] * SR))))
    total = int(round(N / FPS * SR))
    v = np.pad(v, (0, max(total - len(v), 0)))[:total]
    peak = np.abs(v).max()
    fx = np.zeros(total)
    for i, (kind, start, dur) in enumerate(sfx_cues()):
        x = sfx_event(kind, dur, np.random.default_rng(100 + i)) * peak * 10 ** (SFX_DB[kind] / 20)
        a = int(round(start * SR)); x = x[:total - a]
        fx[a:a + len(x)] += x
    env = ndimage.maximum_filter1d(np.abs(v), int(0.03 * SR))
    env = ndimage.uniform_filter1d(env, int(0.12 * SR)) / (peak + 1e-9)
    fx *= 1 - 0.55 * np.clip(env * 2.5, 0, 1)
    mix = v + fx
    mix *= min(1.0, 0.97 / np.abs(mix).max())
    for name, x in (("voice", v), ("sfx", fx), ("mix", mix)):
        wavfile.write(os.path.join(WORK, f"{name}.wav"), SR, x.astype(np.float32))


# ---------- segments ----------
def seg_hash(sid):
    f0, f1 = RNG[sid]
    blob_ = [SCN[sid], f0, f1, words_of(sid), [x for x in SPANS if x["f0"] < f1 and x["f1"] > f0],
             [x for x in SUBS if x["f0"] < f1 and x["f1"] > f0], {k: EP[k] for k in ("palette", "subtitles", "on_screen", "snow", "output")}]
    return hashlib.md5(json.dumps(blob_, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def render_segment(sid):
    f0, f1 = RNG[sid]
    path = os.path.join(WORK, "segs", f"{sid}.mp4")
    tmp = path + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", str(EP["output"]["crf"]), "-pix_fmt", "yuv420p",
                          "-threads", "2", "-video_track_timescale", "15360", tmp], stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(f0, f1):
        p.stdin.write(frame(f).tobytes())
        if (f - f0) % 30 == 29:
            log(f"{sid}: {f - f0 + 1}/{f1 - f0} frames, {(f - f0 + 1) / (time.time() - t0):.1f} fps")
    p.stdin.close()
    assert p.wait() == 0
    os.replace(tmp, path)
    json.dump({"hash": seg_hash(sid), "frames": f1 - f0}, open(path + ".json", "w"))
    log(f"{sid}: done in {time.time() - t0:.0f}s")
    return sid


def log(msg):
    with open(os.path.join(WORK, "progress.log"), "a") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def segment_ok(sid):
    meta = os.path.join(WORK, "segs", f"{sid}.mp4.json")
    return os.path.exists(meta) and json.load(open(meta))["hash"] == seg_hash(sid)


def build_video(only=None, force=False):
    os.makedirs(os.path.join(WORK, "segs"), exist_ok=True)
    ids = [s["id"] for s in EP["scenes"]]
    todo = [i for i in ids if (only and i in only) or (not only and (force or not segment_ok(i)))]
    todo.sort(key=lambda i: RNG[i][0] - RNG[i][1])
    log(f"render {todo}")
    with Pool(os.cpu_count()) as pool:
        for sid in pool.imap_unordered(render_segment, todo):
            pass
    lst = os.path.join(WORK, "segs", "list.txt")
    open(lst, "w").write("".join(f"file '{i}.mp4'\n" for i in ids))
    video = os.path.join(WORK, "video.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video], check=True)
    build_audio()
    out = os.path.join(HERE, EP["out"])
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", os.path.join(WORK, "mix.wav"), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart", out], check=True)
    log(f"muxed {out}")


def key_times():
    ts = [0.0] + [((s["f0"] + s["f1"]) // 2) / FPS for s in T["scenes"]]
    for sid in ("11b", "11c", "11d"):
        ts += [w["s"] + 0.05 for w in words_of(sid)]
    return sorted(set(round(t * FPS) for t in ts))


def render_key(f):
    Image.fromarray(frame(f)).save(os.path.join(WORK, "keys", f"{f:05d}.png"))
    return f


def build_keys():
    os.makedirs(os.path.join(WORK, "keys"), exist_ok=True)
    fs = key_times()
    with Pool(os.cpu_count()) as pool:
        list(pool.imap_unordered(render_key, fs))
    for k in range(0, len(fs), 8):
        sheet = Image.new("RGB", (4 * 360, 2 * 660), "white")
        d = ImageDraw.Draw(sheet)
        for i, f in enumerate(fs[k:k + 8]):
            im = Image.open(os.path.join(WORK, "keys", f"{f:05d}.png")).resize((360, 640), Image.LANCZOS)
            sheet.paste(im, ((i % 4) * 360, (i // 4) * 660 + 20))
            d.text(((i % 4) * 360 + 4, (i // 4) * 660 + 4), f"f{f} t={f / FPS:.2f} {scene_of(f)['id']}", fill="black")
        sheet.save(os.path.join(WORK, f"keys_{k // 8}.png"))
    print(fs)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "keys":
        build_keys()
    elif cmd == "audio":
        build_audio()
    elif cmd == "video":
        only = sys.argv[2].split(",") if len(sys.argv) > 2 and sys.argv[2] != "--force" else None
        build_video(only, "--force" in sys.argv)
