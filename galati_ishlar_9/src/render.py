import json, os, sys, math, subprocess, time, numpy as np
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(f"{HERE}/spec.json"))
WORK = os.environ.get("WORK", "/tmp/claude-0/s/075483337231/scratchpad/work")
SEG = f"{WORK}/seg"
FONT = f"{HERE}/fonts/Nunito.ttf"
AUDIO_DUR = float(open(f"{WORK}/audio_dur.txt").read())


def timeline():
    words = json.load(open(f"{WORK}/words_orig.json"))
    g = SPEC["silent_gap"]
    last = [w for w in words if w["scene"] == g["after"]][-1]
    first = next(w for w in words if w["scene"] == g["before"])
    pause = first["start"] - last["end"]
    ins = g["target"] - pause if pause < g["min"] else 0.0
    ins_at = (last["end"] + first["start"]) / 2
    for w in words:
        if w["start"] > ins_at: w["start"] += ins; w["end"] += ins
    for a, b in zip(words, words[1:] + [None]):
        a["off"] = min(b["start"] if b else 1e9, a["end"] + 0.3)
    n = round((AUDIO_DUR + ins) * FPS)
    t0 = {s["id"]: next((w["start"] for w in words if w["scene"] == s["id"]), None) for s in SPEC["scenes"]}
    gap1 = first["start"]
    t0[g["scenes"][0]], t0[g["scenes"][1]] = last["end"], last["end"] + g["split"] * (gap1 - last["end"])
    t0[1] = 0.0
    last["off"] = min(last["off"], t0[g["scenes"][0]])
    ids = [s["id"] for s in SPEC["scenes"]]
    f0 = [round(t0[i] * FPS) for i in ids] + [n]
    scenes = [dict(s, f0=f0[k], f1=f0[k + 1]) for k, s in enumerate(SPEC["scenes"])]
    return dict(words=words, scenes=scenes, ins=ins, ins_at=ins_at, n=n)


def disp(w):
    w = w.replace("'", "\x00")
    out = "".join(c for c in w if c not in "«»:—.,")
    return "".join(("ʻ" if i and out[i - 1] in "oOgG" else "ʼ") if c == "\x00" else c for i, c in enumerate(out))


def noise(t, seed=0, k=1.0):
    r = np.random.RandomState(seed).rand(3) * 6.283
    return (math.sin(6.283 * 1.7 * k * t + r[0]) + 0.6 * math.sin(6.283 * 3.1 * k * t + r[1]) + 0.4 * math.sin(6.283 * 5.3 * k * t + r[2])) / 2.0


def ease(u, lin): return u if lin else 0.5 * u + 0.5 * u * u * (3 - 2 * u)


def font(size): f = ImageFont.truetype(FONT, size); f.set_variation_by_axes([900]); return f


def runs(s, f):
    out, x, buf = [], 0.0, ""
    for c in s + "\x01":
        if c in "ʻʼ\x01":
            if buf: out.append((x, buf)); x += f.getlength(buf); buf = ""
            if c != "\x01": out.append((x - 0.09 * f.size, c)); x += 0.29 * f.size
        else: buf += c
    return out, x


def tline(d, x, y, s, f, **kw):
    for dx, r in runs(s, f)[0]: d.text((x + dx, y), r, font=f, **kw)


def text_sprite(lines, size, fill, plate):
    f, sc = font(size * 2), 2
    lh = [f.getbbox(l) for l in lines]
    tw = max(runs(l, f)[1] for l in lines); th = sum(b[3] - b[1] for b in lh) + (len(lines) - 1) * size * 0.35 * sc
    px, py = (34 * sc, 16 * sc) if plate else (0, 0)
    m = 40 * sc
    im = Image.new("RGBA", (int(tw + 2 * px + 2 * m), int(th + 2 * py + 2 * m)), (0, 0, 0, 0))
    box = [m, m, im.width - m, im.height - m]
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(sh)
    if plate: d.rounded_rectangle([box[0], box[1] + 6 * sc, box[2], box[3] + 6 * sc], 34 * sc, fill=(0, 0, 0, 120))
    y = m + py
    for l, b in zip(lines, lh):
        x = (im.width - runs(l, f)[1]) / 2
        if not plate: tline(d, x, y - b[1] + 5 * sc, l, f, fill=(0, 0, 0, 230))
        y += b[3] - b[1] + size * 0.35 * sc
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14 * sc if plate else 9 * sc)))
    d = ImageDraw.Draw(im)
    if plate: d.rounded_rectangle(box, 34 * sc, fill=(18, 20, 24, 165))
    y = m + py
    for l, b in zip(lines, lh):
        x = (im.width - runs(l, f)[1]) / 2
        if not plate: tline(d, x, y - b[1], l, f, fill=(0, 0, 0, 255), stroke_width=3 * sc, stroke_fill=(10, 10, 12, 140))
        tline(d, x, y - b[1], l, f, fill=fill)
        y += b[3] - b[1] + size * 0.35 * sc
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)


def top_sprite(txt, size):
    w = txt.split(); f = font(size)
    if f.getlength(txt) < 0.86 * W: return text_sprite([txt], size, (244, 237, 223, 255), False)
    i = min(range(1, len(w)), key=lambda i: abs(len(" ".join(w[:i])) - len(" ".join(w[i:]))))
    return text_sprite([" ".join(w[:i]), " ".join(w[i:])], size, (244, 237, 223, 255), False)


def bubble_sprite():
    sc = 2; w, h, m = 560 * sc, 190 * sc, 50 * sc
    im = Image.new("RGBA", (w + 2 * m, h + 2 * m + 60 * sc), (0, 0, 0, 0))
    def shape(d, dx, dy, fill):
        d.rounded_rectangle([m + dx, m + dy, m + w + dx, m + h + dy], 60 * sc, fill=fill)
        d.polygon([(m + 110 * sc + dx, m + h - 5 + dy), (m + 90 * sc + dx, m + h + 55 * sc + dy), (m + 190 * sc + dx, m + h - 5 + dy)], fill=fill)
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); shape(ImageDraw.Draw(sh), 0, 8 * sc, (0, 0, 0, 150))
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(16 * sc)))
    d = ImageDraw.Draw(im); shape(d, 0, 0, (244, 237, 223, 245))
    f = font(96 * sc); parts = [("Ha", (63, 123, 97)), ("  /  ", (31, 41, 44)), ("Yoʻq", (180, 71, 59))]
    tw = sum(runs(p, f)[1] for p, _ in parts); x = m + (w - tw) / 2
    bb = f.getbbox("HaYoq"); y = m + (h - (bb[3] - bb[1])) / 2 - bb[1]
    for p, c in parts: tline(d, x, y, p, f, fill=c); x += runs(p, f)[1]
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)


def comp(img, spr, cx, cy, alpha=1.0, scale=1.0):
    if alpha <= 0.004 or scale <= 0.01: return
    a = 1.0 / scale
    ow, oh = int(spr.width * scale) + 4, int(spr.height * scale) + 4
    x0, y0 = int(math.floor(cx - ow / 2)), int(math.floor(cy - oh / 2))
    data = (a, 0, spr.width / 2 - a * (cx - x0), 0, a, spr.height / 2 - a * (cy - y0))
    s = np.asarray(spr.transform((ow, oh), Image.AFFINE, data, Image.BICUBIC), np.float32)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + ow, W), min(y0 + oh, H)
    s = s[ya - y0:yb - y0, xa - x0:xb - x0]
    k = s[..., 3:] / 255 * alpha
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - k) + s[..., :3] * k


def splat(img, x, y, sx, sy, ang, a, col, add=False):
    r = int(math.ceil(3 * max(sx, sy))) + 1
    x0, y0, x1, y1 = max(int(x) - r, 0), max(int(y) - r, 0), min(int(x) + r + 1, W), min(int(y) + r + 1, H)
    if x1 <= x0 or y1 <= y0: return
    yy, xx = np.mgrid[y0:y1:0.5, x0:x1:0.5].astype(np.float32) + 0.25
    c, s = math.cos(ang), math.sin(ang)
    u, v = (xx - x) * c + (yy - y) * s, -(xx - x) * s + (yy - y) * c
    g = np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    g = g.reshape(y1 - y0, 2, x1 - x0, 2).mean((1, 3))[..., None] * a
    reg = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = reg + g * np.asarray(col, np.float32) if add else reg * (1 - g) + g * np.asarray(col, np.float32)


_G = {}
def globals_():
    if not _G:
        r = np.random.RandomState(11)
        g = ndimage.gaussian_filter(r.randn(H + 96, W + 96).astype(np.float32), 0.7)
        _G["grain"] = (g / g.std() * 3.2)[..., None]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
        _G["vig"] = (1 - 0.32 * np.clip(d - 0.45, 0, None) ** 1.6)[..., None].astype(np.float32)
        _G["yy"], _G["xx"] = yy, xx
        _G["sub"], _G["top"] = {}, {}
        _G["bubble"] = bubble_sprite()
    return _G


class Scene:
    def __init__(self, sc, tl):
        self.sc, self.tl = sc, tl
        self.t0, self.t1 = sc["f0"] / FPS, sc["f1"] / FPS
        z0, z1, *c = sc["cam"]
        self.zmax = max(z0, z1)
        src = Image.open(f"{SPEC['frames_dir']}/{SPEC['frames'][str(sc['id'])]}").convert("RGB")
        self.cover = max(W / src.width, H / src.height)
        bs = self.cover * self.zmax
        self.base = src.resize((round(src.width * bs), round(src.height * bs)), Image.LANCZOS)
        self.bw, self.bh = self.base.size
        self.src = np.asarray(src, np.float32) / 255
        def cl(z, x, y):
            mx, my = (W / 2 + 4) / (self.cover * src.width * z), (H / 2 + 4) / (self.cover * src.height * z)
            return min(max(x, mx), 1 - mx), min(max(y, my), 1 - my)
        self.cam = (z0, z1, *cl(z0, c[0], c[1]), *cl(z1, c[2], c[3]))
        self.words = {w["text"]: w for w in tl["words"] if w["scene"] == sc["id"]}
        self.fx = sc.get("fx", [])
        self.masks = {}
        G = globals_()
        for fx in self.fx:
            if fx["t"] == "bubble": self.bubble = G["bubble"]
        txt = sc.get("on_screen_text")
        self.top = top_sprite(txt, SPEC["layout"]["top_size"] * (1.25 if sc.get("text_at") else 1)) if txt else None

    def wt(self, w): return self.words[w]["start"]

    def affine(self, t):
        z0, z1, x0, y0, x1, y1 = self.cam
        e = ease(min(max((t - self.t0) / (self.t1 - self.t0), 0), 1), self.sc.get("linear"))
        z, cx, cy = z0 + (z1 - z0) * e, x0 + (x1 - x0) * e, y0 + (y1 - y0) * e
        dx = dy = 0.0
        for fx in self.fx:
            if fx["t"] == "shake":
                dx += fx["amp"] * noise(t, 3, fx["hz"]); dy += fx["amp"] * noise(t, 5, fx["hz"])
        s = z / self.zmax
        return (1 / s, 0, cx * self.bw - (W / 2 + dx) / s, 0, 1 / s, cy * self.bh - (H / 2 + dy) / s)

    def scr(self, p, A):
        return (p[0] * self.bw - A[2]) / A[0], (p[1] * self.bh - A[5]) / A[4]

    def mask(self, kind, box, A):
        key = (kind, tuple(box or ()))
        if key not in self.masks:
            r, g, b = self.src[..., 0], self.src[..., 1], self.src[..., 2]
            lum = 0.3 * r + 0.59 * g + 0.11 * b
            m = {"bright": np.clip((lum - 0.45) / 0.25, 0, 1),
                 "red": np.clip((r - np.maximum(g, b) - 0.06) / 0.12, 0, 1) * np.clip((r - 0.2) / 0.15, 0, 1),
                 "redglow": np.clip((r - np.maximum(g, b) - 0.15) / 0.1, 0, 1) * np.clip((r - 0.35) / 0.1, 0, 1),
                 "redspot": np.clip((r - np.maximum(g, b) - 0.15) / 0.1, 0, 1) * np.clip((r - 0.35) / 0.1, 0, 1),
                 "water": np.clip((0.42 - lum) / 0.15, 0, 1) * np.clip((b - r + 0.04) / 0.06, 0, 1)}[kind]
            if kind == "redglow": m = np.clip(ndimage.gaussian_filter(ndimage.maximum_filter(m, 5), 2.0) * 1.5, 0, 1)
            if kind == "redspot":
                lab, n = ndimage.label(m > 0.3)
                big = np.argmax(ndimage.sum(m > 0.3, lab, range(1, n + 1))) + 1
                m = ndimage.gaussian_filter(ndimage.binary_dilation(lab == big, iterations=6).astype(np.float32), 2.5)
                m = np.clip(m * 1.6, 0, 1)
            if box:
                hh, ww = m.shape; yy, xx = np.mgrid[0:hh, 0:ww]
                f = 0.03
                m = m * np.clip((xx / ww - box[0]) / f, 0, 1) * np.clip((box[2] - xx / ww) / f, 0, 1) * np.clip((yy / hh - box[1]) / f, 0, 1) * np.clip((box[3] - yy / hh) / f, 0, 1)
            self.masks[key] = Image.fromarray((m * 255).astype(np.uint8)).resize((self.bw, self.bh), Image.BILINEAR)
        return np.asarray(self.masks[key].transform((W, H), Image.AFFINE, A, Image.BILINEAR), np.float32)[..., None] / 255

    def bbox(self, box, A):
        (xa, ya), (xb, yb) = self.scr(box[:2], A), self.scr(box[2:], A)
        return max(int(xa), 0), max(int(ya), 0), min(int(xb) + 1, W), min(int(yb) + 1, H)

    def frame(self, f):
        t = f / FPS; A = self.affine(t); u = (t - self.t0) / (self.t1 - self.t0)
        img = np.asarray(self.base.transform((W, H), Image.AFFINE, A, Image.BICUBIC), np.float32)
        for fx in self.fx:
            getattr(self, "fx_" + fx["t"], lambda *a: None)(fx, img, t, u, A)
            if fx["t"] == "steps": img = self.steps(fx, img, t, A)
        G = globals_()
        o = np.random.RandomState(f).randint(0, 96, 2)
        img = img * G["vig"] + G["grain"][o[0]:o[0] + H, o[1]:o[1] + W]
        self.overlays(img, t, f)
        return np.clip(img, 0, 255).astype(np.uint8)

    def overlays(self, img, t, f):
        L = SPEC["layout"]
        if self.top:
            ta = self.sc.get("text_at")
            a = 1.0 if not ta else min(max((t - self.wt(ta)) / 0.35, 0), 1)
            comp(img, self.top, W / 2, H * L["top_y"], a)
        if hasattr(self, "bubble"):
            k = (f - round(self.wt("Izohda") * FPS))
            if k >= 0:
                s = [0.55, 0.85, 1.06, 1.1, 1.05, 1.01, 1.0][min(k, 6)]
                comp(img, self.bubble, W / 2, H * 0.205, 1.0, s)
        cache = globals_()["sub"]
        for w in self.tl["words"]:
            if round(w["start"] * FPS) <= f < round(w["off"] * FPS):
                d = disp(w["text"])
                if d not in cache: cache[d] = text_sprite([d], L["sub_size"], (255, 255, 255, 255), True)
                k = f - round(w["start"] * FPS)
                comp(img, cache[d], W / 2, H * L["sub_y"], 1.0, 1.05 - 0.05 * min(k, 4) / 4)

    # --- effects ---
    def fx_gain(self, fx, img, t, u, A):
        m = {"flicker": noise(t, self.sc["id"], 2.2), "pulse": math.sin(6.283 * t / 2.4),
             "ramp": -0.6 + 1.6 * min(u / 0.55, 1) ** 1.5}[fx["mode"]] * fx["amp"]
        if fx.get("mask"): img += img * self.mask(fx["mask"], fx.get("box"), A) * m
        else: img *= 1 + m

    def fx_salt(self, fx, img, t, u, A):
        P0, P1 = np.array(self.scr(fx["p0"], A)), np.array(self.scr(fx["p1"], A))
        dv = P1 - P0; n = np.array([dv[1], -dv[0]]) / np.linalg.norm(dv)
        w = fx["w"] * self.bw / A[0]
        r = np.random.RandomState(7).rand(fx["n"], 5)
        for ph, rate, off, sz, br in r:
            p = (t * (1.6 + 1.4 * rate) + ph) % 1.0
            q = p ** 1.25
            x, y = P0 + dv * q + n * (off - 0.5) * w * (0.5 + 0.9 * q)
            splat(img, x, y, 0.8 + 1.1 * sz, 0.8 + 1.1 * sz, 0, (0.55 + 0.45 * br) * math.sin(math.pi * p) ** 0.4, (250, 250, 246))

    def fx_ripple(self, fx, img, t, u, A):
        x0, y0, x1, y1 = self.bbox(fx["box"], A)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        cx, cy = self.scr(fx["c"], A)
        win = np.sin(np.pi * (xx - x0) / (x1 - x0)) ** 0.7 * np.sin(np.pi * (yy - y0) / (y1 - y0)) ** 0.7
        rr = np.hypot((xx - cx), (yy - cy) * 3)
        a = fx["amp"] * win
        dy = a * (np.sin(rr / 9 - t * 7) * np.exp(-rr / 260) + 0.5 * np.sin(xx / 23 + t * 2.3))
        dx = a * 0.6 * np.sin(yy / 7 - t * 3.1)
        reg = img[y0:y1, x0:x1].copy()
        for ch in range(3): img[y0:y1, x0:x1, ch] = ndimage.map_coordinates(reg[..., ch], [yy - y0 + dy, xx - x0 + dx], order=1, mode="nearest")
        img[y0:y1, x0:x1] += (np.sin(rr / 9 - t * 7) * np.exp(-rr / 200) * win * 10)[..., None]

    def fx_shimmer(self, fx, img, t, u, A):
        x0, y0, x1, y1 = self.bbox(fx["box"], A)
        G = globals_(); xx, yy = G["xx"][y0:y1, x0:x1], G["yy"][y0:y1, x0:x1]
        p = np.sin(xx / 37 + yy / 61 + t * 1.9) * np.sin(xx / 53 - yy / 29 - t * 1.3) + 0.5 * np.sin(yy / 23 + t * 2.7)
        m = self.mask(fx["mask"], fx["box"], A)[y0:y1, x0:x1]
        img[y0:y1, x0:x1] += (np.clip(p, 0, None) * fx["amp"] * 255)[..., None] * m * 0.6

    def fx_drops(self, fx, img, t, u, A):
        L = fx["len"] * self.bh / A[4]
        for i, p in enumerate(fx["pts"]):
            ph = ((t - self.t0) / 1.7 + i * 0.37) % 1.0
            x, y = self.scr(p, A)
            y += L * ph ** 1.6; a = min(ph / 0.1, 1) * min((1 - ph) / 0.15, 1)
            splat(img, x + 1.2, y + 1.8, 2.6, 3.8, 0, 0.25 * a, (40, 30, 30))
            splat(img, x, y, 2.3, 3.4, 0, 0.55 * a, (225, 235, 240))
            splat(img, x - 0.7, y - 1.0, 0.9, 0.9, 0, 0.8 * a, (255, 255, 255))

    def fx_wave(self, fx, img, t, u, A):
        G = globals_(); yy, xx = G["yy"], G["xx"]
        dx = fx["amp"] * np.sin(yy / 38 + t * 5.0)
        dy = fx["amp"] * 0.7 * np.sin(xx / 47 - t * 4.1)
        reg = img.copy()
        for ch in range(3): img[..., ch] = ndimage.map_coordinates(reg[..., ch], [yy + dy, xx + dx], order=1, mode="nearest")

    def fx_bubbles(self, fx, img, t, u, A):
        cx, cy = self.scr(fx["c"], A)
        for i, (ph, sp, dx, sz) in enumerate(np.random.RandomState(9).rand(fx["n"], 4)):
            p = ((t - self.t0) * (0.45 + 0.5 * sp) + ph) % 1.0
            x = cx + (dx - 0.5) * 260 + 14 * math.sin(6.283 * (p * 1.5 + ph))
            y = cy + 60 - p * 900
            R = 4 + 9 * sz + 4 * p; a = min(p / 0.12, 1) * min((1 - p) / 0.2, 1) * 0.7
            splat(img, x, y, R, R, 0, 0.18 * a, (210, 230, 240))
            splat(img, x - R * 0.35, y - R * 0.35, R * 0.22 + 0.6, R * 0.22 + 0.6, 0, 0.9 * a, (250, 252, 255))

    def fx_flash(self, fx, img, t, u, A):
        k = min(max((t - (self.t1 - fx["dur"])) / fx["dur"], 0), 1) ** 1.3 * 0.85
        if k > 0: img *= 1 - k; img += np.asarray(fx["col"], np.float32) * k

    def fx_fibres(self, fx, img, t, u, A):
        r = np.random.RandomState(self.sc["id"] * 7 + 1).rand(fx["n"], 9)
        src = self.scr(fx["src"], A) if fx.get("src") else None
        for x0, y0, vx, vy, wa, wf, ln, ang, al in r:
            near = ln > 0.75
            if src:
                p = ((t - self.t0) * (0.12 + 0.15 * vx) + x0) % 1.0
                d = 120 + 700 * p; th = -2.6 + 3.5 * y0
                x, y = src[0] + d * math.cos(th) * (0.6 + vy), src[1] + d * math.sin(th) * 0.9 - 80 * p
                a = (0.35 + 0.4 * al) * min(p / 0.15, 1) * min((1 - p) / 0.25, 1)
            else:
                x = (x0 * (W + 200) + t * (10 + 26 * vx) * (1.8 if near else 1)) % (W + 200) - 100
                y = (y0 * (H + 200) + t * (6 + 16 * vy) * (1.8 if near else 1)) % (H + 200) - 100
                a = 0.3 + 0.45 * al
            x += (8 + 10 * wa) * math.sin(6.283 * (0.15 + 0.3 * wf) * t + 9 * ang)
            sx, sy = (4 + 7 * ln) * (1.5 if near else 1), (1.0 + 0.7 * wa) * (1.6 if near else 1)
            splat(img, x, y, sx, sy, ang * 6.283 + 0.6 * math.sin(t * (0.3 + wf)), a * (0.75 if near else 1), (206, 208, 212))
        for i, p in enumerate(fx.get("settle", [])):
            ts = self.t0 + (self.t1 - self.t0) * (0.35 + 0.15 * i)
            k = min(max((t - (ts - 2.2)) / 2.2, 0), 1)
            if k <= 0: continue
            tx, ty = self.scr(p, A); e = 1 - (1 - k) ** 2
            x, y = tx - 90 * (1 - e) + 12 * math.sin(4 * k + i), ty - 320 * (1 - e)
            splat(img, x, y, 5.5, 1.1, 0.4 + i + 0.5 * (1 - e), 0.8, (214, 216, 220))

    def fx_redpulse(self, fx, img, t, u, A):
        d = t - self.wt(fx["word"])
        env = (1 - math.exp(-d / 0.07)) * math.exp(-d / 0.8) if d > 0 else 0
        env += 0.12 * (0.5 + 0.5 * math.sin(6.283 * t / 1.9))
        if not hasattr(self, "rglow"):
            G = globals_()
            g = np.exp(-(((G["xx"] - fx["at"][0] * W) / (0.55 * W)) ** 2 + ((G["yy"] - fx["at"][1] * H) / (0.35 * H)) ** 2))
            self.rglow = (g[..., None] * np.array([150, 18, 12], np.float32)).astype(np.float32)
        img += self.rglow * env

    def fx_sway(self, fx, img, t, u, A):
        cx, cy = self.scr(fx["c"], A)
        cx += fx["amp"] * W * math.sin(6.283 * t / 2.8)
        G = globals_()
        gx = np.exp(-0.5 * ((G["xx"][0] - cx) / (0.2 * W)) ** 2)
        gy = np.exp(-0.5 * ((G["yy"][:, 0] - cy) / (0.2 * H)) ** 2)
        pool = (gy[:, None] * gx[None, :])[..., None] * (0.16 + 0.03 * noise(t, 4, 1.5))
        img += pool * (255 - img) * np.array([0.8, 0.95, 1.0], np.float32)

    def fx_flares(self, fx, img, t, u, A):
        for i, (x, y, kind) in enumerate(fx["pts"]):
            sx, sy = self.scr((x, y), A)
            g = 0.75 + 0.25 * math.sin(6.283 * (0.8 * t + 0.29 * i))
            col = (255, 70, 45) if kind == 0 else (255, 232, 190)
            splat(img, sx, sy, 7, 7, 0, 0.55 * g, col, True)
            splat(img, sx, sy, 34, 24, 0, 0.22 * g, col, True)

    def fx_band(self, fx, img, t, u, A):
        G = globals_()
        for st in fx["at"]:
            p = (t - (self.t0 + st * (self.t1 - self.t0))) / fx["dur"]
            if 0 <= p <= 1:
                if not hasattr(self, "D"): self.D = G["xx"] * 0.82 + G["yy"] * 0.57
                pos = -0.25 * W + p * 2.1 * W
                prof = np.exp(-0.5 * ((self.D - pos) / 110) ** 2) * (math.sin(math.pi * p) * 0.3)
                img += prof[..., None] * (255 - img)

    def steps(self, fx, img, t, A):
        lv = 1.0
        for w, nxt in zip(fx["words"], fx["levels"]):
            d = t - self.wt(w)
            if d >= 0: lv = nxt
            elif d > -0.3: lv = lv if math.sin(6.283 * 11 * d) > 0 else (lv + nxt) / 2
        m = self.mask("redglow", None, A)
        return img * (lv * (1 - m) + m * 1.08)

    def fx_redfade(self, fx, img, t, u, A):
        k = min(max((t - self.wt(fx["word"])) / 0.45, 0), 1)
        if k > 0: img *= 1 - self.mask("redspot", None, A) * k * 0.88


def render_segment(args):
    k, tl = args
    sc = tl["scenes"][k]; out = f"{SEG}/seg_{sc['id']:02d}.mp4"
    if os.path.exists(out): return sc["id"], 0.0
    t = time.time(); S = Scene(sc, tl)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", out + ".tmp.mp4"], stdin=subprocess.PIPE)
    for f in range(sc["f0"], sc["f1"]): p.stdin.write(S.frame(f).tobytes())
    p.stdin.close(); p.wait(); os.rename(out + ".tmp.mp4", out)
    return sc["id"], time.time() - t


def main(mode):
    tl = timeline(); json.dump(tl, open(f"{WORK}/timeline.json", "w"), ensure_ascii=False)
    if mode == "keyframes":
        os.makedirs(f"{WORK}/kf", exist_ok=True)
        picks = [(0, 1)] + [((s["f0"] + s["f1"]) // 2, s["id"]) for s in tl["scenes"]]
        picks += [(round(w["start"] * FPS) + 6, w["scene"]) for w in tl["words"] if w["text"] in ("Izohda", "Davomi")]
        if len(sys.argv) > 2: picks = [(int(f), next(s["id"] for s in tl["scenes"] if s["f0"] <= int(f) < s["f1"])) for f in sys.argv[2:]]
        for f, sid in picks:
            sc = next(s for s in tl["scenes"] if s["id"] == sid)
            Image.fromarray(Scene(sc, tl).frame(f)).save(f"{WORK}/kf/f{f:05d}_s{sid:02d}.png")
        return
    os.makedirs(SEG, exist_ok=True)
    order = sorted(range(len(tl["scenes"])), key=lambda k: -(tl["scenes"][k]["f1"] - tl["scenes"][k]["f0"]))
    with Pool(4) as pool:
        for sid, dt in pool.imap_unordered(render_segment, [(k, tl) for k in order]):
            print(f"scene {sid:02d} done {dt:.1f}s", flush=True)
    with open(f"{SEG}/list.txt", "w") as fl:
        for s in tl["scenes"]: fl.write(f"file 'seg_{s['id']:02d}.mp4'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{SEG}/list.txt", "-c", "copy", f"{WORK}/video.mp4"], check=True)
    out = f"{HERE}/../galati_ishlar_9.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{WORK}/video.mp4", "-i", f"{WORK}/mix.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)
    print("done", out)


if __name__ == "__main__": main(sys.argv[1])
