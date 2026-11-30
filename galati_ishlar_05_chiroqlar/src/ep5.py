"""G'alati ishlar, 5-qism «Chiroqlar»: one generic, data-driven renderer.
episode.json (scenes, camera keys, fx) + timing.json (words, scene frames) -> frame(f) -> segments -> mp4."""
import json, os, sys, math, bisect, subprocess, functools, time
from multiprocessing import Pool
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
BUILD = os.environ.get("EP5_BUILD", os.path.join(ROOT, "build"))
EP = json.load(open(os.path.join(HERE, "episode.json"), encoding="utf-8"))
TM = json.load(open(os.path.join(HERE, "timing.json"), encoding="utf-8"))
W, H, FPS, NF = 1080, 1920, TM["fps"], TM["frames"]
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
SC = {s["id"]: s for s in EP["scenes"]}
TS = {s["id"]: s for s in TM["scenes"]}
F0 = [s["f0"] for s in TM["scenes"]]
SUB_Y, BUBBLE_Y, TEXT_Y = 0.695 * H, 0.585 * H, 0.2 * H
cv2.setNumThreads(1)


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
PAL = {k: rgb(v) for k, v in dict(night="#14161C", moon="#3A4A66", red="#E0483C", green="#3FA05A", yellow="#F2C14E",
                                  blue="#3D7FD6", paint="#1A1A1A", cream="#F4EDDF", ink="#1F292C", wire="#1E3A26").items()}
BULB_COLS = [PAL[k] for k in ("red", "green", "yellow", "blue")]
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def ss(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def back(x, k=1.8): x = min(max(x, 0.0), 1.0) - 1; return 1 + x * x * ((k + 1) * x + k)
def hnoise(seed, i): return ((np.sin(np.asarray(i) * 12.9898 + seed * 78.233) * 43758.5453) % 1.0)


def vnoise(seed, t, hz):
    """smooth value noise in [0,1], a pure function of time"""
    x = t * hz; i = math.floor(x); u = x - i; u = u * u * (3 - 2 * u)
    return float(hnoise(seed, i) * (1 - u) + hnoise(seed, i + 1) * u)


def tval(sid, spec):
    ts = TS[sid]
    if isinstance(spec, (int, float)):
        return ts["start"] + spec
    base, off = spec, 0.0
    for i in range(len(spec) - 1, 1, -1):
        if spec[i] in "+-" and spec[i + 1:].replace(".", "").isdigit():
            base, off = spec[:i], float(spec[i:]); break
    if base == "end": t = (ts["f1"] - 1) / FPS
    elif base == "text_end": t = ts["words"][-1]["e"]
    else: t = next(w["s"] for w in ts["words"] if w["w"].strip("?!").lower() == base[2:].lower())
    return t + off


def env(sid, keys, t):
    """piecewise-linear envelope from [[time_spec, value], ...]; equal times make a step"""
    ts = [tval(sid, k[0]) for k in keys]; i = bisect.bisect_right(ts, t)
    if i == 0: return keys[0][1]
    if i == len(ts): return keys[-1][1]
    u = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-6)
    return keys[i - 1][1] + (keys[i][1] - keys[i - 1][1]) * u


# ------------------------------------------------------------------ plates (built once at full size, cached)
@functools.lru_cache(None)
def src(img):
    return cv2.cvtColor(cv2.imread(os.path.join(ROOT, "assets", "%02d.jpg" % img)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def unlit(x):
    y = 0.3 * x * (1 - 0.35 * x * x)
    lum = (y @ LUM)[..., None]
    y = 0.55 * y + 0.45 * lum * PAL["moon"] / (PAL["moon"] @ LUM)
    return (0.7 * y + 0.3 * PAL["night"]).astype(np.float32)


def has_alpha(sid): return any(f["type"] == "alphabet" for f in SC[sid].get("fx", []))


@functools.lru_cache(None)
def plate(img, zp, alpha=False):
    x = cv2.resize(src(img), (round(W * zp), round(H * zp)), interpolation=cv2.INTER_LANCZOS4)
    x = np.clip(x + 0.35 * (x - cv2.GaussianBlur(x, (0, 0), 1.2 * zp)), 0, 1)
    if alpha:
        paint_alphabet(x, img)
    return x


@functools.lru_cache(None)
def plate_unlit(img, zp, alpha=False): return unlit(plate(img, zp, alpha))


def zp_of(sid):
    sc = SC[sid]
    shake = sc.get("shake", 0) + max([j[1] for j in sc.get("jolts", [])] + [0])
    return math.ceil(max(k[1] for k in sc["cam"]) * (1 + 3 * shake / W) * 100) / 100


# ------------------------------------------------------------------ alphabet overlay (images 18, 19)
def layout():
    x0, y0, x1, y1 = EP["alphabet_box"]; mx, my = 0.06 * (x1 - x0), 0.06 * (y1 - y0)
    x0, x1, y0, y1 = x0 + mx, x1 - mx, y0 + my, y1 - my
    cw, rh = (x1 - x0) / 12, (y1 - y0) / 3
    out = []
    for r, row in enumerate(EP["alphabet_rows"]):
        chs = row.split(); off = (12 - len(chs)) * cw / 2
        for c, ch in enumerate(chs):
            out.append(dict(ch=ch, row=r, x=x0 + off + (c + .5) * cw, ly=y0 + (r + .34) * rh, wy=y0 + (r + .62) * rh, by=y0 + (r + .85) * rh))
    return out, cw, rh
LET, CW, RH = layout()
assert len(LET) == 35


def focus(chars):
    L = [l for l in LET if l["ch"] in chars]
    xs, ys = [l["x"] for l in L], [l["ly"] for l in L] + [l["by"] for l in L]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def noise2(shape, sigma, seed):
    n = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal(shape).astype(np.float32), (0, 0), sigma)
    return n / (n.std() + 1e-6)


def letter_alpha(ch, i, cap, cw, S=3):
    """hand-brushed capital: glyph -> wobbly displaced edges, dry-brush streaks, optional drip; returns alpha at S x"""
    fs = int(cap * S / 0.727); w, h = int(cw * 1.6) * S, int(cap * 2.6) * S
    im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT.replace("Black", "ExtraBold"), fs); base = int(h * 0.62)
    d.text((w / 2, base), ch, font=font, fill=255, anchor="ms")
    a = np.asarray(im, np.float32) / 255
    cols = np.flatnonzero(a.max(0) > 0.5); gw = cols[-1] - cols[0] + 1
    if gw > 0.78 * cw * S:  # squeeze wide letters into the cell
        k = 0.78 * cw * S / gw
        sq = cv2.resize(a, (max(1, int(w * k)), h), interpolation=cv2.INTER_AREA)
        a = np.zeros_like(a); o = (w - sq.shape[1]) // 2; a[:, o:o + sq.shape[1]] = sq
    rng = np.random.default_rng(100 + i)
    if rng.random() < 0.2:  # a few short drips from the lowest stroke
        rows = np.flatnonzero(a.max(1) > 0.5); yb = rows[-1]
        xs = np.flatnonzero(a[yb - int(0.04 * cap * S)] > 0.5)
        if len(xs):
            xd = int(rng.choice(xs)); ln = cap * S * rng.uniform(0.12, 0.26); r = 0.05 * cap * S
            pim = Image.fromarray((a * 255).astype(np.uint8)); pd = ImageDraw.Draw(pim)
            pd.line([(xd, yb - 2 * r), (xd, yb + ln)], fill=255, width=int(2 * r * 0.8))
            pd.ellipse([xd - r, yb + ln - r, xd + r, yb + ln + r * 1.3], fill=255)
            a = np.asarray(pim, np.float32) / 255
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    amp = 0.03 * cap * S
    a = cv2.remap(a, gx + amp * noise2(a.shape, 0.09 * cap * S, i), gy + amp * noise2(a.shape, 0.09 * cap * S, i + 50), cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(a, (0, 0), 0.025 * cap * S)
    a = np.clip((a - 0.5 + 0.13 * noise2(a.shape, 0.035 * cap * S, i + 90)) / 0.12 + 0.5, 0, 1)
    streak = cv2.GaussianBlur(np.random.default_rng(i + 7).random(a.shape).astype(np.float32), (0, 0), sigmaX=0.012 * cap * S, sigmaY=0.14 * cap * S)
    streak = (streak - streak.mean()) / (streak.std() + 1e-6)
    return a * np.clip(0.94 - 0.06 * streak, 0.78, 1)


def pear(d, x, top, by, rb, fill):
    d.polygon([(x - 0.38 * rb, top), (x + 0.38 * rb, top), (x + 0.96 * rb, by - 0.45 * rb), (x - 0.96 * rb, by - 0.45 * rb)], fill=fill)
    d.ellipse([x - rb, by - rb, x + rb, by + rb], fill=fill)


def bulb_geom(l, Pw, Ph):
    cw, rh = CW * Pw, RH * Ph
    x, wy, by = l["x"] * Pw, l["wy"] * Ph, l["by"] * Ph
    return x, wy, wy + 0.11 * rh, by, 0.18 * cw, cw, rh


ALPHA_DELTAS = {}


def premul(im): a = np.asarray(im, np.float32) / 255; a[..., :3] *= a[..., 3:]; return a


def paint_alphabet(x, img):
    """letters multiplied onto the wall + wire, sockets, unlit glass; stores per-bulb lit deltas for this plate"""
    Ph, Pw = x.shape[:2]; S = 3; cw, rh = CW * Pw, RH * Ph; cap = 0.46 * rh
    paint = 1 - 0.93 * (1 - PAL["paint"])
    for i, l in enumerate(LET):
        a = letter_alpha(l["ch"], i, cap, cw, S)
        h, w = a.shape; ox = int(l["x"] * Pw - w / S / 2); oy = int(l["ly"] * Ph + cap / 2 - h / S * 0.62)
        a = cv2.resize(a, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA)
        sx, sy = l["x"] * Pw - (ox + w / S / 2), (l["ly"] * Ph + cap / 2) - (oy + h / S * 0.62)
        a = cv2.warpAffine(a, np.float32([[1, 0, sx], [0, 1, sy]]), (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR)
        reg = x[oy:oy + a.shape[0], ox:ox + a.shape[1]]
        reg *= 1 - a[..., None] * (1 - paint)
    X0, X1 = int((EP["alphabet_box"][0] - 0.03) * Pw), int((EP["alphabet_box"][2] + 0.03) * Pw)
    Y0, Y1 = int((EP["alphabet_box"][1] - 0.01) * Ph), int((EP["alphabet_box"][3] + 0.03) * Ph)
    lay = Image.new("RGBA", ((X1 - X0) * S, (Y1 - Y0) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    P = lambda px, py: ((px - X0) * S, (py - Y0) * S)
    c8 = lambda c, a=255: tuple(int(v * 255) for v in np.clip(c, 0, 1)) + (a,)
    for r in range(3):
        row = [bulb_geom(l, Pw, Ph) for l in LET if l["row"] == r]
        anchors = [(row[0][0] - 0.5 * cw, row[0][1] - 0.12 * rh)] + [(g[0], g[1]) for g in row] + [(row[-1][0] + 0.5 * cw, row[-1][1] - 0.12 * rh)]
        pts = []
        for (ax, ay), (bx_, by_) in zip(anchors, anchors[1:]):
            for k in range(10):
                u = k / 10; pts.append(P(ax + (bx_ - ax) * u, ay + (by_ - ay) * u + 0.09 * rh * 4 * u * (1 - u)))
        pts.append(P(*anchors[-1]))
        d.line(pts, fill=c8(PAL["wire"]), width=max(2, int(0.045 * cw * S)), joint="curve")
    for i, l in enumerate(LET):
        bx, wy, top, by, rb, _, _ = bulb_geom(l, Pw, Ph); col = BULB_COLS[i % 4]
        d.rounded_rectangle([*P(bx - 0.1 * cw, wy - 0.02 * rh), *P(bx + 0.1 * cw, top)], radius=0.03 * cw * S, fill=c8(rgb("#18261C")))
        sx, sy = P(bx, by)
        pear(d, sx, P(0, top)[1], sy, rb * S, c8(col * 0.38 + 0.1))
        d.ellipse([sx - 0.62 * rb * S, sy - 0.75 * rb * S, sx - 0.2 * rb * S, sy - 0.05 * rb * S], fill=c8(col * 0.38 + 0.3, 140))
    lay = cv2.resize(premul(lay), (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
    reg = x[Y0:Y1, X0:X1]; reg[:] = reg * (1 - lay[..., 3:]) + lay[..., :3]
    deltas = []
    for i, l in enumerate(LET):
        bx, wy, top, by, rb, _, _ = bulb_geom(l, Pw, Ph); col = BULB_COLS[i % 4]
        R = 1.6 * cw; gx, gy = bx, by - 0.18 * rh
        x0, x1, y0, y1 = int(gx - 2 * R), int(gx + 2 * R) + 1, int(gy - 2 * R), int(gy + 2 * R) + 1
        im = Image.new("RGBA", ((x1 - x0) * S, (y1 - y0) * S), (0, 0, 0, 0)); dd = ImageDraw.Draw(im)
        q = lambda px, py: ((px - x0) * S, (py - y0) * S)
        sx, sy = q(bx, by)
        pear(dd, sx, q(0, top)[1] + 0.5 * S, sy, rb * S * 1.1, c8(col * 0.55 + 0.45))
        dd.ellipse([sx - 0.68 * rb * S, sy - 0.6 * rb * S, sx + 0.68 * rb * S, sy + 0.72 * rb * S], fill=c8(0.12 * col + 0.88))
        g = cv2.resize(premul(im), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        base = x[y0:y1, x0:x1]
        lit = base * (1 - g[..., 3:]) + g[..., :3]
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        glow = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / R ** 2 * 2.0)[..., None]
        lit = lit * (1 - 0.8 * glow * (1 - col)) + 0.7 * glow * col
        deltas.append((y0, y1, x0, x1, (lit - base).astype(np.float32)))
    ALPHA_DELTAS[(img, Pw, Ph)] = deltas


def alphabet_events(sid):
    """[(time, letter index)] when each bulb switches on; shared with the sound track"""
    ev = []
    for s in next(f for f in SC[sid]["fx"] if f["type"] == "alphabet").get("seq", []):
        idx = [next(i for i, l in enumerate(LET) if l["ch"] == ch) for ch in s["letters"]]
        t1 = tval(sid, s["to"]); n = len(idx)
        t0 = tval(sid, s["from"]) if "from" in s else t1 - s["step"] * (n - 1)
        ev += [(t0 + (t1 - t0) * k / max(n - 1, 1), i) for k, i in enumerate(idx)]
    return ev


# ------------------------------------------------------------------ fx in plate space
class Ctx:
    def __init__(s, sid, t):
        s.sid, s.t, s.sc = sid, t, SC[sid]; s.zp = zp_of(sid); s.img = s.sc["image"]; s.ab = has_alpha(sid)
        s.lit = plate(s.img, s.zp, s.ab); s.Ph, s.Pw = s.lit.shape[:2]; s.own = False
    def ul(s): return plate_unlit(s.img, s.zp, s.ab)
    def mut(s, cv):
        if not s.own: cv = cv.copy(); s.own = True
        return cv
    def px(s, p): return p[0] * s.Pw, p[1] * s.Ph
    def box(s, b): return slice(int(b[1] * s.Ph), int(b[3] * s.Ph)), slice(int(b[0] * s.Pw), int(b[2] * s.Pw))


@functools.lru_cache(None)
def radial(Pw, Ph, pos, r, zp):
    R = r * W * zp; cx, cy = pos[0] * Pw, pos[1] * Ph
    x0, x1, y0, y1 = max(0, int(cx - 2.5 * R)), min(Pw, int(cx + 2.5 * R) + 1), max(0, int(cy - 2.5 * R)), min(Ph, int(cy + 2.5 * R) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return (slice(y0, y1), slice(x0, x1)), np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / R ** 2 * 1.6)[..., None]


def fx_unlit(c, p, cv):
    if "from" not in p or c.t >= tval(c.sid, p["from"]):
        c.own = False; return c.ul()
    return cv


def fx_wipe(c, p, cv):
    t0, t1 = tval(c.sid, p["t0"]), tval(c.sid, p["t1"])
    edge = p["x0"] + (p["x1"] - p["x0"]) * min(max((c.t - t0) / (t1 - t0), 0), 1)
    xs = (np.arange(c.Pw, dtype=np.float32) + 0.5) / c.Pw
    m = ss((edge - xs) / p["soft"] + 0.5)[None, :, None]
    ul = c.ul(); c.own = True
    return ul + (c.lit - ul) * m


def fx_flicker(c, p, cv):
    d = sum(np.interp(c.t - tval(c.sid, a), [0, .05, .06, .09, .1, .14, .22], [1, 1, .25, .25, .85, .85, 0], left=0, right=0) for a in p["at"])
    if d <= 0: return cv
    sl, g = radial(c.Pw, c.Ph, tuple(p["pos"]), p["r"], c.zp); _, glass = radial(c.Pw, c.Ph, tuple(p["pos"]), p["r"] / 4, c.zp)
    k = 0.3 * g; k[tuple(slice((n - m) // 2, (n - m) // 2 + m) for n, m in zip(g.shape[:2], glass.shape[:2]))] += 0.7 * glass
    cv = c.mut(cv); cv[sl] -= d * np.minimum(k, 1) * (c.lit[sl] - c.ul()[sl])
    return cv


def fx_glow(c, p, cv):
    a = env(c.sid, p["env"], c.t)
    if a <= 0: return cv
    sl, g = radial(c.Pw, c.Ph, tuple(p["pos"]), p["r"], c.zp)
    cv = c.mut(cv); cv[sl] = 1 - (1 - cv[sl]) * (1 - a * g * rgb(p["color"]))
    return cv


@functools.lru_cache(None)
def bloom_map(img, zp, box):
    lit = plate(img, zp); Ph, Pw = lit.shape[:2]
    m = np.zeros((Ph, Pw, 1), np.float32); m[int(box[1] * Ph):int(box[3] * Ph), int(box[0] * Pw):int(box[2] * Pw)] = 1
    hl = np.maximum(lit - 0.42, 0) * cv2.GaussianBlur(m, (0, 0), 0.006 * Pw)[..., None]
    return 0.3 * hl + 2.2 * cv2.GaussianBlur(hl, (0, 0), 0.016 * Pw)


def fx_bloom(c, p, cv):
    a = 0.3 + 0.3 * math.sin(2 * math.pi * p["freq"] * (c.t - TS[c.sid]["start"]) - 1.2)
    cv = c.mut(cv); cv += a * bloom_map(c.img, c.zp, tuple(p["box"]))
    return cv


@functools.lru_cache(None)
def glass_mask(img, zp, box):
    lit = plate(img, zp); Ph, Pw = lit.shape[:2]
    sl = (slice(int(box[1] * Ph), int(box[3] * Ph)), slice(int(box[0] * Pw), int(box[2] * Pw)))
    r = lit[sl]; m = ss((r[..., 2] - r[..., 0] - 0.02) / 0.08) * ss((0.75 - r @ LUM) / 0.2)
    yy, xx = np.mgrid[sl[0], sl[1]].astype(np.float32)
    return sl, cv2.GaussianBlur(m, (0, 0), 0.004 * Pw)[..., None], xx / Pw, yy / Ph


def fx_shimmer(c, p, cv):
    sl, m, xn, yn = glass_mask(c.img, c.zp, tuple(p["box"])); t = c.t
    s = np.sin(22 * (0.8 * xn + 0.6 * yn) - 1.1 * t) * np.sin(13 * (-0.5 * xn + 0.9 * yn) + 0.7 * t + 1.3)
    cv = c.mut(cv); cv[sl] += 0.11 * (0.5 + 0.5 * s)[..., None] ** 2 * m * np.array([0.62, 0.72, 0.95], np.float32)
    return cv


@functools.lru_cache(None)
def bulbs_in(img, box):
    x = (src(img) * 255).astype(np.uint8); hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
    h, w = x.shape[:2]; m = ((hsv[..., 2] > 190) & (hsv[..., 1] > 70)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        cx, cy = cen[i][0] / w, cen[i][1] / h
        if st[i, 4] >= 6 and box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
            out.append(((cx, cy), tuple(float(v) for v in (src(img)[lab == i].mean(0))), min(0.035, 0.6 * math.sqrt(st[i, 4]) / w + 0.012)))
    return out


def fx_twinkle(c, p, cv):
    cv = c.mut(cv)
    for k, (pos, col, r) in enumerate(bulbs_in(c.img, tuple(p["box"]))):
        a = 0.22 + 0.28 * (0.5 + 0.5 * math.sin(2 * math.pi * (0.5 + hnoise(3, k)) * c.t + 6.3 * hnoise(4, k)))
        sl, g = radial(c.Pw, c.Ph, pos, r, c.zp)
        cv[sl] = 1 - (1 - cv[sl]) * (1 - a * g * np.array(col, np.float32))
    return cv


def fx_bulge(c, p, cv):
    ts = TS[c.sid]
    s = p["s"][0] + (p["s"][1] - p["s"][0]) * ss((c.t - ts["start"]) / (ts["end"] - ts["start"]))
    cx, cy = c.px(p["pos"]); rx, ry = p["r"][0] * c.Pw, p["r"][1] * c.Ph
    x0, x1, y0, y1 = int(cx - 1.6 * rx), int(cx + 1.6 * rx), int(cy - 1.6 * ry), int(cy + 1.6 * ry)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    rho = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2); k = 1 + (s - 1) * (1 - ss((rho - 0.7) / 0.8))
    cv = c.mut(cv); reg = cv[y0:y1, x0:x1].copy()
    cv[y0:y1, x0:x1] = cv2.remap(reg, (cx + (xx - cx) / k - x0).astype(np.float32), (cy + (yy - cy) / k - y0).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return cv


@functools.lru_cache(None)
def swing_amp(Pw, Ph, band, keep, amp):
    y1 = int(band[1] * Ph); yn = (np.arange(y1, dtype=np.float32) / Ph)[:, None]
    e = ss(yn / 0.06) * (1 - ss((yn - (band[1] - 0.07)) / 0.07))
    m = np.ones((y1, Pw), np.float32)
    for b in keep:
        m[int(b[1] * Ph):int(b[3] * Ph), int(b[0] * Pw):int(b[2] * Pw)] = 0
    return amp * Pw * e * cv2.GaussianBlur(m, (0, 0), 0.01 * Pw), np.arange(Pw, dtype=np.float32) / Pw


def fx_swing(c, p, cv):
    A, xn = swing_amp(c.Pw, c.Ph, tuple(p["band"]), tuple(map(tuple, p["keep"])), p["amp"])
    dx = A * np.sin(2 * math.pi * 0.85 * c.t + 6.0 * xn)[None, :]
    yy, xx = np.mgrid[0:A.shape[0], 0:c.Pw].astype(np.float32)
    cv = c.mut(cv); cv[:A.shape[0]] = cv2.remap(cv[:A.shape[0]].copy(), xx - dx, yy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return cv


def fx_red_flicker(c, p, cv):
    n = 0.6 * vnoise(11, c.t, 9) + 0.4 * vnoise(12, c.t, 23)
    c.own = True
    return cv * (np.array([1, 0.93, 0.93], np.float32) * (0.7 + 0.3 * n))


def fx_alphabet(c, p, cv):
    deltas = ALPHA_DELTAS[(c.img, c.Pw, c.Ph)]; a = np.zeros(35)
    for t0, i in alphabet_events(c.sid):
        if c.t >= t0: a[i] = 0.85 + 0.4 * math.exp(-(c.t - t0) / 0.08)
    if "flicker" in p and c.t >= tval(c.sid, p["flicker"]):
        k = math.floor(c.t * 14)
        a = np.where(hnoise(np.arange(35) + 1, k) > 0.4, 0.3 + 0.9 * hnoise(np.arange(35) + 50, k), 0.05)
        room = 0.6 * hnoise(99, k)
        ul = c.ul(); cv = cv + room * (ul - cv); c.own = True
    if not a.any(): return cv
    cv = c.mut(cv)
    for i in np.flatnonzero(a):
        y0, y1, x0, x1, d = deltas[i]; cv[y0:y1, x0:x1] += a[i] * d
    return cv


FX = {k[3:]: v for k, v in globals().items() if k.startswith("fx_")}


# ------------------------------------------------------------------ camera: subpixel affine, no integer jitter
def camera(sid, t):
    sc, keys = SC[sid], []
    for k in sc["cam"]:
        cx, cy = (k[2], k[3]) if not isinstance(k[2], str) else focus(k[2])
        keys.append((tval(sid, k[0]), k[1], cx, cy, k[4] if len(k) > 4 else "lin"))
    i = max(1, min(bisect.bisect_right([k[0] for k in keys], t), len(keys) - 1))
    a, b = keys[i - 1], keys[i]
    u = (t - a[0]) / max(b[0] - a[0], 1e-6)
    if b[4] == "out": u = 1 - (1 - min(u, 1)) ** 3
    elif b[4] == "inout": u = min(max(u, 0), 1); u = u * u * (3 - 2 * u)
    z, cx, cy = (a[j] + (b[j] - a[j]) * u for j in (1, 2, 3))
    A = sc.get("shake", 0)
    dx = A * (0.6 * math.sin(5.7 * t + 1) + 0.4 * math.sin(10.7 * t + 2))
    dy = A * (0.6 * math.sin(6.9 * t + 3) + 0.4 * math.sin(14.5 * t))
    rot = math.radians(A * 0.05 * math.sin(4.4 * t + 0.5))
    for tj, amp in sc.get("jolts", []):
        tau = t - tval(sid, tj)
        if tau >= 0:
            e = amp * math.exp(-tau * 9); dy += e * math.sin(2 * math.pi * 7 * tau + 0.3); dx += 0.5 * e * math.sin(2 * math.pi * 5 * tau)
    return z, cx, cy, dx, dy, rot


def view_matrix(sid, t, Pw, Ph, zp):
    z, cx, cy, dx, dy, rot = camera(sid, t); s = zp / z
    c, sn = math.cos(rot), math.sin(rot)
    hx, hy = s * (W / 2 * c + H / 2 * abs(sn)), s * (H / 2 * c + W / 2 * abs(sn))
    px = min(max(cx * Pw + dx * s, hx), Pw - hx); py = min(max(cy * Ph + dy * s, hy), Ph - hy)
    return np.array([[s * c, -s * sn, px - s * (c * W / 2 - sn * H / 2)], [s * sn, s * c, py - s * (sn * W / 2 + c * H / 2)]]), s


# ------------------------------------------------------------------ output-space overlays (sprites cached)
def font(sz): return ImageFont.truetype(FONT, sz)


def text_sprite(lines, size, fill, stroke, shadow, gap=0.12):
    f = font(size); pad = int(size * 0.5)
    ws = [f.getbbox(l, stroke_width=stroke)[2] for l in lines]
    w, lh = max(ws) + 2 * pad, int(size * (1 + gap))
    h = lh * len(lines) + 2 * pad
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh = Image.new("L", (w, h), 0); d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh)
    for k, l in enumerate(lines):
        y = pad + k * lh + lh / 2
        ds.text((w / 2, y + shadow[1]), l, font=f, fill=255, anchor="mm", stroke_width=stroke + 2)
        d.text((w / 2, y), l, font=f, fill=fill, anchor="mm", stroke_width=stroke, stroke_fill=(20, 22, 28, 255))
    sha = cv2.GaussianBlur(np.asarray(sh, np.float32) / 255, (0, 0), shadow[0]) * shadow[2]
    fg = np.asarray(im, np.float32) / 255; a = fg[..., 3:]
    out = np.zeros((h, w, 4), np.float32)
    out[..., 3] = a[..., 0] + sha * (1 - a[..., 0])
    out[..., :3] = fg[..., :3] * a
    return out


@functools.lru_cache(None)
def word_sprite(word):
    red = word.strip("?!").lower() in [w.lower() for w in EP["red_words"]]
    size = 100
    while font(size).getlength(word) > 0.84 * W: size -= 4
    return text_sprite([word], size, tuple(int(v * 255) for v in PAL["red"]) + (255,) if red else (255, 255, 255, 255), 4, (7, 6, 0.6))


@functools.lru_cache(None)
def screen_sprite(text):
    size, lines = 132, [text]
    if font(size).getlength(text) > 0.86 * W:
        ws = text.split(); k = max(range(1, len(ws)), key=lambda k: -abs(len(" ".join(ws[:k])) - len(" ".join(ws[k:]))))
        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
    while max(font(size).getlength(l) for l in lines) > 0.86 * W: size -= 4
    return text_sprite(lines, size, tuple(int(v * 255) for v in PAL["cream"]) + (255,), 0, (14, 8, 0.85), 0.05)


@functools.lru_cache(None)
def bubble_sprite():
    S, bw, bh, tail = 2, 900, 200, 46
    w, h = (bw + 80) * S, (bh + tail + 80) * S
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    sh = Image.new("L", (w, h), 0); ds = ImageDraw.Draw(sh)
    x0, y0 = 40 * S, 30 * S
    body = [x0, y0, x0 + bw * S, y0 + bh * S]
    tail_pts = [(x0 + 150 * S, y0 + bh * S - 4), (x0 + 250 * S, y0 + bh * S - 4), (x0 + 128 * S, y0 + (bh + tail) * S)]
    for dr, fill in ((ds, 255), (d, tuple(int(v * 255) for v in PAL["cream"]) + (255,))):
        o = 10 * S if dr is ds else 0
        dr.rounded_rectangle([body[0], body[1] + o, body[2], body[3] + o], radius=64 * S, fill=fill)
        dr.polygon([(x, y + o) for x, y in tail_pts], fill=fill)
    chip, f = tuple(int(v * 255) for v in PAL["cream"] * 0.9) + (255,), font(58 * S)
    for k, opt in enumerate(EP["bubble_options"]):
        cx0 = x0 + (24 + k * 432) * S
        d.rounded_rectangle([cx0, y0 + 30 * S, cx0 + 420 * S, y0 + (bh - 30) * S], radius=48 * S, fill=chip)
        d.text((cx0 + 210 * S, y0 + bh / 2 * S), opt, font=f, fill=tuple(int(v * 255) for v in PAL["ink"]) + (255,), anchor="mm")
    sha = cv2.GaussianBlur(np.asarray(sh, np.float32) / 255, (0, 0), 16 * S) * 0.45
    fg = np.asarray(im, np.float32) / 255; a = fg[..., 3]
    out = np.dstack([fg[..., :3] * a[..., None], a + sha * (1 - a)])
    return cv2.resize(out, (w // S, h // S), interpolation=cv2.INTER_AREA)


def blit(out, spr, cx, cy, scale=1.0, alpha=1.0):
    """premultiplied sprite, subpixel centre and scale"""
    if alpha <= 0 or scale <= 0: return
    h, w = spr.shape[:2]; bw, bh = int(w * scale) + 4, int(h * scale) + 4
    x0, y0 = int(cx - bw / 2), int(cy - bh / 2)
    M = np.float32([[scale, 0, cx - x0 - w * scale / 2], [0, scale, cy - y0 - h * scale / 2]])
    s = cv2.warpAffine(spr, M, (bw, bh), flags=cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA) * alpha
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + bw, W), min(y0 + bh, H)
    s = s[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    out[Y0:Y1, X0:X1] = out[Y0:Y1, X0:X1] * (1 - s[..., 3:]) + s[..., :3]


def word_at(sid, f):
    ws = TS[sid]["words"]
    for k in range(len(ws) - 1, -1, -1):
        if round(ws[k]["s"] * FPS) <= f:
            end = min(ws[k + 1]["s"] if k + 1 < len(ws) else 1e9, ws[k]["e"] + 0.6)
            return (ws[k], f / FPS - ws[k]["s"]) if f < round(end * FPS) else None
    return None


def bubble_state(sid, t):
    for p in SC[sid].get("post", []):
        if p["type"] != "bubble": continue
        if "pop" in p:
            u = (t - tval(sid, p["pop"])) / 0.28
            return (0.55 + 0.45 * back(u), min(max(u * 3, 0), 1)) if u >= 0 else None
        tp = t - tval(sid, p["pulse"]) if "pulse" in p else -1
        return 1 + (0.08 * math.sin(math.pi * tp / 0.45) if 0 <= tp <= 0.45 else 0), 1
    return None


@functools.lru_cache(None)
def finish_maps():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
    vig = (1 - 0.22 * r ** 2.4)[..., None].astype(np.float32)
    rng = np.random.default_rng(2026)
    grain = [cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 0.6) for _ in range(10)]
    return vig, [(g / g.std() * 0.007)[..., None].astype(np.float16) for g in grain]


# ------------------------------------------------------------------ frame(f): pure function of time
def scene_of(f): return TM["scenes"][bisect.bisect_right(F0, f) - 1]["id"]


def frame(f):
    sid = scene_of(f); t = f / FPS; c = Ctx(sid, t); cv = c.lit
    for p in c.sc.get("fx", []):
        cv = FX[p["type"]](c, p, cv)
    M, s = view_matrix(sid, t, c.Pw, c.Ph, c.zp)
    if s > 1.2:
        cv = cv2.GaussianBlur(cv, (0, 0), 0.45 * math.sqrt(s * s - 1))
    out = cv2.warpAffine(cv, M, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    for p in c.sc.get("post", []):
        if p["type"] == "grade_red":
            k = float(ss((t - tval(sid, p["from"])) / p["dur"]))
            if k > 0:
                red = (out @ LUM)[..., None] * np.array([1.3, 0.42, 0.38], np.float32) + 0.12 * out
                out = out + k * (red - out)
    vig, grain = finish_maps(); out = np.clip(out, 0, 1) * vig
    b = bubble_state(sid, t)
    if b: blit(out, bubble_sprite(), W / 2, BUBBLE_Y, b[0], b[1])
    if c.sc.get("on_screen_text"):
        u = (t - tval(sid, c.sc["text_at"])) / 0.24 if c.sc["text_at"] != -1 else 1
        if u >= 0: blit(out, screen_sprite(c.sc["on_screen_text"]), W / 2, TEXT_Y, 0.6 + 0.4 * back(u), min(u * 3, 1))
    wa = word_at(sid, f)
    if wa: blit(out, word_sprite(wa[0]["w"]), W / 2, SUB_Y, 1 + 0.1 * max(0, 1 - wa[1] / 0.12))
    out += grain[f % 10]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ segments, join, mux
def seg_path(sid): return os.path.join(BUILD, "seg_%02d.mp4" % sid)


def log(msg):
    with open(os.path.join(BUILD, "progress.log"), "a") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


def render_segment(sid):
    ts, path = TS[sid], seg_path(sid)
    if os.path.exists(path): return sid
    tmp = path[:-4] + ".part.mp4"; t0 = time.time()
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", tmp], stdin=subprocess.PIPE)
    for f in range(ts["f0"], ts["f1"]):
        p.stdin.write(frame(f).tobytes())
    p.stdin.close()
    if p.wait(): raise RuntimeError(f"ffmpeg failed on scene {sid}")
    os.replace(tmp, path); log(f"scene {sid:2d}: {ts['f1'] - ts['f0']} frames in {time.time() - t0:.0f}s")
    return sid


def render(ids):
    os.makedirs(BUILD, exist_ok=True)
    ids = sorted(ids, key=lambda i: -(TS[i]["f1"] - TS[i]["f0"]) * zp_of(i) ** 2)
    with Pool(os.cpu_count(), maxtasksperchild=1) as pool:
        for sid in pool.imap_unordered(render_segment, ids):
            print("done", sid, flush=True)
    lst = os.path.join(BUILD, "segments.txt")
    open(lst, "w").write("".join(f"file '{seg_path(s['id'])}'\n" for s in TM["scenes"]))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", os.path.join(BUILD, "video.mp4")], check=True)


def mux(out):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(BUILD, "video.mp4"), "-i", os.path.join(BUILD, "mix.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True)


def keys(outdir, ts):
    os.makedirs(outdir, exist_ok=True)
    for t in ts:
        f = min(int(round(t * FPS)), NF - 1)
        Image.fromarray(frame(f)).save(os.path.join(outdir, "k%04d_s%02d.png" % (f, scene_of(f))))


def key_times():
    ts = [0.0] + [(s["start"] + s["end"]) / 2 for s in TM["scenes"]]
    ts += [tval(i, w) for i, w in ((27, "w:Siz"), (28, "w:Izohda"), (29, "w:Davomi"))]
    return sorted(ts)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "keys":
        keys(sys.argv[2], [float(x) for x in sys.argv[3:]] or key_times())
    elif cmd == "render":
        render([int(x) for x in sys.argv[2:]] or list(TS))
    elif cmd == "rerender":  # drop changed segments, render them, re-join
        for x in sys.argv[2:]:
            if os.path.exists(seg_path(int(x))): os.remove(seg_path(int(x)))
        render(list(TS))
    elif cmd == "mux":
        mux(sys.argv[2])
