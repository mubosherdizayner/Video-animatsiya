#!/usr/bin/env python3
"""2027 yil: data-driven renderer. Scenes/text from spec.json, word times from timing.json.
make.py check | frames T.. | render [ids] | audio VOICE | mux"""
import json, os, sys, math, subprocess, wave
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT = os.environ.get("OUT", os.path.join(ROOT, "build")); os.makedirs(OUT, exist_ok=True)
SPEC = json.load(open(f"{HERE}/spec.json")); TIM = json.load(open(f"{HERE}/timing.json"))
W, H, FPS, NF = 1080, 1920, 30, TIM["frames"]
SW, SH = 1080, 1935                                   # frame images 768x1376 scaled to cover 1080 wide
FONT = f"{HERE}/Nunito-900.ttf"
SCN = {s["id"]: s for s in SPEC["scenes"]}
START = {int(k): v for k, v in TIM["scene_start"].items()}
IDS = sorted(SCN)
def frange(i): return START[i], (START[i + 1] if i + 1 in START else NF)
@lru_cache(None)
def hexc(h): return np.array([int(h[k:k + 2], 16) for k in (1, 3, 5)], np.float32) / 255
CREAM, INK, ACC = "#F4EDDF", "#1F292C", "#E1742F"
SUB_Y, TXT_Y = 1450, 330

def wt(sid, word, off=0.0):
    for w in TIM["words"]:
        if w["scene"] == sid and w["text"].strip("«».,?!").lower() == word: return w["t"] + off
    raise KeyError(word)

# ---- per-shot data (anchors in frame-image coords 0..1, read off the pictures) ----
SNOW_DAY, SNOW_NIGHT = "#F5F5F1", "#D6DEE8"
STREAK = [(.634, .481), (.69, .455), (.664, .434), (.605, .415), (.527, .404), (.449, .393), (.407, .375), (.43, .361),
          (.495, .351), (.56, .344), (.605, .331), (.625, .31), (.605, .291), (.56, .283), (.521, .278), (.498, .268)]
SUN1 = dict(k="glow", at=(.62, .34), r=.34, col="#F2A55C", a=[(0, .4), (1, .44)], pulse=(.12, 1.2))
SHOT = {
 1: dict(cam=[(0, .5, .5, 1.0), (1, .5, .47, 1.06)], ease="lin", snow=dict(wind=240, fall=120),
         fx=[dict(SUN1, drift=(0, .012)), dict(k="glow", at=(.62, .34), r=.16, col="#F6C98A", a=[(0, .22)], pulse=(.1, 1.2)),
             dict(k="parts", seg=[(.42, .455), (.98, .5)], n=70, vel=(300, -30), spread=(90, 40), life=1.3, size=(.9, 2.1), a=.75),
             dict(k="parts", seg=[(.715, .676), (.73, .676)], n=26, vel=(70, -230), spread=(90, 80), grav=700, life=.55, size=(1.1, 2.5), a=.9)]),
 2: dict(cam=[(0, .5, .5, 1.0), (1, .535, .46, 1.08)], snow=dict(wind=170, fall=110, d=.8),
         fx=[SUN1, dict(k="puff", at=(.387, .515), vel=(70, -22), period=1.1, off=.12, life=1.1, r=(9, 44), a=.55),
             dict(k="over", col="#1F2A3A", a=[(0, 0), (1, .15)], grad=(1.0, .65))]),
 3: dict(cam=[(0, .5, .47, 1.06), (1, .5, .5, 1.0)], snow=dict(wind=70, fall=70, d=.7, sp=.75),
         fx=[dict(k="glow", at=(.62, .41), r=.3, col="#F2A55C", a=[(0, .3), (1, .14)], pulse=(.06, .8)),
             dict(k="mul", col=(.86, .92, 1.03), a=[(0, 0), (1, 1)]), dict(k="over", col="#1F2A3A", a=[(0, 0), (1, .08)], grad=(1, 1))]),
 4: dict(cam=[(0, .465, .5, 1.08), (1, .535, .48, 1.08)], snow=dict(wind=40, fall=90, d=.6),
         fx=[dict(k="mul", col=(1.07, 1.0, .87), a=[(0, 1)]), dict(k="over", col="#F2A55C", a=[(0, .07)], grad=(1, .6)),
             dict(k="grain", amp=.022, flick=.012)]),
 5: dict(cam=[(0, .5, .5, 1.0), (1, .54, .48, 1.06)], snow=dict(wind=30, fall=55, d=.55, col=SNOW_NIGHT, sp=.7),
         fx=[dict(k="stars", box=(.02, .02, .98, .36), n=46),
             dict(k="glow", at=(.86, .43), r=.3, asp=(1.8, .7), col="#E7A05C", a=[(0, .25), (1, .62)], pulse=(.05, .6))],
         tx=dict(at=(.74, .355), size=190, mode="fade", t="ikki", dur=.9, glow="#E7A05C")),
 6: dict(cam=[(0, .5, .5, 1.0), (1, .535, .47, 1.08)], snow=dict(wind=60, fall=60, d=.7, swirl=70, col=SNOW_NIGHT),
         fx=[dict(k="glow", at=(.84, .43), r=.3, grow=[(0, 1), (1, 1.55)], asp=(1.8, .7), col="#E7A05C", a=[(0, .45), (1, .78)])]),
 7: dict(cam=[(0, .5, .5, 1.0), (1, .48, .515, 1.05)], snow=dict(wind=25, fall=50, d=.6, col=SNOW_NIGHT, light=(.34, .51)),
         fx=[dict(k="glow", at=(.34, .51), r=.3, col="#E7A05C", a=[(0, .24)], pulse=(.3, .45)),
             dict(k="glow", at=(.34, .51), r=.12, col="#F6C98A", a=[(0, .5)], pulse=(.3, .45), grow=[(0, 1)], breathe=.18)],
         tx=dict(x=250, size=84, maxw=420)),
 8: dict(cam=[(0, .5, .548, 1.1), (1, .5, .452, 1.1)], ease="io", snow=dict(wind=50, fall=80, d=.6),
         fx=[dict(k="path", pts=STREAK, n=80, speed=.6, size=(1.6, 3.8), col="#FFD98F"),
             dict(k="sparkle", box=(0, .56, 1, .95), n=40),
             dict(k="glow", at=(.502, .268), r=.09, col="#FFE9B8", a=[(0, 0), (.6, .05), (.86, .9), (1, .6)]),
             dict(k="sparkle", box=(.498, .266, .5, .27), n=1, size=(26, 26), a=[(0, 0), (.62, 0), (.86, 1), (1, .7)])]),
 9: dict(cam=[(0, .5, .5, 1.0), (1, .5, .47, 1.06)], snow=dict(wind=40, fall=85, d=.6),
         fx=[dict(k="glow", at=(.98, .3), r=.3, col="#F6C98A", a=[(0, .25)], pulse=(.1, .5))],
         tx=dict(mode="bounce", t="deding-a", dur=.45)),
 10: dict(cam=[(0, .535, .5, 1.08), (1, .465, .5, 1.08)], snow=dict(wind=30, fall=85, d=.6),
          fx=[dict(k="puff", at=(.725, .213), vel=(16, -40), period=.32, life=2.6, r=(5, 24), a=.3, pre=1, sway=10),
              dict(k="puff", at=(.352, .3), vel=(12, -34), period=.4, life=2.2, r=(4, 18), a=.24, pre=1, sway=8),
              dict(k="puff", at=(.158, .483), vel=(48, -12), period=1.3, off=.2, life=1.0, r=(8, 34), a=.5),
              dict(k="puff", at=(.447, .462), vel=(48, -10), period=1.5, off=.85, life=1.0, r=(8, 34), a=.5)]),
 11: dict(cam=[(0, .5, .5, 1.0), ("hayron", .52, .485, 1.035), ("hayron+0.3", .72, .38, 1.12, "out3"), (1, .72, .38, 1.15, "io")],
          snow=dict(wind=30, fall=85, d=.55), icon=dict(k="qmark", t="hayron", at=(.8, .19)), tx=dict(y=250, size=74, maxw=900)),
 12: dict(cam=[(0, .5, .54, 1.08), (1, .5, .46, 1.08)], snow=dict(wind=35, fall=85, d=.6),
          icon=dict(k="plane", t="tashla", at=(.505, .472), dur=1.25, ctrl=(820, 560), end=(1250, 330))),
 13: dict(cam=[(0, .5, .5, 1.0), (1, .47, .465, 1.07)], snow=dict(wind=30, fall=75, d=.5),
          fx=[dict(k="glow", at=(.5, .36), r=.3, col="#F6C98A", a=[(0, .25)], pulse=(.08, .7)),
              dict(k="sparkle", box=(.36, .40, .66, .56), n=34)],
          icon=dict(k="repost", t="repost", at=(.46, .215)), tx=dict(y=250)),
 14: dict(cam=[(0, .5, .46, 1.08), (1, .5, .5, 1.0)], snow=dict(wind=60, fall=90, d=.7, sp=.9), sub_y=1290,
          fx=[dict(k="glow", at=(.5, .4), r=.32, col="#F6C98A", a=[(0, .3), (1, .56)], pulse=(.06, .7)),
              dict(k="sparkle", box=(0, .45, 1, .98), n=50)]),
}

# ---- helpers ----
def lerpk(keys, u):
    if len(keys) == 1: return keys[0][1]
    xs, ys = zip(*keys); return float(np.interp(u, xs, ys))
def ease(x, kind="mix"):
    x = min(max(x, 0.0), 1.0); io = .5 - .5 * math.cos(math.pi * x)
    return {"lin": x, "io": io, "out3": 1 - (1 - x) ** 3}.get(kind, .6 * x + .4 * io)
def h01(*a):
    v = sum(np.asarray(x, np.float64) * k for x, k in zip(a, (12.9898, 78.233, 37.719, 4.581)))
    return np.modf(np.abs(np.sin(v) * 43758.5453))[0]
def back(x, s=1.7): x = min(max(x, 0.0), 1.0); return 1 + (s + 1) * (x - 1) ** 3 + s * (x - 1) ** 2

@lru_cache(None)
def src(sid): return Image.open(f"{ROOT}/frames/{SCN[sid]['image']}.jpg").convert("RGB").resize((SW, SH), Image.LANCZOS)
@lru_cache(None)
def vignette():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); r = np.sqrt(((x - W / 2) / (W * .62)) ** 2 + ((y - H / 2) / (H * .62)) ** 2)
    return (1 - .16 * np.clip((r - .55) / .6, 0, 1) ** 2)[..., None]
@lru_cache(None)
def vgrad(g0, g1): return np.linspace(g0, g1, H, dtype=np.float32)[:, None, None]
@lru_cache(None)
def grain():
    g = gaussian_filter(np.random.default_rng(4).standard_normal((H + 80, W + 80)).astype(np.float32), .8); return g / g.std()
@lru_cache(None)
def dither(): return (np.random.default_rng(5).random((H + 16, W + 16, 1), np.float32) - .5) / 255

class Ctx:
    def __init__(s, n):
        s.n, s.t = n, n / FPS
        s.sid = max(i for i in IDS if START[i] <= n); a, b = frange(s.sid)
        s.t0, s.t1, s.sh = a / FPS, b / FPS, SHOT[s.sid]; s.u = (s.t - s.t0) / (s.t1 - s.t0)
        s.cx, s.cy, s.z = s.cam(s.t)
    def T(s, spec):
        if isinstance(spec, (int, float)): return s.t0 + spec * (s.t1 - s.t0)
        w, _, off = spec.partition("+"); return wt(s.sid, w, float(off or 0))
    def cam(s, t):
        ks = [(s.T(k[0]),) + tuple(k[1:]) for k in s.sh["cam"]]
        if t <= ks[0][0]: v = ks[0][1:4]
        elif t >= ks[-1][0]: v = ks[-1][1:4]
        else:
            i = max(j for j in range(len(ks)) if ks[j][0] <= t); a, b = ks[i], ks[i + 1]
            e = ease((t - a[0]) / (b[0] - a[0]), b[4] if len(b) > 4 else s.sh.get("ease", "mix")); v = [p + (q - p) * e for p, q in zip(a[1:4], b[1:4])]
        cx, cy, z = v; hx, hy = W / (2 * z) / SW, H / (2 * z) / SH
        return min(max(cx, hx), 1 - hx), min(max(cy, hy), 1 - hy), z
    def scr(s, px, py): return (np.asarray(px) - s.cx) * SW * s.z + W / 2, (np.asarray(py) - s.cy) * SH * s.z + H / 2
    def base(s):
        z = s.z; m = (1 / z, 0, s.cx * SW - W / (2 * z), 0, 1 / z, s.cy * SH - H / (2 * z))
        return np.asarray(src(s.sid).transform((W, H), Image.AFFINE, m, resample=Image.BICUBIC), np.float32) / 255

def dot(f, x, y, r, a, col, mode=0, shape="disc"):
    R = (r * 2.2 if shape == "star" else r) + 1.5
    x0, x1, y0, y1 = max(int(x - R), 0), min(int(x + R) + 2, W), max(int(y - R), 0), min(int(y + R) + 2, H)
    if x0 >= x1 or y0 >= y1 or a <= 0: return
    dx = (np.arange(x0, x1, dtype=np.float32) + .5 - x)[None, :]; dy = (np.arange(y0, y1, dtype=np.float32) + .5 - y)[:, None]
    if shape == "star":
        k = np.exp(-np.abs(dx) / .9 - np.abs(dy) / (r * .35)) + np.exp(-np.abs(dy) / .9 - np.abs(dx) / (r * .35)) + np.exp(-(dx * dx + dy * dy) / (r * .18) ** 2)
        k = np.minimum(k, 1)
    elif shape == "gauss": k = np.exp(-(dx * dx + dy * dy) / (2 * (r * .45) ** 2))
    else: k = np.clip(1 - (dx * dx + dy * dy) / (r * r), 0, 1) ** 1.5
    k = (k * a)[..., None]; sub = f[y0:y1, x0:x1]
    if mode: sub[:] = 1 - (1 - sub) * (1 - k * col)
    else: sub += (col - sub) * k

def glow(f, x, y, rx, ry, a, col):
    x0, x1, y0, y1 = max(int(x - 2.4 * rx), 0), min(int(x + 2.4 * rx) + 1, W), max(int(y - 2.4 * ry), 0), min(int(y + 2.4 * ry) + 1, H)
    if x0 >= x1 or y0 >= y1: return
    gx = np.exp(-.5 * ((np.arange(x0, x1, dtype=np.float32) + .5 - x) / (rx * .55)) ** 2)
    gy = np.exp(-.5 * ((np.arange(y0, y1, dtype=np.float32) + .5 - y) / (ry * .55)) ** 2)
    sub = f[y0:y1, x0:x1]; sub[:] = 1 - (1 - sub) * (1 - (a * gy[:, None] * gx[None, :])[..., None] * hexc(col))

# ---- effects ----
def fx_glow(c, e):
    a = lerpk(e["a"], c.u); p = e.get("pulse")
    if p: a *= 1 + p[0] * math.sin(2 * math.pi * p[1] * (c.t - c.t0))
    r = e["r"] * W * c.z * lerpk(e.get("grow", [(0, 1)]), c.u) * (1 + e.get("breathe", 0) * math.sin(2 * math.pi * .45 * (c.t - c.t0)))
    dx, dy = e.get("drift", (0, 0)); x, y = c.scr(e["at"][0] + dx * c.u, e["at"][1] + dy * c.u); ax, ay = e.get("asp", (1, 1))
    glow(c.f, x, y, r * ax, r * ay, a, e["col"])
def fx_over(c, e): a = lerpk(e["a"], c.u) * vgrad(*e["grad"]); c.f[:] = c.f * (1 - a) + hexc(e["col"]) * a
def fx_mul(c, e): c.f *= 1 + lerpk(e["a"], c.u) * (np.array(e["col"], np.float32) - 1)
def fx_grain(c, e):
    o = h01(c.n, 3.0); ox, oy = int(o * 79), int(h01(c.n, 9.0) * 79)
    c.f += grain()[oy:oy + H, ox:ox + W, None] * e["amp"]; c.f *= 1 + e["flick"] * (h01(c.n, 1.0) - .5) * 2
def fx_parts(c, e):
    n, L = e["n"], e["life"]; i = np.arange(n); tt = c.t - c.t0 + h01(i, 1) * L; cyc = np.floor(tt / L); age = tt - cyc * L
    r1, r2, r3, r4 = (h01(i, cyc, k) for k in (1, 2, 3, 4))
    (ax, ay), (bx, by) = e["seg"]; sx, sy = c.scr(ax + (bx - ax) * r1, ay + (by - ay) * r1)
    vx = e["vel"][0] + (r2 - .5) * 2 * e["spread"][0]; vy = e["vel"][1] + (r3 - .5) * 2 * e["spread"][1]
    x = sx + vx * age * c.z; y = sy + (vy * age + .5 * e.get("grav", 0) * age * age) * c.z
    al = e["a"] * np.sin(np.pi * age / L) ** .7; r = e["size"][0] + (e["size"][1] - e["size"][0]) * r4
    for k in range(n): dot(c.f, x[k], y[k], r[k] * c.z, al[k], hexc(SNOW_DAY))
def fx_puff(c, e):
    per, L, (r0, r1) = e["period"], e["life"], e["r"]; base = c.t0 + e.get("off", 0); x0, y0 = c.scr(*e["at"])
    for k in range(math.floor((c.t - base) / per) - math.ceil(L / per), math.floor((c.t - base) / per) + 1):
        tk = base + k * per; age = c.t - tk
        if not (0 <= age < L) or (tk < c.t0 and not e.get("pre")): continue
        q = age / L; env = (1 - math.exp(-age / .12)) * (1 - q) ** 1.4; sw = e.get("sway", 0) * math.sin(age * 2.2 + k)
        for j in range(3):
            jx, jy = (h01(k, j, 1) - .5) * r1 * .8 * q, (h01(k, j, 2) - .5) * r1 * .5 * q
            dot(c.f, x0 + (e["vel"][0] * age + sw + jx) * c.z, y0 + (e["vel"][1] * age + jy) * c.z,
                (r0 + (r1 - r0) * q ** .6) * c.z * (1 - .2 * j), e["a"] * env * .55, hexc("#F3F5F5"), shape="gauss")
def fx_stars(c, e):
    x0, y0, x1, y1 = e["box"]; i = np.arange(e["n"]); px, py = x0 + (x1 - x0) * h01(i, 11), y0 + (y1 - y0) * h01(i, 12)
    x, y = c.scr(px, py); tw = .35 + .65 * np.sin(2 * np.pi * (.4 + .9 * h01(i, 13)) * c.t + 6.3 * h01(i, 14)) ** 2
    for k in i: dot(c.f, x[k], y[k], (1.4 + 1.6 * h01(k, 15)) * c.z, .9 * tw[k], hexc("#F4EDDF"), 1, "gauss")
def fx_sparkle(c, e):
    x0, y0, x1, y1 = e["box"]; i = np.arange(e["n"]); x, y = c.scr(x0 + (x1 - x0) * h01(i, 21), y0 + (y1 - y0) * h01(i, 22))
    if "a" in e: g = np.full(e["n"], lerpk(e["a"], c.u))
    else: g = np.maximum(0, np.sin(2 * np.pi * ((.5 + .7 * h01(i, 23)) * c.t + h01(i, 24)))) ** 10
    s0, s1 = e.get("size", (5, 12))
    for k in i: dot(c.f, x[k], y[k], (s0 + (s1 - s0) * h01(k, 25)) * c.z, g[k], hexc("#FFF8EC"), 1, "star")
def fx_path(c, e):
    pts = np.array(e["pts"]); seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; seg /= seg[-1]
    i = np.arange(e["n"]); s = np.modf(h01(i, 31) + e["speed"] * (c.t - c.t0))[0]; reveal = 1.15 * ease(c.u, "io")
    px, py = np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1]); x, y = c.scr(px, py)
    j = 5 * c.z * np.sin(9 * s + 6.3 * h01(i, 32)); al = np.clip((reveal - s) / .12, 0, 1) * (.55 + .45 * np.sin(np.pi * s) ** .5)
    r = e["size"][0] + (e["size"][1] - e["size"][0]) * h01(i, 33)
    for k in i: dot(c.f, x[k] + j[k], y[k] - j[k] * .5, r[k] * c.z, al[k], hexc(e["col"]), 1, "gauss")
FX = dict(glow=fx_glow, over=fx_over, mul=fx_mul, grain=fx_grain, parts=fx_parts, puff=fx_puff, stars=fx_stars, sparkle=fx_sparkle, path=fx_path)

LAYERS = [(170, (1.0, 1.7), .55, .5, .85), (80, (2.0, 3.0), .8, .62, 1.0), (22, (3.4, 4.8), 1.15, .5, 1.25)]
def snow(c, p):
    col = hexc(p.get("col", SNOW_DAY)); lt = p.get("light"); sp = p.get("sp", 1.0); dt = c.t - c.t0
    zx, zy, z0 = c.cam(c.t0)
    for li, (n, (ra, rb), v, al, par) in enumerate(LAYERS):
        n = int(n * p.get("d", 1)); i = np.arange(n); m = 120
        x = h01(i, li, 41) * (W + 2 * m) + p["wind"] * v * sp * dt + p.get("swirl", 0) * np.sin(1.3 * dt + 6.3 * h01(i, li, 42)) * v
        y = h01(i, li, 43) * (H + 2 * m) + p["fall"] * v * sp * (.8 + .4 * h01(i, li, 44)) * dt + p.get("swirl", 0) * .4 * np.cos(1.1 * dt + 6.3 * h01(i, li, 45)) * v
        x -= (c.cx - zx) * SW * c.z * par; y -= (c.cy - zy) * SH * c.z * par
        x = np.mod(x, W + 2 * m) - m; y = np.mod(y, H + 2 * m) - m
        x = W / 2 + (x - W / 2) * (c.z / z0) ** par; y = H / 2 + (y - H / 2) * (c.z / z0) ** par
        r = ra + (rb - ra) * h01(i, li, 46); a = al * (.7 + .3 * h01(i, li, 47)) * p.get("a", 1)
        cols = np.repeat(col[None], n, 0)
        if lt:
            lx, ly = c.scr(*lt); wgt = np.exp(-((x - lx) ** 2 + (y - ly) ** 2) / (2 * (260 * c.z) ** 2))[:, None]
            cols = cols * (1 - wgt) + hexc("#F6C98A") * wgt; a = a * (1 + 1.2 * wgt[:, 0])
        for k in range(n): dot(c.f, x[k], y[k], r[k], a[k], cols[k])

# ---- sprites: text, subtitles, icons (built once, moved with subpixel affine) ----
def over(top, bot):
    (pt, at), (pb, ab) = top, bot; return pt + pb * (1 - at[..., None]), at + ab * (1 - at)
APOS = "ʻʼ"
def runs(s):
    out, cur = [], ""
    for ch in s:
        if ch in APOS: out += [(cur, 0), (ch, 1)] if cur else [(ch, 1)]; cur = ""
        else: cur += ch
    return out + [(cur, 0)] if cur else out
def tw(s, font): return sum(font.size * .3 if ap else font.getlength(r) for r, ap in runs(s))
def draw_line(d, cx, cy, s, font, **kw):
    x = cx - tw(s, font) / 2
    for r, ap in runs(s):
        d.text((x - font.size * .1 * ap, cy), r, font=font, anchor="lm", **kw); x += font.size * .3 if ap else font.getlength(r)
def to_spr(p, a): q = (np.dstack([p, a]).clip(0, 1) * 255).round().astype(np.uint8); return Image.frombytes("RGBa", (q.shape[1], q.shape[0]), q.tobytes())
def layer(mask, col, alpha=1.0): a = mask * alpha; return hexc(col) * a[..., None], a
def blur(mask, r): return gaussian_filter(mask, r)

@lru_cache(None)
def text_spr(s, size=84, maxw=940, fill=CREAM, glowc=None, stroke=0):
    font = ImageFont.truetype(FONT, size); lines, cur = [], ""
    for w in s.split():
        if cur and tw(cur + " " + w, font) > maxw: lines.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    lines.append(cur); lh = int(size * 1.12); tw_ = int(max(tw(l, font) for l in lines)); pad = int(size * (1.4 if glowc else .5)) + stroke
    im = Image.new("L", (tw_ + 2 * pad, lh * len(lines) + 2 * pad)); d = ImageDraw.Draw(im)
    for k, l in enumerate(lines): draw_line(d, im.width / 2, pad + lh * (k + .5), l, font, fill=255, stroke_width=stroke, stroke_fill=255)
    m = np.asarray(im, np.float32) / 255; core = m
    if stroke:
        im2 = Image.new("L", im.size); d2 = ImageDraw.Draw(im2)
        for k, l in enumerate(lines): draw_line(d2, im.width / 2, pad + lh * (k + .5), l, font, fill=255)
        core = np.asarray(im2, np.float32) / 255
    sh = np.roll(blur(m, size * .12), int(size * .06), 0)
    acc = over(layer(sh, INK, .75), layer(blur(m, size * .3), INK, .35)); acc = over(layer(blur(m, 2.2), INK, .55), acc)
    if glowc: acc = over(acc, layer(blur(m, size * .4), glowc, .9))
    if stroke: acc = over(layer(m, CREAM), acc)
    return to_spr(*over(layer(core, fill), acc))

@lru_cache(None)
def sub_spr(word, key):
    size = 92; font = ImageFont.truetype(FONT, size)
    while tw(word, font) > 900: size -= 4; font = ImageFont.truetype(FONT, size)
    w_, ph = tw(word, font), int(size * 1.5); pw = int(w_ + size * .9); pad = 24; S = 4
    big = Image.new("L", ((pw + 2 * pad) * S, (ph + 2 * pad) * S)); ImageDraw.Draw(big).rounded_rectangle(
        (pad * S, pad * S, (pad + pw) * S, (pad + ph) * S), radius=ph * S // 2, fill=255)
    pill = np.asarray(big.resize((pw + 2 * pad, ph + 2 * pad), Image.LANCZOS), np.float32) / 255
    tm = Image.new("L", (pw + 2 * pad, ph + 2 * pad)); draw_line(ImageDraw.Draw(tm), tm.width / 2, tm.height / 2 + size * .04, word, font, fill=255)
    acc = over(layer(pill, CREAM, .85), layer(np.roll(blur(pill, 8), 6, 0), INK, .28))
    return to_spr(*over(layer(np.asarray(tm, np.float32) / 255, ACC if key else INK), acc))

@lru_cache(None)
def icon_spr(kind):
    if kind == "qmark": return text_spr("?!", 170, fill=ACC, stroke=9)
    S, n = 4, 230; im = Image.new("RGBA", (n * S, n * S)); d = ImageDraw.Draw(im); c = n * S / 2
    if kind == "plane":
        P = lambda pts: [(c + x * 80 * S, c + y * 80 * S) for x, y in pts]
        d.polygon(P([(1, 0), (-.85, -.55), (-.3, .02)]), fill=ACC); d.polygon(P([(1, 0), (-.3, .02), (-.5, .48)]), fill="#B95A24")
        d.polygon(P([(1, 0), (-.3, .02), (-.12, .2)]), fill="#9A4A1E")
    else:
        R, th = 72 * S, 22 * S
        for a0, a1 in ((200, 318), (20, 138)):
            d.arc((c - R, c - R, c + R, c + R), a0, a1, fill=ACC, width=th)
            t = math.radians(a1); bx, by = c + (R - th / 2) * math.cos(t), c + (R - th / 2) * math.sin(t)
            tx, ty, nx, ny = -math.sin(t), math.cos(t), math.cos(t), math.sin(t); L, w = 34 * S, 30 * S
            d.polygon([(bx + tx * L, by + ty * L), (bx + nx * w, by + ny * w), (bx - nx * w, by - ny * w)], fill=ACC)
    m = np.asarray(im.resize((n, n), Image.LANCZOS), np.float32) / 255; a = m[..., 3]
    halo = layer(blur(a, 7), CREAM, .7); return to_spr(*over((m[..., :3] * a[..., None], a), halo))

def blit(f, spr, x, y, s=1.0, ang=0.0, a=1.0):
    w, h = spr.size; co, si = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    ex, ey = abs(w * s / 2 * co) + abs(h * s / 2 * si), abs(w * s / 2 * si) + abs(h * s / 2 * co)
    x0, y0, x1, y1 = max(int(x - ex) - 2, 0), max(int(y - ey) - 2, 0), min(int(x + ex) + 3, W), min(int(y + ey) + 3, H)
    if x0 >= x1 or y0 >= y1 or s <= 0 or a <= 0: return
    A, B, D, E = co / s, si / s, -si / s, co / s; ox, oy = x0 - x, y0 - y
    p = np.asarray(spr.transform((x1 - x0, y1 - y0), Image.AFFINE, (A, B, A * ox + B * oy + w / 2, D, E, D * ox + E * oy + h / 2),
                                 resample=Image.BICUBIC), np.float32) / 255
    sub = f[y0:y1, x0:x1]; sub[:] = sub * (1 - p[..., 3:] * a) + p[..., :3] * a

def overlay_text(c):
    txt = SCN[c.sid].get("on_screen_text")
    if not txt: return
    o = c.sh.get("tx", {}); txt = txt.replace("'", "ʻ"); spr = text_spr(txt, o.get("size", 84), o.get("maxw", 940), glowc=o.get("glow"))
    t0 = c.T(o["t"]) if "t" in o else c.t0
    prev = c.sid - 1
    if "t" not in o and prev in SCN and SCN[prev].get("on_screen_text") == SCN[c.sid]["on_screen_text"]: t0 = START[prev] / FPS
    if c.n == 0 or (t0 == 0 and "t" not in o): t0 = -1
    x = c.t - t0; mode = o.get("mode", "pop")
    if x < 0: return
    if mode == "fade": s, a = .96 + .04 * ease(x / o["dur"]), ease(x / o["dur"], "io")
    elif mode == "bounce": q = min(x / o["dur"], 1); s, a = 1 - math.exp(-5 * q) * math.cos(2.5 * math.pi * q) * .6, min(1, q * 6)
    else: s, a = .7 + .3 * back(x / .15), min(1, x / .07)
    px, py = (c.scr(*o["at"]) if "at" in o else (o.get("x", W / 2), o.get("y", TXT_Y)))
    blit(c.f, spr, float(px), float(py), s, 0, a)

def icons(c):
    o = c.sh.get("icon")
    if not o: return
    t0 = c.T(o["t"]); x = c.t - t0; spr = icon_spr(o["k"]); hx, hy = c.scr(*o["at"])
    if o["k"] == "plane":
        if x < 0: blit(c.f, spr, float(hx) + 10, float(hy) - 18 + 3 * math.sin(6 * c.t), .62, -28, min(1, (c.t - c.t0) / .12)); return
        def pos(q):
            q = ease(q, "io") * .25 + q * .75; p0 = np.array([float(hx) + 10, float(hy) - 18]); p1, p2 = np.array(o["ctrl"]), np.array(o["end"])
            return (1 - q) ** 2 * p0 + 2 * (1 - q) * q * p1 + q * q * p2
        q = x / o["dur"]
        if q > 1: return
        for k in range(1, 9):
            if q - k * .03 > 0: px, py = pos(q - k * .03); dot(c.f, px, py, 4 - .3 * k, .55 * (1 - k / 9), hexc(CREAM), 0, "gauss")
        (px, py), (qx, qy) = pos(q), pos(min(q + .01, 1.01)); ang = math.degrees(math.atan2(qy - py, qx - px))
        blit(c.f, spr, px, py, .62 + .43 * ease(q * 1.6), ang); return
    if x < 0: return
    s = back(x / .25) if x < .25 else 1.0; ang, bob = 0.0, 0.0
    if o["k"] == "repost": ang = 360 * ease(x / .9, "io")
    else: ang, bob = 6 * math.sin(4 * x) * math.exp(-x), 6 * math.sin(3 * x)
    blit(c.f, spr, float(hx), float(hy) + bob, max(s, .01) * c.z, ang)

def subtitle(c):
    for w in TIM["words"]:
        if w["f"] <= c.n < w["f_end"]:
            k = c.n - w["f"]; blit(c.f, sub_spr(w["show"], w["key"]), W / 2, c.sh.get("sub_y", SUB_Y), (.9, .97)[k] if k < 2 else 1.0)

def frame(n):
    c = Ctx(n); c.f = c.base()
    for e in c.sh.get("fx", []): FX[e["k"]](c, e)
    snow(c, c.sh["snow"]); c.f *= vignette(); icons(c); overlay_text(c); subtitle(c)
    o = n % 16; return ((np.clip(c.f + dither()[o:o + H, o:o + W], 0, 1) * 255 + .5).astype(np.uint8))

# ---- segments / encode ----
def seg_path(i): return f"{OUT}/seg_{i:02d}.mp4"
def render_seg(i):
    a, b = frange(i); part = seg_path(i) + ".part.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", part], stdin=subprocess.PIPE)
    for n in range(a, b):
        p.stdin.write(frame(n).tobytes())
        if (n - a) % 15 == 0: open(f"{OUT}/progress.log", "a").write(f"scene {i} frame {n - a + 1}/{b - a}\n")
    p.stdin.close(); p.wait(); os.replace(part, seg_path(i)); open(f"{OUT}/progress.log", "a").write(f"scene {i} done\n"); return i

def render(ids):
    todo = ids or [i for i in IDS if not os.path.exists(seg_path(i))]
    with Pool(os.cpu_count()) as pool:
        for i in pool.imap_unordered(render_seg, sorted(todo, key=lambda i: frange(i)[0] - frange(i)[1])): print("done", i, flush=True)
    open(f"{OUT}/list.txt", "w").write("".join(f"file '{seg_path(i)}'\n" for i in IDS))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{OUT}/list.txt", "-c", "copy", f"{OUT}/video.mp4"], check=True)

def mux():
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{OUT}/video.mp4", "-i", f"{OUT}/mix.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", f"{ROOT}/2027_yil.mp4"], check=True)

def stills(times, tag="check"):
    d = f"{OUT}/{tag}"; os.makedirs(d, exist_ok=True)
    for t in times: n = min(round(t * FPS), NF - 1); Image.fromarray(frame(n)).save(f"{d}/f{n:04d}.png"); print(f"{d}/f{n:04d}.png")

# ---- audio: synthesized sfx, ducked under the voice ----
SR = 48000
def shaped(dur, fc, bw, seed):
    n = int(dur * SR); hop, N = 256, 1024; x = np.random.default_rng(seed).standard_normal(n + N)
    win = np.hanning(N); out = np.zeros(n + N); fq = np.fft.rfftfreq(N, 1 / SR) + 1
    for k in range(0, n, hop):
        X = np.fft.rfft(x[k:k + N] * win); c = fc(k / SR) if callable(fc) else fc
        out[k:k + N] += np.fft.irfft(X * np.exp(-.5 * (np.log2(fq / c) / bw) ** 2)) * win
    return out[:n] / (np.std(out[:n]) + 1e-9)
def env(n, a=1.5, b=1.0): x = np.linspace(0, 1, n); e = x ** a * (1 - x) ** b; return e / e.max()
def tone(dur, parts, tau, att=.008):
    t = np.arange(int(dur * SR)) / SR; s = sum(g * np.sin(2 * np.pi * f * t) for f, g in parts)
    return s * np.minimum(t / att, 1) * np.exp(-t / tau)
def wind(dur, seed):
    t = np.arange(int(dur * SR)) / SR
    fc = lambda s: 380 * (1 + .35 * math.sin(2 * math.pi * .13 * s) + .2 * math.sin(2 * math.pi * .31 * s + 1))
    g = .7 + .3 * np.sin(2 * np.pi * .21 * t + seed) + .15 * np.sin(2 * np.pi * .53 * t)
    return np.stack([shaped(dur, fc, 1.1, seed) * g, shaped(dur, lambda s: fc(s) * 1.08, 1.1, seed + 1) * g], 1)
def crunch(seed):
    r = np.random.default_rng(seed); n = int(.14 * SR); e = np.zeros(n); t = np.arange(n) / SR
    for g in r.random(7) * .09: e += np.exp(-np.maximum(t - g, 0) / .008) * (t >= g) * (.5 + r.random())
    return shaped(.14, 2400, 1.2, seed) * e
def clap(seed): t = np.arange(int(.06 * SR)) / SR; return shaped(.06, 1300, 1.0, seed) * np.minimum(t / .001, 1) * np.exp(-t / .012)

def audio(voice):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", voice, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.float32).astype(np.float64); N = len(v); sfx = np.zeros((N, 2))
    fr = v[:N // 960 * 960].reshape(-1, 960); rms = np.sqrt((fr ** 2).mean(1)); act = rms > rms.max() * 10 ** (-30 / 20)
    vr = np.sqrt((fr[act] ** 2).mean())
    def put(sig, t, db, fade=(0, 0)):
        sig = np.asarray(sig, float); sig = sig if sig.ndim == 2 else np.stack([sig, sig], 1)
        if fade[0]: sig[:int(fade[0] * SR)] *= np.linspace(0, 1, int(fade[0] * SR))[:, None]
        if fade[1]: sig[-int(fade[1] * SR):] *= np.linspace(1, 0, int(fade[1] * SR))[:, None]
        sig = sig / (np.sqrt((sig[np.abs(sig).max(1) > 1e-4] ** 2).mean()) + 1e-12) * vr * 10 ** (db / 20)
        i = int(t * SR); m = min(len(sig), N - i); sfx[i:i + m] += sig[:m]
    T = lambda sid: START[sid] / FPS
    w1 = wind(T(4), 11); w1[int(T(3) * SR):] *= np.linspace(1, 0, len(w1) - int(T(3) * SR))[:, None] ** 1.5; put(w1, 0, -24)
    put(tone(1.6, [(220, 1), (440, .35), (660, .12)], .6) + .6 * tone(1.6, [(55, 1)], .22, .02), 0, -18)
    for k, t in enumerate((.12, .45, .8, 1.15, 1.48, 5.35, 6.0)): put(crunch(20 + k), t, -22 if t < 2 else -24)
    put(tone(2.2, [(784, 1), (1568, .2), (2352, .05)], .9, .004) + np.r_[np.zeros(int(.11 * SR)), tone(2.09, [(1175, .7), (2350, .1)], .8, .004)], 8.0, -21)
    d7 = T(8) - T(7); t7 = np.arange(int(d7 * SR)) / SR
    put(tone(d7, [(110, 1), (165, .35), (220, .25)], 1e9, .5) * (1 + .2 * np.sin(2 * np.pi * .5 * t7)), T(7), -25, (.6, .6))
    put(shaped(1.1, lambda s: 250 * 9 ** (s / 1.1), .8, 31) * env(int(1.1 * SR), 2.2, .7), T(8), -21)
    r = np.random.default_rng(40); ap = np.zeros(int(2.5 * SR))
    for k, t in enumerate(np.sort(np.r_[np.arange(.0, 2.3, .26) + r.random(9) * .05, np.arange(.13, 2.3, .29) + r.random(8) * .05])):
        c = clap(50 + k) * (.6 + .4 * r.random()) * min(1, t / .4, (2.4 - t) / .4); i = int(t * SR); ap[i:i + len(c)] += c[:len(ap) - i]
    put(ap, wt(10, "seni") + .2, -25)
    tt = np.arange(int(.35 * SR)) / SR
    put(np.sin(2 * np.pi * np.cumsum(75 - 25 * tt / .35) / SR) * np.exp(-tt / .12) + .5 * shaped(.35, 260, 1, 60) * np.exp(-tt / .05), wt(11, "hayron", .15), -18)
    put(shaped(.55, lambda s: 1200 * 2.7 ** (s / .55), 1.0, 70) * env(int(.55 * SR), 1.2, 1.6) * (1 + .25 * np.sin(2 * np.pi * 30 * np.arange(int(.55 * SR)) / SR)), wt(12, "tashla"), -20)
    put(shaped(.35, lambda s: 800 * 3.7 ** (s / .35), .9, 80) * env(int(.35 * SR), 1.3, 1.5), wt(13, "repost"), -20)
    put(wind(NF / FPS - T(14), 90) * .8, T(14), -26, (.4, 0))
    af = 1 - .5 * np.clip(np.convolve(act.astype(float), np.ones(13) / 13, "same") * 1.6, 0, 1)
    duck = np.interp(np.arange(N), (np.arange(len(af)) + .5) * 960, af)
    sfx *= duck[:, None]; mix = v[:, None] + sfx
    n_out = round(NF / FPS * SR); mix = np.r_[mix, np.zeros((max(0, n_out - N), 2))][:n_out]
    mix *= min(1, .89 / np.abs(mix).max())
    with wave.open(f"{OUT}/mix.wav", "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype("<i2").tobytes())
    json.dump(dict(voice_rms=float(vr), sfx_rms_db=float(20 * np.log10(np.sqrt((sfx ** 2).mean()) / vr))), open(f"{OUT}/audio_levels.json", "w"))
    np.save(f"{OUT}/sfx_stem.npy", sfx.astype(np.float32))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        ts = [0.0] + [(frange(i)[0] + frange(i)[1]) / 2 / FPS for i in IDS] + [wt(11, "hayron", .4), wt(12, "tashla", .45), wt(13, "repost", .45)]
        stills(ts)
    elif cmd == "frames": stills([float(x) for x in sys.argv[2:]], "frames")
    elif cmd == "render": render([int(x) for x in sys.argv[2:]])
    elif cmd == "audio": audio(sys.argv[2])
    elif cmd == "mux": mux()
