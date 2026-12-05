# Data-driven renderer: spec.json + timing.json + FX table -> per-scene segments (libx264) -> concat
import json, os, sys, math, subprocess, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import map_coordinates, spline_filter, label, find_objects

W, H, FPS, OVER = 1080, 1920, 30, 1.06
SRC, OUT = os.environ.get("FRAMES", "frames"), os.environ.get("OUT", "out")
SC = {s["id"]: s for s in json.load(open("spec.json"))["scenes"]}
TM = json.load(open("timing.json"))
NF = round(TM["duration"] * FPS)
IDS = [s["id"] for s in TM["scenes"]]
START = {s["id"]: round(s["t0"] * FPS) for s in TM["scenes"]}
END = {k: START[IDS[n + 1]] if n + 1 < len(IDS) else NF for n, k in enumerate(IDS)}
WORDS = TM["words"]
for n, w in enumerate(WORDS): w["f"] = 0 if n == 0 else round(w["start"] * FPS)
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
YELLOW, WHITE = (242, 201, 76), (255, 255, 255)

def sm(e): e = np.clip(e, 0, 1); return e * e * (3 - 2 * e)
def bump(u, t, rise, fall): return np.where(u < t, sm(1 + (u - t) / rise), np.exp(-(u - t) / fall)) if np.ndim(u) else (sm(1 + (u - t) / rise) if u < t else math.exp(-(u - t) / fall))
def noise(u, seed, f=1.0):
    r = np.random.RandomState(seed); fr, ph = r.uniform(.6, 1.6, 4) * f, r.uniform(0, 6.3, 4)
    return sum(math.sin(2 * math.pi * a * u + b) for a, b in zip(fr, ph)) / 2.2
def wt(k, n): return (next(w for w in WORDS if w["scene"] == k and w["text"].startswith(n))["f"] - START[k]) / FPS
def dur(k): return (END[k] - START[k]) / FPS

def flicker(k, rate, depth, seed, frames=(1, 4)):
    r = np.random.RandomState(seed); n = r.poisson(rate * dur(k) + 1)
    ev = [(r.uniform(0, dur(k)), r.randint(*frames) / FPS, r.uniform(.6, 1)) for _ in range(n)]
    return lambda u: 1 - depth * max([d for t, l, d in ev if t <= u < t + l] + [0]) - .03 * (1 + noise(u, seed, 7)) / 2

# per-scene motion and effects; positions are normalised in the uploaded frame, sizes in its pixels
FX = {
 1: dict(cam=[(0, 1.04, .45, .40), ("end", 1.16, .40, .34)], flick=dict(rate=2.6, depth=.5, seed=1, frames=(2, 6)),
         glow=[dict(at=[(.347, .268), (.391, .265)], col=(255, 40, 25), sig=(2.2, 8), a=lambda u: .55 + .45 * math.sin(2 * math.pi * 1.6 * u) ** 2)],
         parts=[dict(kind="fall", at=(.53, .325), n=40, size=(.8, 2.0), col=(214, 208, 192), alpha=.85, seed=11)]),
 2: dict(cam=[(0, 1.04, .55, .52), ("end", 1.14, .58, .55)], flick=dict(rate=2.2, depth=.45, seed=2, frames=(2, 5)),
         shadow=dict(x=(1.12, .60), y=(.18, .30), h=.95, k=.5)),
 3: dict(cam=[(0, 1.0, .5, .47), ("end", 1.30, .5, .455, "io")],
         warp=[dict(kind="swing", rects=[(.433, .40, .476, .497, .433), (.582, .40, .634, .497, .634)], box=(.42, .39, .65, .51))],
         glow=[dict(at=[(.51, .405)], col=(255, 236, 200), sig=(8, 30), a=lambda u: .6 * math.exp(-u / .3))]),
 4: dict(cam=[(0, 1.04, .5, .45), ("end", 1.12, .5, .43)],
         warp=[dict(kind="magnify", centers=[(.21, .47, .17), (.80, .45, .21)], amt=.08, box=(.02, .25, 1.0, .72))]),
 5: dict(cam=[(0, 1.10, .48, .50), ("end", 1.19, .48, .515)], flick=dict(rate=6, depth=.32, seed=5),
         warp=[dict(kind="ripple", c=(.48, .47), r=(.20, .34), amp=2.6, box=(.08, .22, .92, .74))]),
 6: dict(cam=[(0, 1.08, .47, .5), ("end", 1.08, .53, .5)], shake=dict(hits=[.18, .62, 1.06], amp=9)),
 7: dict(cam=[(0, 1.22, .48, .47), ("end", 1.05, .5, .52)],
         parts=[dict(kind="drift", box=(.22, .28, .78, .9), n=90, size=(.9, 1.9), v=(0, 7), sway=4, col=(240, 230, 200), alpha=.75, seed=7)]),
 8: dict(cam=[(0, 1.15, .68, .40), ("end", 1.15, .68, .58, "io")]),
 9: dict(cam=[(0, 1.04, .45, .50), ("end", 1.20, .62, .52)], flick=dict(rate=2, depth=.35, seed=9),
         warp=[dict(kind="sway", pivot=(.30, .98), c=(.26, .52), r=(.30, .52), amp=.7, per=1.5, box=(0, .02, .62, 1.0))]),
 10: dict(cam=[(0, 1.0, .55, .42), ("w:otdi", 1.06, .57, .40), ("w:otdi+.3", 1.16, .6, .37, "out"), ("end", 1.18, .6, .37)],
          warp=[dict(kind="mblur", segs=[((.689, .273), (.475, .366)), ((.782, .27), (.475, .366))], width=.012, dirn=(.035, -.014), t="w:otdi", box=(.43, .22, .83, .41))]),
 11: dict(cam=[(0, 1.06, .55, .45), ("end", 1.16, .62, .42)],
          parts=[dict(kind="burst", at=(.60, .43), n=55, size=(1.0, 3.0), speed=(40, 170), col=(205, 200, 186), alpha=.85, life=1.0, seed=12)]),
 12: dict(cam=[(0, 1.06, .62, .60), ("end", 1.12, .63, .62)], desat=.32,
          flickf=lambda u: 1 - .16 * (.5 + .5 * math.sin(2 * math.pi * .7 * u - 1.6)) ** 3),
 13: dict(cam=[(0, 1.08, .44, .55), ("end", 1.08, .56, .55)]),
 14: dict(cam=[(0, 1.04, .50, .45), ("end", 1.10, .49, .45)],
          glow=[dict(at=[(.473, .461)], kind="star", col=(255, 255, 245), sig=(1.2, 9), a=lambda u: max(bump(u, .22, .12, .12), bump(u, .6, .1, .15))),
                dict(at=[(.49, .419)], col=(255, 255, 250), sig=(1.0, 4), a=lambda u: .7 * bump(u, .4, .15, .2))]),
 15: dict(cam=[(0, 1.04, .55, .40), ("end", 1.26, .58, .33, "in")], flick=dict(rate=7, depth=.7, seed=15, frames=(1, 4)),
          shake=dict(rise=20), vig=lambda u: .55 * (u / dur(15)) ** 1.5, warp=[dict(kind="haze", box=(.46, .10, .84, .66), amp=(1.2, 4.2))],
          glow=[dict(at=[(.53, .415)], col=(205, 235, 255), sig=(4, 16), a=lambda u: (.35 + .9 * (u / dur(15)) ** 1.3) * (.8 + .2 * math.sin(2 * math.pi * 9 * u))),
                dict(at=[(.641, .236), (.615, .243)], col=(255, 40, 25), sig=(2.5, 10), a=lambda u: .5 + .8 * (u / dur(15)) ** 2)],
          parts=[dict(kind="stream", a=(.53, .415), b=(.655, .30), n=80, size=(1.0, 2.2), life=.45, cols=[(190, 230, 255), (235, 248, 255)], alpha=.85, add=True,
                      grow=lambda u: .25 + .75 * (u / dur(15)) ** 1.2, seed=151)]),
 16: dict(cam=[(0, 1.10, .50, .42), (1.05, 1.20, .50, .40, "out"), ("end", 1.205, .50, .40)], peak=1.05,
          flash=[(0, .5, .07), (1.05, 1.0, .22)], still=1.05, shake=dict(hits=[0], amp=16), vig=lambda u: .5 * math.exp(-u / .5),
          warp=[dict(kind="shock", c=(.50, .42), speed=1.4, w=.05, amp=14, until=.6, box=(0, 0, 1, 1))],
          glow=[dict(at=[(.681, .266), (.716, .266)], col=(255, 40, 25), sig=(2.5, 9), a=lambda u: (.7 + .3 * math.sin(2 * math.pi * 6 * u)) * (u < 1.05))],
          parts=[dict(kind="rise", boxes=[(.17, .30, .37, .72), (.62, .22, .93, .72)], n=520, size=(1.0, 3.6), vy=(90, 260), alpha=.92, stop=1.05, seed=16,
                      cols=[(92, 92, 96), (138, 138, 140), (182, 182, 184), (214, 212, 208)])]),
 17: dict(cam=[(0, 1.25, .45, .58), ("end", 1.04, .48, .55)],
          parts=[dict(kind="drift", box=(0, 0, 1, 1), n=55, size=(1.2, 3.0), v=(4, 14), sway=10, col=(165, 165, 165), alpha=.75, flake=.5, seed=17)]),
 18: dict(cam=[(0, 1.0, .50, .45), (.35, 1.1, .5, .42, "out"), ("end", 1.12, .5, .42)],
          parts=[dict(kind="drift", box=(0, 0, 1, 1), n=45, size=(1.4, 3.4), v=(-34, 22), sway=6, col=(170, 170, 170), alpha=.8, flake=.5, seed=18)]),
 19: dict(cam=[(0, 1.03, .50, .52), ("end", 1.12, .50, .50)], fibres=19,
          beams=[dict(tip=(.205, .515), ang=196, a=.38), dict(tip=(.705, .595), ang=-14, a=.38)]),
 20: dict(cam=[(0, 1.04, .50, .45), ("end", 1.12, .50, .42)], fibres=20, shake=dict(hits=["w:topishdi"], amp=5)),
 21: dict(cam=[(0, 1.04, .50, .60), ("end", 1.14, .48, .68)], fibres=21,
          glow=[dict(at=[(.30, .835), (.72, .82)], col=(255, 186, 105), sig=(5, 18), a=lambda u: .38 + .12 * noise(u, 21, 3))]),
 22: dict(cam=[(0, 1.04, .48, .50), ("end", 1.12, .45, .50)], fibres=22),
 23: dict(cam=[(0, 1.10, .45, .55), ("end", 1.10, .56, .55)], bulbs=(.25, .28, .52, .60)),
 24: dict(cam=[(0, 1.04, .55, .50), ("end", 1.12, .60, .48)],
          flickf=lambda u: dict(enumerate([.42, .85, .3, .9])).get(round((u - wt(24, "soniya")) * FPS), 1.0),
          glow=[dict(at=[(.27, .065)], col=(255, 222, 165), sig=(6, 20), a=lambda u: .35, lit=True)]),
 25: dict(cam=[(0, 1.0, .55, .45), (.3, 1.2, .62, .42, "out"), ("end", 1.21, .62, .42)], fibres=25, shake=dict(hits=[0], amp=8)),
 26: dict(cam=[(0, 1.04, .52, .60), ("end", 1.14, .56, .62)], snow=26,
          parts=[dict(kind="breath", at=(.553, .586), n=9, per=1.35, col=(236, 240, 244), alpha=.5, seed=26)]),
 27: dict(cam=[(0, 1.04, .50, .65), ("end", 1.14, .50, .68)], snow=27, bubble=dict(at=(.50, .585), pop="w:Vafli")),
 28: dict(cam=[(0, 1.16, .60, .60), ("end", 1.04, .55, .58)], snow=28, bubble=dict(at=(.76, .60), pulse="w:Izohda"),
          warp=[dict(kind="turn", c=(.415, .528), pivot=(.42, .555), r=.045, amp=5, t="w:Izohda", box=(.34, .47, .49, .59))]),
 29: dict(cam=[(0, 1.12, .50, .60), ("end", 1.12, .50, .40, "io")], snow=29,
          parts=[dict(kind="smoke", at=[(.678, .115), (.772, .14)], per=.45, col=(218, 220, 226), alpha=.3, seed=29)]),
 30: dict(cam=[(0, 1.04, .40, .50), ("end", 1.14, .38, .50)],
          glow=[dict(at=[(.345, .507)], col=(255, 30, 25), sig=(1.2, 5), a=lambda u: 1.0 if (u * 2.2) % 1 < .5 else .08),
                dict(at=[(.61, .50)], col=(255, 196, 120), sig=(20, 60), a=lambda u: .16 + .09 * math.sin(2 * math.pi * .55 * u))]),
 31: dict(cam=[(0, 1.04, .60, .50), ("end", 1.09, .62, .48)],
          glow=[dict(at=[(.83, .45)], col=(255, 30, 25), sig=(1.8, 7), a=lambda u: [1, .3, .08][min(2, round(u * FPS))] if u < 2.5 / FPS else 0)]),
}
for k, kind, n in [(i, "fibre", 55) for i in (19, 20, 21, 22, 25)] + [(i, "snow", 170) for i in (26, 27, 28, 29)]:
    p = dict(kind="drift", box=(0, 0, 1, 1), seed=k * 7)
    p.update(dict(n=55, size=(.5, .6), v=(3, -2), sway=12, col=(196, 196, 202), alpha=.5, fibre=True) if kind == "fibre" else
             dict(n=170, size=(.8, 2.6), v=(4, 55), sway=8, col=(250, 250, 252), alpha=.9))
    FX[k].setdefault("parts", []).append(p)

# ---------- scene cache ----------
_C = {}
def prep(k):
    if k in _C: return _C[k]
    im = Image.open(f"{SRC}/{k:03d}.jpg").convert("RGB"); W0, H0 = im.size
    g = np.asarray(im.convert("L"), np.float32)
    rows, cols = np.where(g.mean(1) > 8)[0], np.where(g.mean(0) > 8)[0]
    bx = (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1); im = im.crop(bx); iw, ih = im.size
    P = lambda x, y: ((x * W0 - bx[0]) / iw, (y * H0 - bx[1]) / ih)
    s0 = max(W / iw, H / ih) * OVER
    fx = FX[k]; keys = []
    for key in fx["cam"]:
        t, z, cx, cy = key[:4]; cx, cy = P(cx, cy)
        mx = .5 - W / (2 * z * iw * s0) - 14 / (z * iw * s0); my = .5 - H / (2 * z * ih * s0) - 14 / (z * ih * s0)
        keys.append((tref(k, t), z, .5 + np.clip(cx - .5, -mx, mx), .5 + np.clip(cy - .5, -my, my), key[4] if len(key) > 4 else "lin"))
    zmax = max(q[1] for q in keys)
    CW, CH = round(iw * s0 * zmax), round(ih * s0 * zmax)
    cache = im.resize((CW, CH), Image.LANCZOS)
    c = dict(im=cache, arr=np.asarray(cache, np.float32), iw=iw, ih=ih, s0=s0, zmax=zmax, CW=CW, CH=CH, P=P, keys=keys, pre={})
    if "bulbs" in fx:
        x0, y0, x1, y1 = fx["bulbs"]; a = np.asarray(im, np.float32)
        (X0, Y0), (X1, Y1) = P(x0, y0), P(x1, y1); sub = a[int(Y0 * ih):int(Y1 * ih), int(X0 * iw):int(X1 * iw)]
        mx, mn = sub.max(2), sub.min(2); m = (mx > 175) & ((mx - mn) / (mx + 1) > .3)
        lab, n = label(m); bl = []
        for j, sl in enumerate(find_objects(lab)):
            ys, xs = np.where(lab[sl] == j + 1)
            if 2 <= len(ys) <= 80:
                yy, xx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
                bl.append(((xx + X0 * iw) / iw, (yy + Y0 * ih) / ih, tuple(sub[int(yy), int(xx)])))
        c["bulbs"] = bl[:60]
    if "shadow" in fx:
        sh = Image.new("L", (300, 1000), 0); d = ImageDraw.Draw(sh)
        d.ellipse((105, 40, 195, 150), 255); d.polygon([(95, 160), (205, 160), (190, 620), (110, 620)], 255)
        d.polygon([(95, 170), (60, 180), (20, 640), (45, 650)], 255); d.polygon([(205, 170), (240, 180), (280, 640), (255, 650)], 255)
        d.polygon([(115, 610), (150, 610), (140, 980), (118, 980)], 255); d.polygon([(150, 610), (188, 610), (182, 980), (160, 980)], 255)
        c["shadow"] = sh.filter(ImageFilter.GaussianBlur(28))
    _C.clear(); _C[k] = c
    return c

def tref(k, t):
    if t == "end": return dur(k)
    if isinstance(t, str) and t.startswith("w:"):
        w, _, d = t[2:].partition("+"); return wt(k, w) + float(d or 0)
    return float(t)

def camera(k, c, u):
    ks = c["keys"]
    for a, b in zip(ks, ks[1:]):
        if u <= b[0] or b is ks[-1]:
            e = np.clip((u - a[0]) / max(b[0] - a[0], 1e-6), 0, 1)
            e = {"lin": e, "io": sm(e), "out": 1 - (1 - e) ** 3, "in": e ** 2.2}[b[4]]
            z, cx, cy = (a[i] + (b[i] - a[i]) * e for i in (1, 2, 3)); break
    sx = sy = 0.0; s = FX[k].get("shake")
    if s:
        amp = s.get("rise", 0) * (u / dur(k)) ** 2 + sum(s.get("amp", 0) * math.exp(-(u - tref(k, h)) / .16) for h in s.get("hits", []) if u >= tref(k, h))
        sx, sy = amp * noise(u, k, 9), amp * noise(u, k + 50, 11)
    r = c["zmax"] / z
    return z, cx * c["CW"] + sx * r, cy * c["CH"] + sy * r, r

def to_out(c, cam, nx, ny):
    z, X, Y, r = cam; return (np.asarray(nx) * c["CW"] - X) / r + W / 2, (np.asarray(ny) * c["CH"] - Y) / r + H / 2

# ---------- warps (displacements in uploaded-frame pixels) ----------
def disp(k, c, wp, px, py, u):
    iw, ih, P = c["iw"], c["ih"], c["P"]; kind = wp["kind"]
    pt = lambda q: np.array(P(*q)) * (iw, ih)
    if kind == "magnify":
        dx = dy = m = 0
        for cx, cy, R in wp["centers"]:
            ox, oy = pt((cx, cy)); R *= iw; ex, ey = px - ox, py - oy
            w = sm(1 - np.hypot(ex, ey) / R); f = (1 - 1 / (1 + wp["amt"] * u / dur(k))) * w
            dx, dy, m = dx - ex * f, dy - ey * f, np.maximum(m, w)
        return dx, dy, np.minimum(1, m * 3)
    if kind == "swing":
        dx = np.zeros_like(px); m = np.zeros_like(px)
        for x0, y0, x1, y1, hx in wp["rects"]:
            (x0, y0), (x1, y1), hx = pt((x0, y0)), pt((x1, y1)), pt((hx, 0))[0]
            w = sm((px - x0 + 4) / 6) * sm((x1 + 4 - px) / 6) * sm((py - y0 + 4) / 6) * sm((y1 + 4 - py) / 6)
            kk = 1 + .3 * math.exp(-u / .45) * math.sin(2 * math.pi * 2.4 * u)
            dx += ((hx + (px - hx) / kk) - px) * w; m = np.maximum(m, w)
        return dx, 0 * dx, m
    if kind == "ripple":
        ox, oy = pt(wp["c"]); d = np.hypot(px - ox, py - oy) / iw; r0, r1 = wp["r"]
        w = sm((d - r0 + .06) / .06) * sm((r1 - d) / .08); a = wp["amp"] * (.55 + .45 * math.sin(2 * math.pi * 2.2 * u)) * w
        return a * np.sin(py / 9 + 7 * u), a * np.cos(px / 9 + 6 * u), np.minimum(1, w * 4)
    if kind == "haze":
        (x0, y0), (x1, y1) = pt(wp["box"][:2]), pt(wp["box"][2:])
        w = sm((px - x0) / 30) * sm((x1 - px) / 30) * sm((py - y0) / 40) * sm((y1 - py) / 40)
        a = (wp["amp"][0] + (wp["amp"][1] - wp["amp"][0]) * u / dur(k)) * w
        return a * np.sin(py / 7 + 11 * u), .6 * a * np.sin(px / 9 - 8 * u + py / 15), np.minimum(1, w * 4)
    if kind in ("sway", "turn"):
        (qx, qy), (ox, oy) = pt(wp["pivot"]), pt(wp["c"])
        if kind == "sway":
            rx, ry = wp["r"][0] * iw, wp["r"][1] * ih; w = sm(1.6 - 1.6 * np.hypot((px - ox) / rx, (py - oy) / ry))
            th = math.radians(wp["amp"]) * math.sin(2 * math.pi * u / wp["per"] + .4)
        else:
            w = sm(1.5 - 1.5 * np.hypot(px - ox, py - oy) / (wp["r"] * iw)); t0 = tref(k, wp["t"])
            th = -math.radians(wp["amp"]) * sm((u - t0) / .3)
        ex, ey = px - qx, py - qy; cs, sn = math.cos(th), math.sin(th)
        return (cs * ex + sn * ey - ex) * w, (-sn * ex + cs * ey - ey) * w, np.minimum(1, w * 3)
    if kind == "shock":
        ox, oy = pt(wp["c"]); ex, ey = px - ox, py - oy; d = np.hypot(ex, ey) + 1e-6
        prof = np.exp(-((d - wp["speed"] * iw * u) / (wp["w"] * iw)) ** 2) * wp["amp"] * max(0, 1 - u / wp["until"])
        return ex / d * prof, ey / d * prof, np.clip(prof / wp["amp"] * 6, 0, 1)
    if kind == "mblur":
        m = 0
        for a, b in wp["segs"]:
            (ax, ay), (bx, by) = pt(a), pt(b); vx, vy = bx - ax, by - ay
            t = np.clip(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy), 0, 1)
            m = np.maximum(m, sm(1 - np.hypot(px - ax - t * vx, py - ay - t * vy) / (wp["width"] * iw)))
        return None, None, m
    raise ValueError(kind)

def apply_warps(k, c, cam, img, u):
    for j, wp in enumerate(FX[k].get("warp", [])):
        if wp["kind"] == "mblur":
            amt = bump(u, tref(k, wp["t"]), .03, .07)
            if amt < .02: continue
        if u > wp.get("until", 1e9): continue
        x0, y0 = c["P"](*wp["box"][:2]); x1, y1 = c["P"](*wp["box"][2:])
        ox0, oy0 = to_out(c, cam, x0, y0); ox1, oy1 = to_out(c, cam, x1, y1)
        X0, Y0, X1, Y1 = max(0, int(ox0)), max(0, int(oy0)), min(W, int(ox1) + 1), min(H, int(oy1) + 1)
        if X1 <= X0 or Y1 <= Y0: continue
        z, CX, CY, r = cam
        yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
        cxp, cyp = (xx + .5 - W / 2) * r + CX, (yy + .5 - H / 2) * r + CY          # cache coords
        sc = c["CW"] / c["iw"]; px, py = cxp / sc, cyp / sc                           # uploaded-frame px
        key = j
        if key not in c["pre"]:
            pad = 40; bx0, by0 = max(0, int(x0 * c["CW"]) - pad), max(0, int(y0 * c["CH"]) - pad)
            bx1, by1 = min(c["CW"], int(x1 * c["CW"]) + pad), min(c["CH"], int(y1 * c["CH"]) + pad)
            c["pre"][key] = (bx0, by0, np.stack([spline_filter(c["arr"][by0:by1, bx0:bx1, ch], 3) for ch in range(3)]))
        bx0, by0, pre = c["pre"][key]
        smp = lambda qx, qy: np.stack([map_coordinates(pre[ch], [qy - .5 - by0, qx - .5 - bx0], order=3, prefilter=False, mode="nearest") for ch in range(3)], -1)
        dx, dy, m = disp(k, c, wp, px, py, u)
        if wp["kind"] == "mblur":
            vx, vy = wp["dirn"][0] * c["iw"] * amt * sc, wp["dirn"][1] * c["iw"] * amt * sc
            out = sum(smp(cxp + vx * s, cyp + vy * s) for s in np.linspace(0, 1, 7)) / 7
            m = m * min(1, amt * 2)
        else:
            out = smp(cxp + dx * sc, cyp + dy * sc)
        m = m[..., None]; img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - m) + out * m

# ---------- overlays ----------
def splat(img, X, Y, sa, sb, ang, col, a, add=False):
    R = int(3 * max(sa, sb)) + 1; ix, iy = int(X), int(Y)
    x0, x1, y0, y1 = max(0, ix - R), min(W, ix + R + 1), max(0, iy - R), min(H, iy + R + 1)
    if x0 >= x1 or y0 >= y1 or a <= 0.003: return
    xs = np.arange(x0, x1, dtype=np.float32) + .5 - X; ys = (np.arange(y0, y1, dtype=np.float32) + .5 - Y)[:, None]
    cs, sn = math.cos(ang), math.sin(ang); p, q = xs * cs + ys * sn, -xs * sn + ys * cs
    g = (np.exp(-.5 * (p * p / (sa * sa) + q * q / (sb * sb))) * a)[..., None]
    reg = img[y0:y1, x0:x1]; col = np.asarray(col, np.float32)
    img[y0:y1, x0:x1] = reg + col * g if add else reg * (1 - g) + col * g

def particles(k, c, cam, img, u, p):
    r = np.random.RandomState(p.get("seed", k)); z = cam[0]; s = c["s0"] * z; iw, ih = c["iw"], c["ih"]
    n, kind = p.get("n", 30), p["kind"]
    size = r.uniform(*p.get("size", (1, 1)), n); ph = r.uniform(0, 1, n); jx, jy = r.uniform(-1, 1, n), r.uniform(-1, 1, n)
    if kind == "drift":
        (bx0, by0), (bx1, by1) = c["P"](*p["box"][:2]), c["P"](*p["box"][2:])
        bw, bh = (bx1 - bx0) * iw, (by1 - by0) * ih; depth = .5 + size / p["size"][1]
        x = (ph * bw + p["v"][0] * depth * u + p["sway"] * np.sin(2 * math.pi * (.25 + .3 * jx) * u + 6 * jy)) % bw
        y = (r.uniform(0, 1, n) * bh + p["v"][1] * depth * u + (p["sway"] * .6 * np.cos(1.3 * u + 5 * jx) if p.get("fibre") else 0)) % bh
        a = np.full(n, p["alpha"]) * sm(np.minimum(np.minimum(x, bw - x), np.minimum(y, bh - y)) / 12)
        x, y = x / iw + bx0, y / ih + by0; ang = jx * 3 + u * jy * (1.2 if p.get("fibre") else .4)
        sa = size * (9 if p.get("fibre") else 1); sb = size * (p.get("flake", 1) if not p.get("fibre") else 1)
    elif kind == "fall":
        ox, oy = c["P"](*p["at"]); life = 1.4; age = (u + ph * life) % life
        x = ox + (jx * 6 + 8 * age * jy) / iw; y = oy + (abs(jy) * 3 + 70 * age * age + 18 * age) / ih
        a = p["alpha"] * sm(age / .1) * sm((life - age) / .4); sa = sb = size; ang = 0 * x
    elif kind == "burst":
        ox, oy = c["P"](*p["at"]); th = r.uniform(0, 2 * math.pi, n); v = r.uniform(*p["speed"], n); tau = .25
        d = v * tau * (1 - math.exp(-u / tau)); x = ox + d * np.cos(th) / iw; y = oy + (d * np.sin(th) + 60 * u * u * (jy + 1)) / ih
        a = p["alpha"] * max(0, 1 - u / p["life"]) ** 1.3 * np.ones(n); sa = sb = size * (1 + 1.5 * u); ang = 0 * x
    elif kind == "rise":
        bxs = p["boxes"]; b = r.randint(0, len(bxs), n); bb = np.array([c["P"](*q[:2]) + c["P"](*q[2:]) for q in bxs])[b]
        x0 = bb[:, 0] + r.uniform(0, 1, n) * (bb[:, 2] - bb[:, 0]); y0 = bb[:, 1] + r.uniform(0, 1, n) * (bb[:, 3] - bb[:, 1])
        t0 = ph * .7; ue = np.clip(u - t0, 0, None); st = p["stop"]
        ue = np.where(u > st, np.clip(st - t0, 0, None) + (u - np.maximum(st, t0)).clip(0) * .08, ue)
        vy = r.uniform(*p.get("vy", (60, 170)), n); x = x0 + (jx * 40 * ue + 9 * np.sin(3 * ue + 6 * jy)) / iw; y = y0 - (vy * ue + 40 * ue * ue) / ih
        a = p["alpha"] * sm((u - t0) / .12) * (1 - .35 * sm((ue - .6) / .8)); sa, sb = size * 1.3, size * .7; ang = jx * 3 + ue * jy * 2
    elif kind == "stream":
        (ax, ay), (bx, by) = c["P"](*p["a"]), c["P"](*p["b"]); dx, dy = (bx - ax) * iw, (by - ay) * ih; L = math.hypot(dx, dy)
        life = p["life"]; age = (u + ph * life) % life; e = (age / life) ** 1.6; wob = 22 * jx * np.sin(np.pi * e) + 5 * np.sin(9 * age + 6 * jy)
        x = ax + (dx * e - dy / L * wob) / iw; y = ay + (dy * e + dx / L * wob) / ih
        a = p["alpha"] * p["grow"](u) * sm(age / .06) * (1 - e) ** .6; sa, sb = size * 2.6, size * .8; ang = math.atan2(dy, dx) + 0 * x
    elif kind in ("breath", "smoke"):
        ems = [p["at"]] if kind == "breath" else p["at"]; per = p["per"]; xs, ys, ss, aa = [], [], [], []
        for e, (ex, ey) in enumerate(ems):
            ox, oy = c["P"](ex, ey)
            for j in range(int(u / per) - 8, int(u / per) + 1):
                rr = np.random.RandomState(1000 * p["seed"] + 37 * e + j % 997)
                for q in range(p.get("n", 1) if kind == "breath" else 1):
                    age = u - j * per - rr.uniform(0, .25 if kind == "breath" else per * .5)
                    life = 1.1 if kind == "breath" else 3.6
                    if 0 <= age < life:
                        if kind == "breath": dx, dy, sz = 26 * age * rr.uniform(.6, 1.2), -4 * age + rr.uniform(-2, 2) * age, 1.5 + 6 * age
                        else: dx, dy, sz = 9 * age + 3 * age * age, -11 * age, 1.6 + 2.6 * age
                        xs.append(ox + (dx + rr.uniform(-1.5, 1.5)) / iw); ys.append(oy + dy / ih); ss.append(sz)
                        aa.append(p["alpha"] * sm(age / .15) * (1 - age / life) ** 1.5)
        x, y, size, a = map(np.array, (xs, ys, ss, aa)); sa = sb = size; ang = 0 * size
        if len(x) == 0: return
    X, Y = to_out(c, cam, x, y)
    cols = p.get("cols", [p.get("col")])
    for i in range(len(X)):
        splat(img, X[i], Y[i], max(.7, float(np.broadcast_to(sa, X.shape)[i]) * s / 1.6), max(.7, float(np.broadcast_to(sb, X.shape)[i]) * s / 1.6),
              float(np.broadcast_to(ang, X.shape)[i]), cols[i % len(cols)], float(np.broadcast_to(a, X.shape)[i]), p.get("add", False))

def glows(k, c, cam, img, u, gl, lit=1.0):
    s = c["s0"] * cam[0] / 1.6; a = gl["a"](u) * (lit if gl.get("lit") else 1)
    for (gx, gy) in gl["at"]:
        X, Y = to_out(c, cam, *c["P"](gx, gy)); X, Y = float(X), float(Y)
        splat(img, X, Y, gl["sig"][1] * s, gl["sig"][1] * s, 0, gl["col"], .45 * a, True)
        splat(img, X, Y, gl["sig"][0] * s, gl["sig"][0] * s, 0, gl["col"], a, True)
        if gl.get("kind") == "star":
            for an in (0, math.pi / 2): splat(img, X, Y, 7 * gl["sig"][0] * s, .35 * gl["sig"][0] * s, an, gl["col"], .9 * a, True)

def beams(c, cam, img, u, bm, j):
    tx, ty = to_out(c, cam, *c["P"](*bm["tip"])); tx, ty = float(tx), float(ty); L = 420 * cam[0]
    th = math.radians(bm["ang"] + 4 * math.sin(2 * math.pi * .55 * u + j * 2))
    x0, x1 = int(max(0, min(tx, tx + L * math.cos(th)) - 220)), int(min(W, max(tx, tx + L * math.cos(th)) + 220))
    y0, y1 = int(max(0, ty - 260)), int(min(H, ty + 260))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xx - tx, yy - ty
    d = np.hypot(dx, dy) + 1e-3; da = np.arctan2(dy, dx) - th; da = (da + np.pi) % (2 * np.pi) - np.pi
    g = bm["a"] * np.exp(-(da / .2) ** 2) * np.exp(-d / L) * sm(d / 60)
    img[y0:y1, x0:x1] += g[..., None] * np.array([215, 225, 235], np.float32)

def bulbs(k, c, cam, img, u):
    for j, (bx, by, col) in enumerate(c["bulbs"]):
        rr = np.random.RandomState(j + 300); f, ph = rr.uniform(.8, 2.2), rr.uniform(0, 6.3)
        a = .9 * max(0, math.sin(2 * math.pi * f * u + ph)) ** 2
        X, Y = to_out(c, cam, bx, by); col = tuple(min(255, int(v) + 40) for v in col)
        splat(img, float(X), float(Y), 5 * cam[0], 5 * cam[0], 0, col, .5 * a, True)
        splat(img, float(X), float(Y), 1.8 * cam[0], 1.8 * cam[0], 0, (255, 250, 230), .8 * a, True)

def shadow(k, c, cam, img, u, sh):
    e = u / dur(k); nx = sh["x"][0] + (sh["x"][1] - sh["x"][0]) * e; ny = sh["y"][0] + (sh["y"][1] - sh["y"][0]) * e
    spr = c["shadow"]; hh = sh["h"] * c["ih"] * c["s0"] * cam[0]; sc = hh / spr.height
    X, Y = to_out(c, cam, *c["P"](nx, ny)); X, Y = float(X), float(Y)
    x0, y0 = int(max(0, X - spr.width * sc / 2)), int(max(0, Y)); x1, y1 = min(W, int(X + spr.width * sc / 2) + 1), min(H, int(Y + hh) + 1)
    if x1 <= x0 or y1 <= y0: return
    m = spr.transform((x1 - x0, y1 - y0), Image.AFFINE, (1 / sc, 0, (x0 - X) / sc + spr.width / 2, 0, 1 / sc, (y0 - Y) / sc), Image.BILINEAR)
    img[y0:y1, x0:x1] *= (1 - sh["k"] * np.asarray(m, np.float32)[..., None] / 255)

# ---------- text ----------
_T = {}
def text_sprite(txt, size, col, plate=False, maxw=900):
    key = (txt, size, col, plate)
    if key in _T: return _T[key]
    f = ImageFont.truetype(FONT, size); lines, cur = [], ""
    for wd in txt.split():
        if cur and f.getlength(cur + " " + wd) > maxw: lines.append(cur); cur = wd
        else: cur = (cur + " " + wd).strip()
    lines.append(cur); lh = int(size * 1.08); tw = int(max(f.getlength(l) for l in lines)); pad = 40
    im = Image.new("RGBA", (tw + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for n, l in enumerate(lines): d.text((pad + (tw - f.getlength(l)) / 2, pad + n * lh), l, font=f, fill=col + (255,))
    a = im.getchannel("A"); sh = Image.new("RGBA", im.size, (8, 10, 14, 0)); sh.putalpha(a.filter(ImageFilter.GaussianBlur(size / 9)).point(lambda v: int(v * .8)))
    out = Image.new("RGBA", im.size, (0, 0, 0, 0))
    if plate:
        pl = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(pl).rounded_rectangle((pad - 30, pad - 18, pad + tw + 30, pad + lh * len(lines) + 4), radius=26, fill=(10, 14, 18, 120))
        out.alpha_composite(pl)
    out.alpha_composite(sh, (0, max(2, size // 22))); out.alpha_composite(im)
    _T[key] = out; return out

def place(img, spr, cx, cy, sc=1.0, alpha=1.0):
    w, h = spr.width * sc, spr.height * sc; x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2)); x1, y1 = min(W, int(cx + w / 2) + 1), min(H, int(cy + h / 2) + 1)
    if x1 <= x0 or y1 <= y0: return
    t = spr.transform((x1 - x0, y1 - y0), Image.AFFINE, (1 / sc, 0, (x0 - cx) / sc + spr.width / 2, 0, 1 / sc, (y0 - cy) / sc + spr.height / 2), Image.BICUBIC)
    a = np.asarray(t, np.float32); m = a[..., 3:] / 255 * alpha
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + a[..., :3] * m

def uz(t): return t.replace("o'", "oʻ").replace("g'", "gʻ").replace("O'", "Oʻ").replace("G'", "Gʻ").replace("'", "ʼ")
def subtitle(img, i):
    cur = None
    for n, w in enumerate(WORDS):
        if w["f"] > i: break
        nxt = WORDS[n + 1]["f"] if n + 1 < len(WORDS) else NF
        hold = min(END[w["scene"]], nxt if (nxt - w["f"]) <= .9 * FPS else round((w["end"] + .3) * FPS))
        if i < hold: cur = w
    if not cur: return
    txt = uz(cur["text"].strip("«»,.:")); txt = txt + "..." if cur["text"].rstrip("»").endswith("...") and not txt.endswith("...") else txt
    spr = text_sprite(txt, 124, YELLOW if cur["quote"] else WHITE, maxw=5000)
    sc = min(1, 860 / (spr.width - 80)); d = i - cur["f"]; pop = 1 + .1 * (1 - sm(d / 3)) if cur["f"] > 0 else 1
    place(img, spr, W / 2, 1335, sc * pop)

def onscreen(img, k, i):
    txt = SC[k].get("on_screen_text")
    if not txt: return
    first = next(j for j in IDS if SC[j].get("on_screen_text") == txt and j <= k and all(SC[q].get("on_screen_text") == txt for q in range(j, k + 1)))
    d = i - START[first]; big = SC[k]["role"] == "hook" or txt == "DAVOMI BOR"
    spr = text_sprite(txt, 96 if big else 88, WHITE, plate=True, maxw=940)
    pop = 1 if START[first] == 0 else 1 + .12 * (1 - sm(d / 4))
    place(img, spr, W / 2, (250 if big else 330) + spr.height / 2 - 40, pop, 1 if START[first] == 0 else min(1, d / 2 + .34))

_B = {}
def bubble(c, cam, img, u, k, bb):
    if "spr" not in _B:
        S = 4; im = Image.new("RGBA", (260 * S, 230 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); o, f = (34, 30, 30, 255), (244, 237, 223, 255)
        for wdt, col in ((9, o), (0, f)):
            d.rounded_rectangle(((14 + wdt) * S, (14 + wdt) * S, (246 - wdt) * S, (170 - wdt) * S), radius=(48 - wdt) * S, fill=col)
            d.polygon([((70 + wdt) * S, (160 - wdt) * S), ((58 + wdt * .3) * S, (214 - wdt * 1.6) * S), ((122 - wdt) * S, (160 - wdt) * S)], fill=col)
        for x in (88, 130, 172): d.ellipse(((x - 13) * S, 79 * S, (x + 13) * S, 105 * S), fill=o)
        _B["spr"] = im.resize((260, 230), Image.LANCZOS)
    X, Y = to_out(c, cam, *c["P"](*bb["at"])); sc = .95 * cam[0] / 1.1
    if "pop" in bb:
        t0 = tref(k, bb["pop"])
        if u < t0: return
        e = min(1, (u - t0) / .3); sc *= 1 + .18 * math.sin(math.pi * e) * (1 - e) - .6 * (1 - sm(e * 2.2))
    if "pulse" in bb: sc *= 1 + .14 * math.sin(math.pi * min(1, max(0, u - tref(k, bb["pulse"])) / .45))
    place(img, _B["spr"], float(X), float(Y), sc)

_V = []
def vignette():
    if not _V:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); d = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (W / 2) * .62)
        _V.append(np.clip((d - .35) / .75, 0, 1) ** 1.6)
    return _V[0]

# ---------- frame ----------
def scene_of(i): return max(k for k in IDS if START[k] <= i)
def frame(i):
    k = scene_of(i); u = (i - START[k]) / FPS; c = prep(k); fx = FX[k]; cam = camera(k, c, u)
    z, X, Y, r = cam
    img = np.asarray(c["im"].transform((W, H), Image.AFFINE, (r, 0, X - W / 2 * r, 0, r, Y - H / 2 * r), Image.BICUBIC), np.float32)
    apply_warps(k, c, cam, img, u)
    if "shadow" in fx: shadow(k, c, cam, img, u, fx["shadow"])
    f = flicker(k, **fx["flick"])(u) if "flick" in fx else fx["flickf"](u) if "flickf" in fx else 1.0
    if f != 1.0:
        lum = img.mean(2, keepdims=True); hot = np.clip((lum - 185) / 50, 0, 1)
        img *= (f + (1 - f) * .08) * (1 + (1 - f) * np.array([-.06, 0, .06], np.float32)) * (1 - (1 - f) * .5 * hot)
    if "desat" in fx:
        a = fx["desat"] * sm(u / .8); img += (img.mean(2, keepdims=True) - img) * a
    if "vig" in fx: img *= 1 - fx["vig"](u) * vignette()[..., None]
    for p in fx.get("parts", []): particles(k, c, cam, img, u, p)
    for j, bm in enumerate(fx.get("beams", [])): beams(c, cam, img, u, bm, j)
    for gl in fx.get("glow", []): glows(k, c, cam, img, u, gl, f)
    if "bulbs" in fx: bulbs(k, c, cam, img, u)
    if "still" in fx:
        a = sm((u - fx["still"]) / .15); img += (img.mean(2, keepdims=True) - img) * .5 * a; img *= 1 - .12 * a
    for t, pk, fall in fx.get("flash", []):
        a = pk * bump(u, t, .08, fall); img += (np.float32([245, 250, 255]) - img) * a
    if "bubble" in fx: bubble(c, cam, img, u, k, fx["bubble"])
    onscreen(img, k, i); subtitle(img, i)
    return np.clip(img + .5, 0, 255).astype(np.uint8)

# ---------- segments ----------
def render_segment(k):
    os.makedirs(f"{OUT}/seg", exist_ok=True); dst, done = f"{OUT}/seg/{k:02d}.mp4", f"{OUT}/seg/{k:02d}.done"
    n = END[k] - START[k]
    if os.path.exists(done) and open(done).read().strip() == str(n): return k, 0.0
    t = time.time()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), dst], stdin=subprocess.PIPE)
    for i in range(START[k], END[k]): p.stdin.write(frame(i).tobytes())
    p.stdin.close()
    if p.wait() == 0: open(done, "w").write(str(n))
    return k, time.time() - t

def main(mode, *args):
    if mode == "keys":
        ts = [float(a) for a in args] if args else [0.0] + [(START[k] + END[k]) / 2 / FPS for k in IDS] + [START[k] / FPS + .2 for k in (27, 28, 31)]
        os.makedirs(f"{OUT}/keys", exist_ok=True)
        for t in ts:
            i = min(NF - 1, round(t * FPS)); Image.fromarray(frame(i)).save(f"{OUT}/keys/{i:04d}.png"); print("key", i, scene_of(i), flush=True)
    elif mode == "render":
        from multiprocessing import Pool
        todo = sorted([k for k in IDS if not args or str(k) in args], key=lambda k: -(END[k] - START[k]))
        if args:
            for k in todo:
                for e in ("mp4", "done"):
                    if os.path.exists(f"{OUT}/seg/{k:02d}.{e}"): os.remove(f"{OUT}/seg/{k:02d}.{e}")
        t = time.time()
        with Pool(os.cpu_count()) as pool:
            for k, s in pool.imap_unordered(render_segment, todo):
                print(f"scene {k:2d} {END[k] - START[k]:3d} frames {s:6.1f}s  total {time.time() - t:6.1f}s", flush=True)
        open(f"{OUT}/list.txt", "w").write("".join(f"file 'seg/{k:02d}.mp4'\n" for k in IDS))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{OUT}/list.txt", "-c", "copy", f"{OUT}/video.mp4"], check=True)
        print("joined", NF, "frames")

if __name__ == "__main__": main(*sys.argv[1:])
