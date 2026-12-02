"""Render the video: prompt.json (text) + scenes.json (image, camera, effects) + build/timing.json (word times).
Usage: video.py stills T [T ...] | render [scene ids] | join"""
import json, math, os, re, subprocess, sys, time
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = f"{ROOT}/build"
W, H, FPS, SS, IW, IH = 1080, 1920, 30, 2, 768, 1376
S0 = max(W / IW, H / IH)
P = json.load(open(f"{ROOT}/prompt.json")); FX = json.load(open(f"{ROOT}/scenes.json")); T = json.load(open(f"{B}/timing.json"))
IDS = [s["id"] for s in P["scenes"]]; TEXT = {s["id"]: s.get("on_screen_text") for s in P["scenes"]}
START = {int(k): v for k, v in T["scene_start"].items()}
F0 = {i: round(START[i] * FPS) for i in IDS}
F1 = {i: F0[IDS[n + 1]] if n + 1 < len(IDS) else T["frames"] for n, i in enumerate(IDS)}
DUR = {i: (F1[i] - F0[i]) / FPS for i in IDS}
WORDS = T["words"]
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
RED, INK, CREAM = "#D8342A", "#10141C", "#F4EDDF"
V, LAM, AMP, TAU, KY = 320.0, 42.0, 10.0, 1.1, 0.8          # ripple: speed px/s, wavelength, amplitude px, decay s, y-squash


def rgb(h): return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
def ss(u): u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)
def norm(w): return re.sub(r"[^a-z]", "", w.lower())
def word_lt(sid, w, end=False):
    x = next(x for x in WORDS if x["scene"] == sid and norm(x["raw"]) == norm(w))
    return (round(x["e" if end else "s"] * FPS) - F0[sid]) / FPS


def camera(sid, lt):
    c = FX[str(sid)]["cam"]; u = min(max(lt / DUR[sid], 0), 1)
    e = 1 - (1 - u) ** 3 if c.get("ease") == "out" else u
    (z0, z1), (p0, p1) = c["z"], c["c"]; k = S0 * z0 * (z1 / z0) ** e
    (ax, ay), (bx_, by) = clamp(p0[0] * IW, p0[1] * IH, S0 * z0), clamp(p1[0] * IW, p1[1] * IH, S0 * z1)   # ends kept in frame,
    sw = c.get("sway", 0)                                                                               # so the move never hits an edge
    cx = ax + (bx_ - ax) * e + sw * math.sin(2 * math.pi * 0.31 * lt); cy = ay + (by - ay) * e + 0.6 * sw * math.sin(2 * math.pi * 0.19 * lt + 1.3)
    return (k, *clamp(cx, cy, k))


def clamp(cx, cy, k): hw, hh = W / 2 / k, H / 2 / k; return min(max(cx, hw), IW - hw), min(max(cy, hh), IH - hh)


def scr(cam, x, y): k, cx, cy = cam; return (x - cx) * k + W / 2, (y - cy) * k + H / 2


@lru_cache(None)
def source(img):
    return np.asarray(Image.open(f"{ROOT}/frames/{img}.jpg").convert("RGB").resize((IW * SS, IH * SS), Image.LANCZOS))


@lru_cache(None)
def image1x(img): return np.asarray(Image.open(f"{ROOT}/frames/{img}.jpg").convert("RGB"), np.float32) / 255


def poly_mask(polys, minus=(), blur=0.0, scale=1):
    m = Image.new("L", (IW * scale, IH * scale), 0); d = ImageDraw.Draw(m)
    for p in polys: d.polygon([(x * scale, y * scale) for x, y in p], fill=255)
    for p in minus: d.polygon([(x * scale, y * scale) for x, y in p], fill=0)
    a = np.asarray(m, np.float32) / 255
    return nd.gaussian_filter(a, blur) if blur else a


def sample(arr, cam, x0, y0, x1, y1):
    """Values of an image-space (768x1376) array at the screen pixels of a box."""
    k, cx, cy = cam; ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    return nd.map_coordinates(arr, [(ys - H / 2) / k + cy, (xs - W / 2) / k + cx], order=1, mode="nearest")


def box(x0, y0, x1, y1, w, h): return max(int(x0), 0), max(int(y0), 0), min(int(math.ceil(x1)), w), min(int(math.ceil(y1)), h)


def shapes(arr, items, blur=0.7, pad=6):
    """Flat shapes with soft edges, supersampled 2x only inside their own bounding box.
    items: (kind, points, fill rgba, outline rgba, width) in arr pixel coordinates; kind = poly | ellipse | line."""
    pts = [p for it in items for p in it[1]]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, y0 = math.floor(min(xs)) - pad, math.floor(min(ys)) - pad
    x1, y1 = math.ceil(max(xs)) + pad, math.ceil(max(ys)) + pad
    bx = box(x0, y0, x1, y1, arr.shape[1], arr.shape[0])
    if bx[2] <= bx[0] or bx[3] <= bx[1]: return
    im = Image.new("RGBA", ((x1 - x0) * 2, (y1 - y0) * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for kind, g, fill, line, lw in items:
        q = [((x - x0) * 2, (y - y0) * 2) for x, y in g]
        if kind == "poly": d.polygon(q, fill=fill, outline=line, width=max(1, round(lw * 2)) if line else 0)
        elif kind == "ellipse": d.ellipse([min(q[0][0], q[1][0]), min(q[0][1], q[1][1]), max(q[0][0], q[1][0]), max(q[0][1], q[1][1])],
                                          fill=fill, outline=line, width=max(1, round(lw * 2)) if line else 0)
        else: d.line(q, fill=fill, width=max(1, round(lw * 2)), joint="curve")
    a = np.asarray(im.convert("RGBa").resize((x1 - x0, y1 - y0), Image.BOX), np.float32) / 255
    if blur: a = nd.gaussian_filter(a, (blur, blur, 0))
    a = a[bx[1] - y0:bx[3] - y0, bx[0] - x0:bx[2] - x0]
    reg = arr[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32)
    arr[bx[1]:bx[3], bx[0]:bx[2]] = np.clip(reg * (1 - a[..., 3:]) + a[..., :3] * 255, 0, 255)


def glow(arr, x, y, sigma, color, alpha, mode="add"):
    r = 3 * sigma; bx = box(x - r, y - r, x + r + 1, y + r + 1, arr.shape[1], arr.shape[0])
    if bx[2] <= bx[0] or bx[3] <= bx[1]: return
    ys, xs = np.mgrid[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32)
    g = (alpha * np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma * sigma)))[..., None]
    reg = arr[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32); c = np.array(color, np.float32)
    arr[bx[1]:bx[3], bx[0]:bx[2]] = np.clip(reg + g * c if mode == "add" else reg * (1 - g) + g * c, 0, 255)


def hash01(a, b): return np.modf(np.abs(np.sin(a * 12.9898 + b * 78.233) * 43758.5453))[0]


# ---------- effects drawn on the 2x source image (they move with the camera) ----------
@lru_cache(None)
def bulb_map(img, boxes):
    a = image1x(img); mx = a.max(2); sat = (mx - a.min(2)) / (mx + 1e-6); bg = nd.uniform_filter(mx, 21)
    b = np.clip((sat - .3) / .25, 0, 1) * np.clip((mx - .5) / .25, 0, 1) * np.clip((mx - bg - .05) / .12, 0, 1)
    sel = np.zeros_like(b)
    for x0, y0, x1, y1 in boxes: sel[y0:y1, x0:x1] = 1
    b *= sel; lab, n = nd.label(nd.binary_dilation(b > .25, iterations=2))
    m = nd.gaussian_filter(np.maximum(b, .5 * (lab > 0)), 1.0)
    cen = np.array(nd.center_of_mass(lab > 0, lab, range(1, n + 1))) * SS
    col = np.array([[nd.mean(a[..., c], lab, i) for c in range(3)] for i in range(1, n + 1)]) * 255
    ys, xs = np.nonzero(m > .01); y0, y1, x0, x1 = ys.min() * SS, (ys.max() + 1) * SS, xs.min() * SS, (xs.max() + 1) * SS
    labS = np.kron(lab, np.ones((SS, SS), np.int32))[y0:y1, x0:x1]
    mS = nd.zoom(m, SS, order=1)[y0:y1, x0:x1]
    return labS, mS, n, (x0, y0, x1, y1), cen, col


def fx_bulbs(arr, p, lt, cam, sid):
    lab, m, n, (x0, y0, x1, y1), cen, col = bulb_map(FX[str(sid)]["img"], tuple(map(tuple, p["boxes"])))
    rng = np.random.default_rng(p["seed"]); i = np.arange(n)
    if p["mode"] == "twinkle":
        f, ph, amp = rng.uniform(.35, .9, n), rng.uniform(0, 2 * np.pi, n), rng.uniform(.15, .35, n)
        s = 1 + amp * np.sin(2 * np.pi * f * lt + ph)
    else:
        rate, ph = rng.uniform(5, 13, n), rng.uniform(0, 1, n)
        s = np.where(hash01(np.floor(lt * rate + ph), i) < .22, .12, 1.0)
        for a, b in p["events"]:
            if a <= lt < b: s = np.where(hash01(np.floor(lt * 40), i + 7) < .85, .08, .5)
    reg = arr[y0:y1, x0:x1].astype(np.float32)
    reg *= (1 + m * (np.concatenate([[1.0], s])[lab] - 1))[..., None]
    arr[y0:y1, x0:x1] = np.clip(reg, 0, 255)
    if p["mode"] == "twinkle":
        for (cy, cx), c, sv in zip(cen, col, s):
            if sv > 1.05: glow(arr, cx, cy, 6 * SS, c, (sv - 1) * .9)


def fx_glow(arr, p, lt, cam, sid):
    pulse = .55 + .45 * math.sin(2 * math.pi * p["hz"] * lt) * (0.85 + 0.15 * math.sin(2 * math.pi * 7.3 * lt))
    for x, y in p["pts"]:
        glow(arr, x * SS, y * SS, p["sigma"][1] * SS, rgb(RED), p["alpha"][1] * pulse)
        glow(arr, x * SS, y * SS, p["sigma"][0] * SS, (255, 170, 150), p["alpha"][0] * (.6 + .4 * pulse))


def paste_affine(arr, sprite, ang, sx, sy, ox, oy, alpha=1.0):
    """Place an RGBA sprite rotated by ang (deg) about its pivot (ox, oy), with its pivot at the subpixel point (sx, sy)."""
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang)); w, h = sprite.size
    corners = [((x - ox) * c - (y - oy) * s + sx, (x - ox) * s + (y - oy) * c + sy) for x, y in [(0, 0), (w, 0), (0, h), (w, h)]]
    bx = box(min(p[0] for p in corners) - 2, min(p[1] for p in corners) - 2, max(p[0] for p in corners) + 2,
             max(p[1] for p in corners) + 2, arr.shape[1], arr.shape[0])
    if bx[2] <= bx[0] or bx[3] <= bx[1]: return
    X0, Y0 = bx[0] - sx, bx[1] - sy        # output -> sprite: inverse rotation
    coef = (c, s, c * X0 + s * Y0 + ox, -s, c, -s * X0 + c * Y0 + oy)
    t = np.asarray(sprite.convert("RGBa").transform((bx[2] - bx[0], bx[3] - bx[1]), Image.AFFINE, coef, Image.BILINEAR), np.float32) / 255
    t *= alpha; reg = arr[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32)
    arr[bx[1]:bx[3], bx[0]:bx[2]] = np.clip(reg * (1 - t[..., 3:]) + t[..., :3] * 255, 0, 255)


@lru_cache(None)
def cap_assets(img, poly, lip):
    src = source(img).astype(np.float32); pts = np.array(poly) * SS
    x0, y0 = (pts.min(0) - 14 * SS).astype(int); x1, y1 = (pts.max(0) + 14 * SS).astype(int)
    reg = src[y0:y1, x0:x1].copy()
    m = Image.new("L", (x1 - x0, y1 - y0), 0); ImageDraw.Draw(m).polygon([(x - x0, y - y0) for x, y in pts], fill=255)
    m = nd.binary_dilation(np.asarray(m) > 127, iterations=3 * SS).astype(np.float32)       # include the cap's outline
    m[:, int(pts[:, 0].max() - x0):] = 0; m = nd.gaussian_filter(m, 1.0)
    sprite = Image.fromarray(np.dstack([reg, m * 255]).astype(np.uint8), "RGBA")
    known = ((m < .02) & (reg.mean(2) > 30)).astype(np.float32); known[:, int(pts[:, 0].max() - x0) - 2 * SS:] = 0   # background only
    fill = np.zeros_like(reg)
    for sg in (30, 14, 6):                                                                  # coarse to fine normalized blur
        den = nd.gaussian_filter(known, sg)[..., None]; ok = den > .08
        fill = np.where(ok, np.dstack([nd.gaussian_filter(reg[..., c] * known, sg) for c in range(3)]) / np.maximum(den, 1e-6), fill)
    out = reg * (1 - m[..., None]) + fill * m[..., None]
    cx, cy, rx, ry = (v * SS for v in lip); neck = src[int(cy + 8 * SS), int(cx - 6 * SS)]
    rim = Image.new("RGBA", ((x1 - x0) * 2, (y1 - y0) * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(rim)
    e = lambda r, q: [2 * (cx - x0 - r), 2 * (cy - y0 - q), 2 * (cx - x0 + r), 2 * (cy - y0 + q)]
    d.ellipse(e(rx, ry), fill=tuple(int(v) for v in np.clip(neck * 1.15, 0, 255)) + (255,), outline=(20, 26, 30, 255), width=2 * SS)
    d.ellipse(e(rx * .68, ry * .6), fill=(58, 74, 62, 255), outline=(20, 26, 30, 255), width=SS)
    r = np.asarray(rim.convert("RGBa").resize((x1 - x0, y1 - y0), Image.BOX), np.float32) / 255
    out = out * (1 - r[..., 3:]) + r[..., :3] * 255
    return (x0, y0, x1, y1), sprite, np.clip(out, 0, 255).astype(np.uint8)


def fx_cap(arr, p, lt, cam, sid):
    (x0, y0, x1, y1), sprite, capless = cap_assets(FX[str(sid)]["img"], tuple(map(tuple, p["poly"])), tuple(p["lip"]))
    pv = (np.array(p["poly"]).min(0) * SS - (x0, y0)); px, py = pv[0], pv[1] + 30 * SS     # pivot: bottom-left of the cap
    u = (lt - p["hit"]) / .45
    if u < -.2: return
    if u < 0:                                                                                # thumb starts to lever the cap
        arr[y0:y1, x0:x1] = capless; paste_affine(arr, sprite, -9 * ss(u / .2 + 1), x0 + px, y0 + py, px, py); return
    arr[y0:y1, x0:x1] = capless
    if u < 1:
        fx_, fy_, rot = p["fly"]
        paste_affine(arr, sprite, -9 + rot * u, x0 + px + fx_ * SS * u, y0 + py + (fy_ * u + 180 * u * u) * SS, px, py, 1 - ss((u - .55) / .45))


def fx_cut(arr, p, lt, cam, sid):
    u = ss((lt - p["t0"]) / .3)
    if u <= 0: return
    (ax, ay), (bx_, by) = p["a"], p["b"]; ex, ey = ax + (bx_ - ax) * u, ay + (by - ay) * u
    shapes(arr, [("line", [(ax * SS, ay * SS), (ex * SS, ey * SS)], rgb(RED) + (240,), None, 1.6 * SS),
                 ("ellipse", [((ex - 1.4) * SS, (ey - 1.2) * SS), ((ex + 1.4) * SS, (ey + 1.8) * SS)], rgb("#8E1B14") + (230,), None, 0)], blur=.8)


@lru_cache(None)
def door_assets(img, bx, apex, ln, skip):
    a = image1x(img); x0, y0, x1, y1 = bx; lum = a.mean(2)
    door = ((lum > .62) & (a[..., 0] > a[..., 2] + .12)).astype(np.float32); keep = np.zeros_like(door); keep[y0:y1, x0:x1] = 1
    door = nd.zoom(nd.gaussian_filter(door * keep, .8), SS, order=1)
    ground = poly_mask([[(apex[0] - ln, apex[1]), (apex[0] + ln, apex[1]), (apex[0] + ln, apex[1] + ln), (apex[0] - ln, apex[1] + ln)]],
                       minus=skip, blur=3, scale=SS)
    return door, ground


def fx_door(arr, p, lt, cam, sid):
    door, ground = door_assets(FX[str(sid)]["img"], tuple(p["box"]), tuple(p["apex"]), p["len"], tuple(tuple(map(tuple, q)) for q in p["skip"]))
    o = 1 - ss((lt / DUR[sid] - .05) / .9)
    x0, y0, x1, y1 = (v * SS for v in p["box"])
    xs = np.arange(x0, x1, dtype=np.float32); edge = x0 + (x1 - x0) * o
    cover = np.clip((xs - edge) / (2 * SS) + .5, 0, 1)[None, :]
    reg = arr[y0:y1, x0:x1].astype(np.float32); f = 1 - .82 * door[y0:y1, x0:x1] * cover
    arr[y0:y1, x0:x1] = np.clip(reg * f[..., None], 0, 255)
    if o < .01: return
    ax, ay = (v * SS for v in p["apex"]); L = p["len"] * SS
    gx0, gy0, gx1, gy1 = int(ax - L), int(ay), int(ax + L), int(ay + L)
    ys, xs = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32); dx, dy = xs - ax, ys - ay; r = np.hypot(dx, dy) + 1e-3
    dang = np.abs((np.degrees(np.arctan2(dy, dx)) - p["dir"] + 180) % 360 - 180)
    w = np.clip((p["half"] * o - dang) / 4, 0, 1) * np.clip(1 - r / L, 0, 1) ** 1.6 * np.clip(r / (6 * SS), 0, 1) * ground[gy0:gy1, gx0:gx1]
    reg = arr[gy0:gy1, gx0:gx1].astype(np.float32)
    arr[gy0:gy1, gx0:gx1] = np.clip(reg + (.42 * o * w)[..., None] * np.array(rgb("#F2B84B"), np.float32), 0, 255)


@lru_cache(None)
def develop_assets(img, quad, first, last):
    a = image1x(img); mx = a.max(2); sat = (mx - a.min(2)) / (mx + 1e-6); lum = a.mean(2)
    q = poly_mask([quad], blur=1.2); gray = np.clip(1 - (sat - .12) * 4, 0, 1)
    paper = a[(q > .9) & (lum > np.percentile(lum[q > .9], 93)) & (gray > .9)].mean(0) * 255
    wf, wd = poly_mask([first], blur=22), poly_mask([last], blur=22)
    ys, xs = np.nonzero(q > .01); bb = (xs.min() * SS, ys.min() * SS, (xs.max() + 1) * SS, (ys.max() + 1) * SS)
    up = lambda m: nd.zoom(m, SS, order=1)[bb[1]:bb[3], bb[0]:bb[2]]
    blur = np.dstack([nd.gaussian_filter(a[..., c], 40) for c in range(3)]) * 255           # hides Dev's shape until his turn
    return bb, up(q * np.maximum(gray, wd)), up(wf), up(wd), up(lum), paper, np.dstack([up(blur[..., c]) for c in range(3)])


def fx_develop(arr, p, lt, cam, sid):
    (x0, y0, x1, y1), m, wf, wd, lum, paper, blur = develop_assets(FX[str(sid)]["img"], *(tuple(map(tuple, p[k])) for k in ("quad", "first", "last")))
    td = word_lt(sid, p["word"])
    d_bg, d_f, d_d = ss((lt - .1 * td) / (.75 * td)), ss(lt / (.55 * td)), ss((lt - .45 * td) / (.55 * td))
    d = np.clip(d_bg + (d_f - d_bg) * wf, 0, 1) ** (.6 + .8 * lum)
    reg = arr[y0:y1, x0:x1].astype(np.float32); hide = (wd * (1 - d_d))[..., None]
    base = reg + (blur - reg) * hide
    out = paper + (base - paper) * d[..., None]
    arr[y0:y1, x0:x1] = np.clip(reg + (out - reg) * m[..., None], 0, 255)


# ---------- effects drawn on the screen frame ----------
@lru_cache(None)
def ripple_mask(poly, cut): return poly_mask([poly], minus=cut, blur=5)


def ripple_list(p, lt):
    """(age, amplitude) of every live ripple; a 'loop' ripple carries on the last ripple of that scene."""
    hits = list(p["hits"])
    if p.get("loop"):
        q = next(f for f in FX[str(p["loop"])]["fx"] if f["type"] == "ripple"); hits.insert(0, q["hits"][0] - DUR[p["loop"]])
    rips = [(lt - h, AMP * math.exp(-(lt - h) / TAU) * min(1, (lt - h) / .06)) for h in hits if lt > h]
    return [(a, A) for a, A in rips if A > .12]


def fx_ripple(fr, p, lt, cam, sid):
    rips = ripple_list(p, lt)
    if not rips: return
    X, Y = p["at"]; R = max(V * a for a, _ in rips) + 3 * LAM
    x0, y0, x1, y1 = box(X - R, Y - R * KY, X + R + 1, Y + R * KY + 1, W, H)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32); dx, dy = xs - X, (ys - Y) / KY; r = np.hypot(dx, dy) + 1e-3
    disp = np.zeros_like(r); shade = np.zeros_like(r)
    for a, A in rips:
        env = A * np.exp(-((r - V * a) / (1.3 * LAM)) ** 2) / (1 + r / 350); ph = 2 * np.pi * (r - V * a) / LAM
        disp += env * np.sin(ph); shade += env * np.cos(ph)
    m = sample(ripple_mask(tuple(map(tuple, p["mask"])), tuple(tuple(map(tuple, q)) for q in p.get("cut", ()))), cam, x0, y0, x1, y1)
    disp *= m; shade *= m
    sx, sy = xs - disp * dx / r, ys - disp * dy * KY / r
    out = np.dstack([nd.map_coordinates(fr[..., c], [sy, sx], order=1, mode="nearest", output=np.float32) for c in range(3)])
    out = out * (1 + .03 * shade[..., None]) + 6 * np.clip(shade, 0, None)[..., None]
    fr[y0:y1, x0:x1] = np.clip(out, 0, 255)


def fx_bloom(fr, p, lt, cam, sid):
    a = lt - p["hit"]
    if a <= 0: return
    glow(fr, p["at"][0], p["at"][1], 14 + 60 * ss(a / 2.2), rgb("#8E1B14"), .45 * ss(a / .35) * (1 - .35 * ss(a / 2.5)), mode="over")


def drop_shape(x, y, r, L, col=rgb(RED), edge=None, hi=(255, 196, 186, 190)):
    arc = [(x + r * math.cos(math.radians(a)), y + r * math.sin(math.radians(a))) for a in np.linspace(-38, 218, 26)]
    return [("poly", arc + [(x, y - r - L)], col + (255,), edge, 1.0),
            ("ellipse", [(x - r * .55, y - r * .55), (x - r * .1, y + r * .05)], hi, None, 0)]


def fx_drop(fr, p, lt, cam, sid):
    X, Y = p["at"]; th, y0 = p["hit"], p["y0"]
    if lt < th:
        u = lt / th; y = y0 + (Y - y0) * (.35 * u + .65 * u * u); v = (Y - y0) * (.35 + 1.3 * u) / th
        shapes(fr, drop_shape(X, y, 13, 18 + v / FPS * .5, edge=rgb("#8E1B14") + (255,)), blur=.8)
        return
    a = lt - th
    if a < .38:
        rng = np.random.default_rng(sid)
        for ang, sp in zip(rng.uniform(-150, -30, 6), rng.uniform(220, 380, 6)):
            vx, vy = sp * math.cos(math.radians(ang)), sp * math.sin(math.radians(ang))
            x, y, rr = X + vx * a, Y + (vy * a + 900 * a * a) * KY, 4.2 * (1 - a / .45)
            shapes(fr, [("ellipse", [(x - rr, y - rr), (x + rr, y + rr)], rgb(RED) + (int(255 * (1 - ss(a / .38))),), None, 0)], blur=.7)


def fx_bokeh(fr, p, lt, cam, sid):
    rng = np.random.default_rng(p["seed"]); n = p["n"]; cols = [rgb(c) for c in ("#F2B84B", "#E3683A", "#5FA36B", "#4A7FD1")]
    for x0, y0, rr, vx, vy, al, ph, ci in zip(rng.uniform(0, W, n), rng.uniform(250, 1650, n), rng.uniform(36, 95, n), rng.uniform(-14, 14, n),
                                              rng.uniform(-24, -6, n), rng.uniform(.28, .5, n), rng.uniform(0, 6.3, n), rng.integers(0, 4, n)):
        x, y = x0 + vx * lt + 7 * math.sin(.7 * lt + ph), y0 + vy * lt
        bx = box(x - rr - 2, y - rr - 2, x + rr + 3, y + rr + 3, W, H)
        if bx[2] <= bx[0] or bx[3] <= bx[1]: continue
        ys, xs = np.mgrid[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32); d = np.hypot(xs - x, ys - y)
        a = (np.clip((rr - d) / 5, 0, 1) * (.8 + .2 * d / rr) * al * (.85 + .15 * math.sin(1.3 * lt + ph)))[..., None]
        reg = fr[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32)
        fr[bx[1]:bx[3], bx[0]:bx[2]] = np.clip(255 - (255 - reg) * (1 - a * np.array(cols[ci], np.float32) / 255), 0, 255)


def fx_drips(fr, p, lt, cam, sid):
    rng = np.random.default_rng(p["seed"]); k = cam[0]; liquid, edge = (236, 192, 182), (110, 36, 32, 220)
    for (tx, ty), per, ph in zip(p["tips"], rng.uniform(.55, .8, len(p["tips"])), rng.uniform(0, 1, len(p["tips"]))):
        u = ((lt + ph * per) % per) / per; x, y = scr(cam, tx, ty); _, fy = scr(cam, tx, p["floor"]); r = 2.3 * k
        if u < .45: shapes(fr, [("ellipse", [(x - r * u / .45, y - r * .4), (x + r * u / .45, y + 1.6 * r * u / .45)], liquid + (230,), edge, .8)], blur=.6)
        elif u < .75:
            v = (u - .45) / .3; yy = y + (fy - y) * v * v
            shapes(fr, drop_shape(x, yy, r, 2 * r + 10 * v, liquid, edge, (255, 235, 230, 200)), blur=.6)
        elif u < .95:
            v = (u - .75) / .2; rx = r + 7 * k * v
            shapes(fr, [("ellipse", [(x - rx, fy - rx * .3), (x + rx, fy + rx * .3)], None, liquid + (int(220 * (1 - v)),), 1.2)], blur=.6)


def plane_path(p, lt, cam, sid):
    """Paper plane from the photo's edge out of frame top right: (u, e, position, velocity) or None before the word."""
    tw = word_lt(sid, p["word"])
    if lt < tw: return None
    u = min((lt - tw) / max(DUR[sid] - tw, .3), 1.0); e = .45 * u + .55 * u * u
    S = scr(cam, *p["from"]); C = (S[0] + 60, S[1] - 330); E = (W + 170, -170)
    return u, e, [(1 - e) ** 2 * S[i] + 2 * (1 - e) * e * C[i] + e * e * E[i] for i in (0, 1)], \
        [2 * (1 - e) * (C[i] - S[i]) + 2 * e * (E[i] - C[i]) for i in (0, 1)]


def fx_plane(fr, p, lt, cam, sid):
    path = plane_path(p, lt, cam, sid)
    if not path: return
    u, e, pos, dv = path
    ang = math.atan2(dv[1], dv[0]); sc = 96 * (.7 + .6 * e) * ss(u / .1 + .2)
    ca, sa = math.cos(ang), math.sin(ang)
    tr = lambda q: [(pos[0] + sc * (x * ca - y * sa), pos[1] + sc * (x * sa + y * ca)) for x, y in q]
    nose, back, fold, low = (1.0, 0.0), (-0.95, -0.62), (-0.38, 0.06), (-0.66, 0.52)
    ink = rgb(RED) + (255,)
    shapes(fr, [("poly", tr([nose, fold, low]), rgb("#DCCFB8") + (255,), ink, 2.6),
                ("poly", tr([nose, back, fold]), rgb(CREAM) + (255,), ink, 2.6),
                ("line", tr([nose, fold]), ink, None, 2.2)], blur=.7)


@lru_cache(None)
def leaves_mask(img, cx, cy):
    a = image1x(img); lum = a.mean(2); ys, xs = np.mgrid[0:IH, 0:IW].astype(np.float32)
    rho = np.hypot((xs - cx) / 330, (ys - cy) / 640); per = np.clip((rho - .62) / .35, 0, 1)
    sharp = nd.gaussian_filter(np.hypot(nd.sobel(lum, 0), nd.sobel(lum, 1)), 4)
    m = per * np.clip((.5 - lum) / .25, 0, 1) * np.clip((.35 - sharp) / .25, 0, 1)
    return nd.gaussian_filter(m, 9)


def fx_leaves(fr, p, lt, cam, sid):
    cx, cy = p["center"]; m = sample(leaves_mask(FX[str(sid)]["img"], cx, cy), cam, 0, 0, W, H)
    k = cam[0]; sw = FX[str(sid)]["cam"]["sway"]; A = p["amp"] * k * ss(lt / (.75 * DUR[sid]))
    par = (1.2 * k * sw * math.sin(2 * math.pi * .31 * lt), .72 * k * sw * math.sin(2 * math.pi * .19 * lt + 1.3))
    Cx, Cy = scr(cam, cx, cy); ys, xs = np.mgrid[0:H, 0:W].astype(np.float32); dx, dy = xs - Cx, ys - Cy; r = np.hypot(dx, dy) + 1e-3
    sx, sy = xs - m * (A * dx / r + par[0]), ys - m * (A * dy / r + par[1])
    fr[:] = np.dstack([nd.map_coordinates(fr[..., c], [sy, sx], order=1, mode="nearest") for c in range(3)])


def fx_water(fr, p, lt, cam, sid):
    ex, ey, rx, ry = p["ellipse"]; (X0, Y0), (X1, Y1) = scr(cam, ex - rx, ey - ry), scr(cam, ex + rx, ey + ry)
    x0, y0, x1, y1 = box(X0 - 4, Y0 - 4, X1 + 4, Y1 + 4, W, H)
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32); k = cam[0]
    u, v = (xs - (X0 + X1) / 2) / ((X1 - X0) / 2), (ys - (Y0 + Y1) / 2) / ((Y1 - Y0) / 2)
    m = np.clip((1 - np.hypot(u, v)) / .25, 0, 1); a = p["amp"] * k * m
    sx = xs + a * np.sin(2 * np.pi * (ys / (9 * k) + .55 * lt)); sy = ys + .5 * a * np.sin(2 * np.pi * (xs / (26 * k) - .35 * lt) + 1)
    fr[y0:y1, x0:x1] = np.dstack([nd.map_coordinates(fr[..., c], [sy, sx], order=1, mode="nearest") for c in range(3)])


SRC_FX = {"bulbs": fx_bulbs, "glow": fx_glow, "cap": fx_cap, "cut": fx_cut, "door": fx_door, "develop": fx_develop}
SCR_FX = {"ripple": fx_ripple, "bloom": fx_bloom, "drop": fx_drop, "bokeh": fx_bokeh, "drips": fx_drips, "plane": fx_plane,
          "leaves": fx_leaves, "water": fx_water}


# ---------- text ----------
def disp(raw):
    t = raw.strip(".,:;!?«»—\"")
    return re.sub(r"([oOgG])'", "\\1ʻ", t).replace("'", "ʼ")


@lru_cache(None)
def text_img(txt, size, color, maxw, stroke=5, shadow=.55):
    font = ImageFont.truetype(FONT, size)
    while font.getlength(max(txt.split("\n"), key=font.getlength)) > maxw: size -= 3; font = ImageFont.truetype(FONT, size)
    lines = txt.split("\n"); lh = int(size * 1.12); w = int(max(font.getlength(l) for l in lines)) + 80; h = lh * len(lines) + int(size * .6) + 60
    def layer(fill, st):
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        for n, l in enumerate(lines): d.text((w / 2, 30 + size + n * lh), l, font=font, fill=fill, anchor="ms", stroke_width=st, stroke_fill=rgb(INK))
        return np.asarray(im.convert("RGBa"), np.float32) / 255
    sh = layer(rgb(INK), stroke + 3); sh = nd.shift(nd.gaussian_filter(sh, (9, 9, 0)), (7, 0, 0), order=1) * shadow
    fg = layer(rgb(color), stroke)
    out = fg + sh * (1 - fg[..., 3:])
    return out, 30 + size                                                      # premultiplied RGBA, baseline y in the image


def put(fr, img_base, cx, base_y, alpha=1.0):
    img, by = img_base; h, w = img.shape[:2]; x0, y0 = int(round(cx - w / 2)), int(round(base_y - by))
    bx = box(x0, y0, x0 + w, y0 + h, W, H); a = img[bx[1] - y0:bx[3] - y0, bx[0] - x0:bx[2] - x0] * alpha
    reg = fr[bx[1]:bx[3], bx[0]:bx[2]].astype(np.float32)
    fr[bx[1]:bx[3], bx[0]:bx[2]] = np.clip(reg * (1 - a[..., 3:]) + a[..., :3] * 255, 0, 255)


def wrap(t, n=2):
    w = t.split()
    if len(t) < 18: return t
    cut = min(range(1, len(w)), key=lambda i: abs(len(" ".join(w[:i])) - len(" ".join(w[i:]))))
    return " ".join(w[:cut]) + "\n" + " ".join(w[cut:])


SUBS = []
for i, w in enumerate(WORDS):
    nxt = WORDS[i + 1]["s"] if i + 1 < len(WORDS) else T["duration"]
    off = nxt if nxt - w["e"] < .6 else w["e"] + .35
    SUBS.append((round(w["s"] * FPS), round(off * FPS), disp(w["raw"])))
SUB_Y, TOP_Y = 1450, 300


def overlays(fr, fi, sid, lt):
    t = TEXT.get(sid)
    if t:
        a = 1.0 if (sid == IDS[0] or lt >= .15) else ss(lt / .15)
        put(fr, text_img(wrap(t), 84, CREAM, 900, 4, .5), W / 2, TOP_Y, a * ss((DUR[sid] - lt) / .25 + 1 / FPS))
    for f0, f1, txt in SUBS:
        if f0 <= fi < f1:
            put(fr, text_img(txt, 118, RED if norm(txt) in ("feruzani", "dev", "yuboring") else "#FFFFFF", 860), W / 2, SUB_Y)


def scene_of(fi): return next(i for i in reversed(IDS) if F0[i] <= fi)


def frame(fi):
    sid = scene_of(fi); sc = FX[str(sid)]; lt = (fi - F0[sid]) / FPS; cam = camera(sid, lt); k, cx, cy = cam
    arr = source(sc["img"]); fxs = sc.get("fx", [])
    if any(f["type"] in SRC_FX for f in fxs):
        arr = arr.copy()
        for f in fxs:
            if f["type"] in SRC_FX: SRC_FX[f["type"]](arr, f, lt, cam, sid)
    co = (SS / k, 0, SS * (cx - W / 2 / k), 0, SS / k, SS * (cy - H / 2 / k))
    fr = np.array(Image.fromarray(arr).transform((W, H), Image.AFFINE, co, Image.BILINEAR))
    for f in fxs:
        if f["type"] in SCR_FX: SCR_FX[f["type"]](fr, f, lt, cam, sid)
    overlays(fr, fi, sid, lt)
    return fr


def segment(sid):
    out = f"{B}/seg/{sid:02d}.mp4"
    if os.path.exists(out + ".ok"): return sid, 0.0
    t0 = time.time()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for fi in range(F0[sid], F1[sid]): p.stdin.write(frame(fi).tobytes())
    p.stdin.close(); p.wait(); open(out + ".ok", "w").close()
    with open(f"{B}/render.log", "a") as lg: lg.write(f"scene {sid}: {F1[sid] - F0[sid]} frames {time.time() - t0:.1f}s\n")
    return sid, time.time() - t0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stills":
        os.makedirs(f"{B}/stills", exist_ok=True)
        for a in sys.argv[2:]:
            fi = min(round(float(a) * FPS), T["frames"] - 1)
            Image.fromarray(frame(fi)).save(f"{B}/stills/{fi:04d}_s{scene_of(fi):02d}.png")
    elif cmd == "render":
        os.makedirs(f"{B}/seg", exist_ok=True)
        ids = [int(x) for x in sys.argv[2:]] or IDS
        for i in ids:
            if sys.argv[2:]:
                for f in (f"{B}/seg/{i:02d}.mp4", f"{B}/seg/{i:02d}.mp4.ok"):
                    if os.path.exists(f): os.remove(f)
        with Pool(os.cpu_count()) as pool:
            for sid, dt in pool.imap_unordered(segment, sorted(ids, key=lambda i: -DUR[i])): print(f"scene {sid} done {dt:.1f}s", flush=True)
    elif cmd == "join":
        with open(f"{B}/seg/list.txt", "w") as f: f.writelines(f"file '{i:02d}.mp4'\n" for i in IDS)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{B}/seg/list.txt", "-c", "copy", f"{B}/video.mp4"], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{B}/video.mp4", "-i", f"{B}/mix.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", f"{ROOT}/g_alati_ishlar_6_tomchi.mp4"], check=True)
