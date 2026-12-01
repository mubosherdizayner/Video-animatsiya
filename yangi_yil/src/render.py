"""Yangi yil 2004 — data-driven renderer: scenes from spec.json, one generic scene renderer.
usage: render.py IN_DIR COMP_DIR BUILD_DIR [keys | video]"""
import sys, os, json, math, subprocess, numpy as np
from functools import lru_cache
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN, COMP, BUILD = sys.argv[1:4]
SPEC = json.load(open(f"{ROOT}/spec.json"))
W, H, FPS, N = 1080, 1920, 30, 1875
SW, SH = 756, 1344                  # source image size
WW, WH = 1296, 2304                 # working size = 1.2x cover of 1080x1920
K = WW / SW
FONT = f"{ROOT}/fonts/Nunito-Bold.ttf"
EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
ACC, TXT, PLATE = hexc(SPEC["style"]["accent"]), hexc(SPEC["style"]["text"]), hexc(SPEC["style"]["plate"])
FILES = dict(enumerate([
    "Child_hand_touching_frosted_window_5dabc128.jpg", "Boy_and_grandmother_in_room_082cd098.jpg",
    "Family_walking_in_winter_bazaar_2da12019.jpg", "Market_seller_handing_mandarin_t#U2026_8b417f94.jpg",
    "Snowy_bazaar_New_Year_goods_af4ca373.jpg", "Family_shopping_at_winter_bazaar_71364f50.jpg", None,
    "Family_decorating_Christmas_tree#U2026_8fa28aad.jpg", None, None, None,
    "Children_preparing_fruit_at_table_62ce75a6.jpg", None, "Family_gathering_in_living_room_d50a61b7.jpg",
    "Family_celebrating_in_living_room_41c3d731.jpg", "Grandfather_and_boy_in_room_c4be4a17.jpg",
    "Family_celebrating_New_Year_indoors_3d11d6b6.jpg", "Family_celebrating_winter_holida#U2026_21f1fb5c.jpg",
    "Children_sitting_in_dark_room_f2d5bd0b.jpg", "Woman_lighting_candle_in_room_f73bec51.jpg",
    "Family_gathering_by_candlelight_#U2026_deccd7bf.jpg", "Father_and_children_lighting_spa#U2026_85bbbcd6.jpg",
    "Family_gathering_by_candlelight_#U2026_622a6eca.jpg", "Man_touching_frosted_window_36f6d882.jpg"], 1))

ELL = lambda cx, cy, a, b: [[(cx + a * math.cos(-math.pi / 2 - 2 * math.pi * u / 48), cy + b * math.sin(-math.pi / 2 - 2 * math.pi * u / 48)) for u in range(49)]]
# camera: z=(z0,z1) zoom about focus f, or c=(start,end) centre path at constant zoom; e=easing
P = {
    1: dict(z=(1.0, 1.06), f=(380, 660), frost=dict(R=20, tint=0.22, digits=[(ELL(306, 663, 39, 96), 0.4, 0.65), (ELL(435, 662, 49, 97), 0.8, 1.05),
            ([[(577, 552), (522, 680), (642, 675)], [(602, 600), (602, 752)]], 1.2, 1.6)]), glints=dict(box=(60, 90, 700, 1150), skip=(100, 520, 680, 800), n=14)),
    2: dict(z=(1.10, 1.0), f=(330, 560), dips=dict(frames=[108, 109, 112, 113], gain=0.55)),
    3: dict(z=(1.10, 1.10), c=((330, 672), (426, 672)), spots=dict(amp=0.05, size=31, box=(0, 0, 756, 620), hz=0.9)),
    4: dict(z=(1.0, 1.07), f=(300, 735)),
    5: dict(z=(1.10, 1.10), c=((426, 700), (330, 700)), glints=dict(box=(0, 600, 420, 1100), n=10, neutral=True)),
    6: dict(z=(1.10, 1.10), c=((330, 760), (300, 610))),
    7: dict(z=(1.08, 1.08), c=((430, 690), (396, 730))),
    8: dict(z=(1.10, 1.10), c=((400, 760), (470, 560))),
    9: dict(z=(1.0, 1.08), f=(330, 830)),
    10: dict(z=(1.0, 1.08), f=(340, 940)),
    11: dict(z=(1.10, 1.10), c=((340, 700), (416, 700))),
    12: dict(z=(1.0, 1.08), f=(225, 745)),
    13: dict(z=(1.0, 1.03), f=(240, 760), dips=dict(frames=[936, 937, 940, 941], gain=0.35, warm=True)),
    14: dict(z=(1.0, 1.18), f=(283, 1050), e="io"),
    15: dict(z=(1.0, 1.04), f=(385, 800)),
    16: dict(z=(1.12, 1.12), c=((612, 733), (465, 506)), glow=dict(screen=(520, 640, 720, 820), blob=None)),
    17: dict(z=(1.0, 1.08), f=(447, 382), glow=dict(screen=(560, 590, 700, 720), blob=(330, 830, 230, 200))),
    18: dict(z=(1.0, 1.08), f=(670, 1040)),
    19: dict(z=(1.0, 1.03), f=(378, 700), dot=dict(box=(520, 560, 740, 800), end=46.5)),
    20: dict(z=(1.08, 1.0), f=(469, 903), spread=dict(box=(380, 780, 560, 980), full=48.6)),
    21: dict(z=(1.10, 1.10), c=((330, 690), (426, 690))),
    22: dict(z=(1.0, 1.05), f=(378, 620), sparks=dict(box=(150, 450, 650, 820)),
             fireworks=dict(rect=(290, 302, 562, 688), t=[52.8, 53.6, 54.3])),
    23: dict(z=(1.0, 1.05), f=(378, 750), freeze=56.2),
    24: dict(z=(1.0, 1.05), f=(380, 640), xfade=0.5, frost=dict(R=22, tint=0.2, digits=[([[(550, 510), (505, 610), (612, 598)], [(575, 553), (571, 672)]], 58.0 - 57.5, 58.4 - 57.5, [(553, 515), (508, 606), (574, 600), (575, 553)])]),
             tip=(575, 676)),
}
SCENES = []
for s in SPEC["scenes"]:
    a, b = (float(v) for v in s["time"].replace(" s", "").split("-"))
    SCENES.append(dict(s, t0=a, f0=round(a * FPS), f1=round(b * FPS), **P[s["id"]]))
SNOW, TWINK, CANDLE = SPEC["style"]["snow"], SPEC["style"]["twinkle"], SPEC["style"]["candle_flicker"]

smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
ease = lambda u, kind=None: smooth(u) if kind == "io" else 0.55 * u + 0.45 * smooth(u)
lum = lambda a: a[..., 0] * 0.3 + a[..., 1] * 0.59 + a[..., 2] * 0.11


def noise1(t, seed, freqs=(2.3, 5.1, 9.7)):
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(freqs))
    return sum(w * math.sin(2 * math.pi * f * t + p) for w, f, p in zip((0.55, 0.3, 0.15), freqs, ph))


# ---------------------------------------------------------------- per-scene resources
@lru_cache(maxsize=2)
def scene_res(sid):
    sc = SCENES[sid - 1]
    comp = FILES[sid] is None
    if comp:
        img = np.asarray(Image.open(f"{COMP}/kadr_{sid:02d}.png").convert("RGB"))
        layers = []
        for l in json.load(open(f"{COMP}/kadr_{sid:02d}.json"))["layers"]:
            im = Image.open(f"{COMP}/{l['img']}").convert("RGBa")
            static = all(k[1:] == [0, 0, 1] for k in l["keys"]) and not ("bob" in l or "hop" in l)
            layers.append(dict(l, im=im, rgba=im.convert("RGBA"), static=static))
    else:
        img = np.asarray(Image.open(f"{IN}/{FILES[sid]}").convert("RGB").resize((WW, WH), Image.LANCZOS))
        layers = []
    r = dict(img=img, layers=layers)
    f = img.astype(np.float32) / 255
    if "frost" in sc: r["frost"] = frost_prep(f, sc["frost"])
    if "glints" in sc: r["glints"] = glint_points(f, **sc["glints"])
    if "spots" in sc or sid in TWINK: r["spots"] = spot_prep(f, **sc.get("spots", dict(amp=0.10, size=15)))
    if sc.get("dips", {}).get("warm"):
        r["warm"] = np.clip((f[..., 0] - f[..., 2] - 0.15) * 4, 0, 1) * np.clip((lum(f) - 0.3) * 4, 0, 1)
    if "glow" in sc: r["glow"] = glow_prep(f, **sc["glow"])
    for key in ("dot", "spread"):
        if key in sc: r[key] = brightest(f, sc[key]["box"], 1)[0]
    if "sparks" in sc: r["sparks"] = sparks_prep(brightest(f, sc["sparks"]["box"], 2, sep=80))
    return r


def brightest(f, box, n, sep=0):
    x0, y0, x1, y1 = (int(v * K) for v in box)
    L = ndi.gaussian_filter(lum(f[y0:y1, x0:x1]), 2)
    pts = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(L), L.shape)
        pts.append(((x + x0) / K, (y + y0) / K))
        yy, xx = np.ogrid[:L.shape[0], :L.shape[1]]
        L[(yy - y) ** 2 + (xx - x) ** 2 < (sep * K) ** 2] = -1
    return pts


def frost_prep(f, cfg):
    """Frosted copy + per-pixel stroke progress for each hidden digit."""
    R, out = cfg["R"] * K, []
    rng = np.random.default_rng(4)
    for strokes, ta, tb, *fill in cfg["digits"]:
        pts = np.array([p for s in strokes for p in s], np.float32) * K
        x0, y0 = (pts.min(0) - R - 8).astype(int)
        x1, y1 = (pts.max(0) + R + 8).astype(int)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        best, prog, total = np.full(xx.shape, 1e9, np.float32), np.zeros(xx.shape, np.float32), 0.0
        segs = [(np.array(a) * K, np.array(b) * K) for s in strokes for a, b in zip(s[:-1], s[1:])]
        lens = [np.hypot(*(b - a)) for a, b in segs]
        for (a, b), ln in zip(segs, lens):
            d = b - a
            u = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / (ln * ln), 0, 1)
            dist = np.hypot(xx - a[0] - u * d[0], yy - a[1] - u * d[1])
            m = dist < best
            best[m], prog[m] = dist[m], (total + u * ln)[m]
            total += ln
        sub = f[y0:y1, x0:x1]
        skin = np.clip((sub[..., 0] - sub[..., 2] - 0.18) * 8, 0, 1) * (sub[..., 0] > 0.45)
        w = np.clip((R + 6 - best) / 8, 0, 1)
        if fill:
            fm = Image.new("L", (x1 - x0, y1 - y0)); ImageDraw.Draw(fm).polygon([(x * K - x0, y * K - y0) for x, y in fill[0]], fill=255)
            w = np.maximum(w, np.asarray(fm, np.float32) / 255)
        w = ndi.gaussian_filter(w, 3) * (1 - ndi.gaussian_filter(skin, 2))
        m = 140
        X0, Y0 = max(x0 - m, 0), max(y0 - m, 0)
        valid = np.ones((y1 + m - Y0, x1 + m - X0), np.float32)
        valid[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = 1 - ndi.binary_dilation(w > 0.02, iterations=4)
        reg = f[Y0:Y0 + valid.shape[0], X0:X0 + valid.shape[1]]
        valid = valid[:reg.shape[0], :reg.shape[1]]
        inp = ndi.gaussian_filter(reg * valid[..., None], (45, 45, 0)) / np.maximum(ndi.gaussian_filter(valid, 45), 1e-6)[..., None]
        inp = inp[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
        frosted = inp * (1 - cfg["tint"]) + cfg["tint"] * np.array([0.95, 0.96, 0.98]) + ndi.gaussian_filter(rng.standard_normal(w.shape), 1.2)[..., None] * 0.03
        out.append(dict(box=(x0, y0, x1, y1), s=prog / total, w=w[..., None], frosted=frosted, ta=ta, tb=tb))
    return out


def glint_points(f, box, n, skip=None, neutral=False):
    x0, y0, x1, y1 = (int(v * K) for v in box)
    L = lum(f)
    th = L - ndi.grey_opening(L, size=25)
    sat = f.max(-1) - f.min(-1)
    score = th * (L > 0.8) * ((sat < 0.18) if neutral else 1)
    loc = (score == ndi.maximum_filter(score, size=int(60 * K))) & (score > 0.04)
    pts = [(x, y) for y, x in zip(*np.nonzero(loc)) if x0 <= x < x1 and y0 <= y < y1
           and not (skip and skip[0] * K <= x < skip[2] * K and skip[1] * K <= y < skip[3] * K)]
    pts.sort(key=lambda p: -score[p[1], p[0]])
    rng = np.random.default_rng(7)
    return [(x, y, rng.uniform(0.6, 1.4), rng.uniform(0, 1)) for x, y in pts[:n]]


@lru_cache(maxsize=1)
def star_sprite(r=18):
    s = 4 * r + 1
    yy, xx = (np.mgrid[0:s, 0:s] - 2 * r).astype(np.float32)
    rays = np.exp(-(xx / (r * 0.9)) ** 2 - (yy / 1.3) ** 2) + np.exp(-(yy / (r * 0.9)) ** 2 - (xx / 1.3) ** 2)
    core = np.exp(-(xx ** 2 + yy ** 2) / (2 * 2.2 ** 2))
    return np.clip(rays * 0.6 + core, 0, 1.2)


def spot_prep(f, amp, size, box=None, hz=1.3):
    L = lum(f)
    th = L - ndi.grey_opening(L, size=size)
    m = (th > 0.10) & (L > 0.62) & (f[..., 0] - f[..., 2] > 0.06)
    if box:
        bm = np.zeros_like(m); bm[int(box[1] * K):int(box[3] * K), int(box[0] * K):int(box[2] * K)] = 1; m &= bm
    lab, n = ndi.label(m)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    lab[np.isin(lab, np.nonzero((sizes < 3) | (sizes > (size * 1.6) ** 2))[0] + 1)] = 0
    labd = ndi.grey_dilation(lab, size=5)
    w = ndi.gaussian_filter((lab > 0).astype(np.float32), 1.2)
    w = np.clip(w / max(w.max(), 1e-6) * 1.6, 0, 1) * (labd > 0)
    idx = np.nonzero(w.ravel() > 0.03)[0]
    rng = np.random.default_rng(11)
    ph, fr = rng.uniform(0, 1, labd.max() + 1), rng.uniform(0.7, 1.3, labd.max() + 1) * hz
    return dict(idx=idx, w=w.ravel()[idx], lab=labd.ravel()[idx], ph=ph, fr=fr, amp=amp)


def glow_prep(f, screen, blob):
    x0, y0, x1, y1 = (int(v * K) for v in screen)
    m = np.zeros(f.shape[:2], np.float32)
    m[y0:y1, x0:x1] = np.clip((lum(f[y0:y1, x0:x1]) - 0.35) * 4, 0, 1)
    m = np.clip(m + ndi.gaussian_filter(m, 30 * K) * 2.5, 0, 1)
    if blob:
        yy, xx = np.ogrid[:f.shape[0], :f.shape[1]]
        m = np.maximum(m, np.exp(-((xx - blob[0] * K) / (blob[2] * K)) ** 2 - ((yy - blob[1] * K) / (blob[3] * K)) ** 2) * 0.9)
    return m


def sparks_prep(tips, rate=70, t0=51.5, t1=55.0):
    rng = np.random.default_rng(22)
    out = []
    for k, (x, y) in enumerate(tips):
        n = int((t1 - t0) * rate)
        b = np.sort(rng.uniform(t0, t1, n))
        ang = rng.uniform(0, 2 * np.pi, n); sp = rng.uniform(35, 120, n)
        out.append(dict(x=x, y=y, b=b, vx=np.cos(ang) * sp, vy=np.sin(ang) * sp - 25, life=rng.uniform(0.18, 0.5, n), r=rng.uniform(0.7, 1.5, n)))
    return out


# ---------------------------------------------------------------- shared output-space overlays
@lru_cache(maxsize=1)
def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2)
    return (1 - 0.24 * np.clip(r, 0, 1.4) ** 2.4)[..., None], (1 - 0.5 * np.clip(r, 0, 1.4) ** 2.0)[..., None]


@lru_cache(maxsize=1)
def grain():
    rng = np.random.default_rng(1)
    return [ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 0.6).astype(np.float16) * 0.022 for _ in range(8)]


def snow(out, t, seed, dim=1.0):
    rng = np.random.default_rng(100 + seed)
    for near, n, rr, v, al in ((0, 90, (1.4, 2.6), (60, 95), (0.45, 0.75)), (1, 34, (3.2, 6.0), (130, 190), (0.55, 0.85))):
        x0, y0 = rng.uniform(0, W, n), rng.uniform(0, H, n)
        r, vy, a, ph = rng.uniform(*rr, n), rng.uniform(*v, n), rng.uniform(*al, n), rng.uniform(0, 6.28, n)
        wind = 18 + 14 * near
        ys = (y0 + vy * t) % (H + 40) - 20
        xs = (x0 + wind * t + 10 * np.sin(0.9 * t + ph)) % (W + 40) - 20
        for x, y, rad, aa in zip(xs, ys, r, a):
            s = int(math.ceil(rad * 3)) * 2 + 3
            ix, iy = int(x) - s // 2, int(y) - s // 2
            X0, Y0, X1, Y1 = max(ix, 0), max(iy, 0), min(ix + s, W), min(iy + s, H)
            if X1 <= X0 or Y1 <= Y0: continue
            yy, xx = np.mgrid[Y0:Y1, X0:X1]
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (rad * 0.55) ** 2)) * aa * dim
            o = out[Y0:Y1, X0:X1]
            o += (np.array([0.95, 0.97, 1.0], np.float32) - o) * g[..., None]


# ---------------------------------------------------------------- camera
def camera(sc, t):
    u = np.clip((t - sc["t0"]) / ((sc["f1"] - sc["f0"]) / FPS), 0, 1)
    if sc.get("freeze"): u = min(u, (sc["freeze"] - sc["t0"]) / 2.5)
    e = float(ease(u, sc.get("e")))
    z = sc["z"][0] + (sc["z"][1] - sc["z"][0]) * e
    if "c" in sc:
        (ax, ay), (bx, by) = sc["c"]
        cx, cy = ax + (bx - ax) * e, ay + (by - ay) * e
    else:
        fx, fy = sc["f"]
        cx, cy = fx + (SW / 2 - fx) / z, fy + (SH / 2 - fy) / z
    hw, hh = SW / 2 / z, SH / 2 / z
    return z, min(max(cx, hw), SW - hw), min(max(cy, hh), SH - hh)


def to_screen(cam, x, y):
    z, cx, cy = cam
    return W / 2 + (x - cx) * K * z / 1.2, H / 2 + (y - cy) * K * z / 1.2


def warp(img_u8, cam):
    z, cx, cy = cam
    s = 1.2 / z
    co = (s, 0, cx * K - W / 2 * s, 0, s, cy * K - H / 2 * s)
    return Image.fromarray(img_u8).transform((W, H), Image.AFFINE, co, Image.BICUBIC)


# ---------------------------------------------------------------- source-space frame
def layer_pos(l, tau):
    keys = l["keys"]
    for i in range(len(keys) - 1):
        (ta, *a), (tb, *b) = keys[i], keys[i + 1]
        if tau <= tb or i == len(keys) - 2:
            u = float(smooth((tau - ta) / max(tb - ta, 1e-6)))
            dx, dy, ds = (p + (q - p) * u for p, q in zip(a, b))
            break
    if "bob" in l:
        amp, hz, ph = l["bob"]; dy += amp * math.sin(2 * math.pi * (hz * tau + ph))
    if "hop" in l:
        amp, hz = l["hop"]; dy -= amp * abs(math.sin(math.pi * hz * tau))
    return dx * K, dy * K, ds


def source_frame(sc, r, t):
    tau = t - sc["t0"]
    img = r["img"]
    if r["layers"]:
        fr = Image.fromarray(img).convert("RGBA")
        for l in r["layers"]:
            if l["static"]:
                fr.alpha_composite(l["rgba"], (max(l["x"], 0), max(l["y"], 0)), (max(-l["x"], 0), max(-l["y"], 0)))
                continue
            dx, dy, ds = layer_pos(l, tau)
            im = l["im"]
            ax, ay = l["x"] + im.width / 2, l["y"] + im.height
            x0, y0 = int(math.floor(l["x"] + dx + im.width / 2 * (1 - ds))) - 2, int(math.floor(l["y"] + dy + im.height * (1 - ds))) - 2
            bw, bh = int(im.width * ds) + 5, int(im.height * ds) + 5
            co = (1 / ds, 0, (x0 - ax - dx) / ds + im.width / 2, 0, 1 / ds, (y0 - ay - dy) / ds + im.height)
            piece = im.transform((bw, bh), Image.AFFINE, co, Image.BICUBIC)
            fr.alpha_composite(piece.convert("RGBA"), (max(x0, 0), max(y0, 0)), (max(-x0, 0), max(-y0, 0)))
        img = np.asarray(fr.convert("RGB"))
    img = img.copy()
    if "frost" in r:
        for d in r["frost"]:
            if tau >= d["tb"]: continue
            p = np.clip((tau - d["ta"]) / (d["tb"] - d["ta"]), 0, 1) * 1.14 - 0.07
            x0, y0, x1, y1 = d["box"]
            reveal = np.clip((p - d["s"]) / 0.07 + 0.5, 0, 1)[..., None]
            hide = d["w"] * (1 - reveal)
            sub = img[y0:y1, x0:x1].astype(np.float32) / 255
            img[y0:y1, x0:x1] = (np.clip(sub * (1 - hide) + d["frosted"] * hide, 0, 1) * 255 + 0.5).astype(np.uint8)
    if "spots" in r:
        s = r["spots"]
        flat = img.reshape(-1, 3)
        g = 1 + s["amp"] * s["w"] * np.sin(2 * np.pi * (s["fr"][s["lab"]] * t + s["ph"][s["lab"]]))
        flat[s["idx"]] = np.clip(flat[s["idx"]] * g[:, None] + 0.5, 0, 255).astype(np.uint8)
    if "warm" in r and round(t * FPS) in sc["dips"]["frames"]:
        img = (img * (1 - (1 - sc["dips"]["gain"]) * r["warm"][..., None]) + 0.5).astype(np.uint8)
    if "glow" in r:
        g = 1 + 0.06 * noise1(t, sc["id"], (3.1, 7.7, 13.3)) * r["glow"]
        img = np.clip(img * g[..., None] + 0.5, 0, 255).astype(np.uint8)
    add = []
    if "glints" in r:
        st = star_sprite()
        for x, y, fr_, ph in r["glints"]:
            a = max(0.0, math.sin(2 * math.pi * (fr_ * tau + ph))) ** 4 * 0.9
            if a > 0.01: add.append((st * a, x, y, np.array([1.0, 1.0, 1.0])))
    if "dot" in r and t < sc["dot"]["end"]:
        k = (sc["dot"]["end"] - t) / (sc["dot"]["end"] - 45.0)
        add.append((glow_sprite(max(1, int(30 * K * k))), r["dot"][0] * K, r["dot"][1] * K, np.array([0.75, 0.85, 1.0]) * (0.4 + 0.6 * k)))
    if "sparks" in r:
        for tip in r["sparks"]:
            alive = (tip["b"] <= t) & (t < tip["b"] + tip["life"])
            for b, vx, vy, life, rad in zip(tip["b"][alive], tip["vx"][alive], tip["vy"][alive], tip["life"][alive], tip["r"][alive]):
                age = t - b
                for back in (0.0, 0.012, 0.024):
                    a_ = max(age - back, 0)
                    px, py = tip["x"] + vx * a_, tip["y"] + vy * a_ + 60 * a_ * a_
                    add.append((dot_sprite(round(rad * K, 1)) * (1 - age / life) * (1 - back * 25), px * K, py * K, np.array([1.0, 0.85, 0.45])))
            add.append((glow_sprite(int(14 * K)) * (0.55 + 0.15 * math.sin(t * 37 + tip["x"])), tip["x"] * K, tip["y"] * K, np.array([1.0, 0.8, 0.45])))
    if add:
        f = img.astype(np.float32) / 255
        for spr, x, y, col in add:
            s = spr.shape[0]
            ix, iy = int(round(x)) - s // 2, int(round(y)) - s // 2
            X0, Y0, X1, Y1 = max(ix, 0), max(iy, 0), min(ix + s, WW), min(iy + s, WH)
            if X1 > X0 and Y1 > Y0:
                sub = spr[Y0 - iy:Y1 - iy, X0 - ix:X1 - ix, None] * col
                f[Y0:Y1, X0:X1] = 1 - (1 - f[Y0:Y1, X0:X1]) * (1 - np.clip(sub, 0, 1))
        img = (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
    if "fireworks" in sc:
        e, k = 0.0, 0
        for i, tf in enumerate(sc["fireworks"]["t"]):
            dt = t - tf
            v = 0.0 if dt < 0 else dt / 0.05 if dt < 0.05 else math.exp(-(dt - 0.05) / 0.35)
            if v > e: e, k = v, i
        if e > 0.005:
            col = np.array([(1.0, 0.55, 0.75), (0.5, 1.0, 0.8), (1.0, 0.85, 0.45)][k], np.float32)
            m = fw_mask(sc["id"])
            img = np.clip(img + (m[..., None] * col * e * 0.2 * 255), 0, 255).astype(np.uint8)
    if "spread" in r and t < sc["spread"]["full"]:
        u = (t - sc["t0"]) / (sc["spread"]["full"] - sc["t0"])
        yy, xx = np.ogrid[:WH, :WW]
        d = np.sqrt((xx - r["spread"][0] * K) ** 2 + (yy - r["spread"][1] * K) ** 2) / (WH * 0.95)
        m = smooth((u * 1.25 - d) / 0.25)
        img = (img * (0.4 + 0.6 * m)[..., None] + 0.5).astype(np.uint8)
    return img


@lru_cache(maxsize=None)
def glow_sprite(rad):
    yy, xx = (np.mgrid[0:4 * rad + 1, 0:4 * rad + 1] - 2 * rad).astype(np.float32)
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * (rad * 0.5) ** 2))


@lru_cache(maxsize=None)
def dot_sprite(rad):
    s = int(math.ceil(rad * 4)) * 2 + 1
    yy, xx = (np.mgrid[0:s, 0:s] - s // 2).astype(np.float32)
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * (rad * 0.6) ** 2))


@lru_cache(maxsize=1)
def fw_mask(sid):
    x0, y0, x1, y1 = (int(v * K) for v in SCENES[sid - 1]["fireworks"]["rect"])
    m = np.zeros((WH, WW), np.float32); m[y0:y1, x0:x1] = 1
    return np.clip(ndi.gaussian_filter(m, 30) + ndi.gaussian_filter(m, 160) * 0.5, 0, 1)


# ---------------------------------------------------------------- end text and icons
@lru_cache(maxsize=None)
def font(sz): return ImageFont.truetype(FONT, sz)


@lru_cache(maxsize=None)
def emoji_img(ch, h):
    f = ImageFont.truetype(EMOJI, 109)
    im = Image.new("RGBA", (160, 160)); ImageDraw.Draw(im).text((10, 10), ch, font=f, embedded_color=True)
    im = im.crop(im.getbbox())
    return im.resize((round(im.width * h / im.height), h), Image.LANCZOS)


def tokens(line):
    out = []
    for wd in line["text"].split(" "):
        if ord(wd[0]) > 0x1F000: out.append(("emoji", wd))
        elif not wd: continue
        else: out.append(("acc" if wd.strip(",.") in line.get("accent", []) else "txt", wd))
    return out


def measure(tok, sz):
    return emoji_img(tok[1], int(sz * 1.05)).width if tok[0] == "emoji" else font(sz).getlength(tok[1])


def wrap(line, sz, maxw):
    rows = greedy(tokens(line), sz, maxw)
    while maxw > 100 and len(greedy(tokens(line), sz, maxw - 8)) == len(rows): maxw -= 8
    return greedy(tokens(line), sz, maxw)


def greedy(toks, sz, maxw):
    rows, cur, cw, sp = [], [], 0, font(sz).getlength(" ")
    for tok in toks:
        w = measure(tok, sz)
        if cur and cw + sp + w > maxw: rows.append(cur); cur, cw = [], 0
        cw += (sp if cur else 0) + w; cur.append(tok)
    return rows + [cur]


@lru_cache(maxsize=1)
def text_layout():
    x0, maxw, top, bottom = math.ceil(0.08 * W), int(0.62 * W), math.ceil(0.56 * H), int(0.78 * H) - 24
    groups = {}
    for l in SPEC["end_text"]: groups.setdefault(l["t"], []).append(l)
    for sz in range(66, 30, -2):
        padx, pady, lh, gap = int(sz * 0.55), int(sz * 0.3), int(sz * 1.2), int(sz * 0.28)
        icon = int(sz * 1.9)
        rows = [sum((wrap(l, sz, maxw - 2 * padx - (icon + gap if l.get("icon") else 0)) for l in g), []) for g in groups.values()]
        hsum = sum(len(r) * lh + 2 * pady for r in rows) + gap * (len(rows) - 1)
        if hsum <= bottom - top: break
    plates, y = [], top
    for l, rr in zip([g[-1] for g in groups.values()], rows):
        wmax = max(sum(measure(t, sz) for t in r) + font(sz).getlength(" ") * (len(r) - 1) for r in rr)
        pw, ph = int(wmax + 2 * padx), len(rr) * lh + 2 * pady
        plates.append(dict(t=l["t"], icon=l.get("icon"), img=plate_img(rr, sz, pw, ph, padx, pady, lh), x=x0, y=y, w=pw, h=ph, isz=icon, gap=gap))
        y += ph + gap
    return plates


def plate_img(rows, sz, pw, ph, padx, pady, lh):
    m, ss = 40, 3
    im = Image.new("RGBA", (pw + 2 * m, ph + 2 * m))
    sh = Image.new("L", im.size); ImageDraw.Draw(sh).rounded_rectangle((m, m + 6, m + pw, m + ph + 6), radius=int(sz * 0.6), fill=110)
    im.putalpha(sh.filter(ImageFilter.GaussianBlur(12)))
    big = Image.new("RGBA", (pw * ss, ph * ss))
    ImageDraw.Draw(big).rounded_rectangle((0, 0, pw * ss - 1, ph * ss - 1), radius=int(sz * 0.6) * ss, fill=tuple(int(c * 255) for c in PLATE) + (140,))
    im.alpha_composite(big.resize((pw, ph), Image.LANCZOS), (m, m))
    d, f, sp = ImageDraw.Draw(im), font(sz), font(sz).getlength(" ")
    for i, r in enumerate(rows):
        x, base = m + padx, m + pady + i * lh + int(lh * 0.78)
        for kind, wd in r:
            if kind == "emoji":
                e = emoji_img(wd, int(sz * 1.05)); im.alpha_composite(e, (int(x), base - int(sz * 0.88)))
            else:
                col = tuple(int(c * 255) for c in (ACC if kind == "acc" else TXT))
                d.text((x, base), wd, font=f, fill=col, anchor="ls")
            x += measure((kind, wd), sz) + sp
    return np.asarray(im, np.float32) / 255


def icon_sprite(kind, size, ss=4):
    """Flat 2D icons: paper plane (nose along +x) and repost (two arrows in a circle)."""
    S = size * ss
    im = Image.new("RGBA", (S, S)); d = ImageDraw.Draw(im)
    fill, edge, shade = tuple(int(c * 255) for c in TXT), tuple(int(c * 255) for c in ACC), (233, 214, 188)
    lw = int(S * 0.028)
    if kind == "plane":
        A, B, C, D, E = (0.08, 0.42), (0.95, 0.5), (0.36, 0.86), (0.4, 0.58), (0.3, 0.68)
        pt = lambda p: (p[0] * S, p[1] * S)
        d.polygon([pt(A), pt(B), pt(D)], fill=fill, outline=edge, width=lw)
        d.polygon([pt(D), pt(B), pt(C)], fill=shade, outline=edge, width=lw)
        d.polygon([pt(D), pt(C), pt(E)], fill=fill, outline=edge, width=lw)
    else:
        c, rr = S / 2, S * 0.36
        for a0 in (20, 200):
            box = (c - rr, c - rr, c + rr, c + rr)
            d.arc(box, a0, a0 + 130, fill=edge, width=int(S * 0.15))
            d.arc(box, a0 + 2, a0 + 128, fill=fill, width=int(S * 0.09))
            ang = math.radians(a0 + 130)
            px, py = c + rr * math.cos(ang), c + rr * math.sin(ang)
            tx, ty = -math.sin(ang), math.cos(ang)
            nx, ny = math.cos(ang), math.sin(ang)
            h, wd = S * 0.17, S * 0.13
            tri = [(px + tx * h, py + ty * h), (px + nx * wd, py + ny * wd), (px - nx * wd, py - ny * wd)]
            d.polygon(tri, fill=fill, outline=edge, width=lw)
    im = im.resize((size, size), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    shadow = ndi.gaussian_filter(a[..., 3], size * 0.06)
    return a, shadow


ICONS = {}


def put(out, rgba, x, y, alpha=1.0, shadow=None, sh_off=(5, 7)):
    """Composite float RGBA sprite at subpixel position (top-left x, y) via bilinear shift."""
    fx, fy = x - math.floor(x), y - math.floor(y)
    ix, iy = math.floor(x), math.floor(y)
    if shadow is not None:
        sa = np.pad(shadow, 1)
        sa = ndi.shift(sa, (fy, fx), order=1)
        blend(out, np.zeros(sa.shape + (3,), np.float32), sa * 0.35 * alpha, ix - 1 + sh_off[0], iy - 1 + sh_off[1])
    p = np.pad(rgba, ((1, 1), (1, 1), (0, 0)))
    pm = p[..., :3] * p[..., 3:4]
    pm = ndi.shift(pm, (fy, fx, 0), order=1); a = ndi.shift(p[..., 3], (fy, fx), order=1)
    blend(out, pm / np.maximum(a[..., None], 1e-6), a * alpha, ix - 1, iy - 1)


def blend(out, rgb, a, x, y):
    h, w = a.shape
    X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y:Y1 - y, X0 - x:X1 - x, None]
    out[Y0:Y1, X0:X1] = out[Y0:Y1, X0:X1] * (1 - aa) + rgb[Y0 - y:Y1 - y, X0 - x:X1 - x] * aa


def rotate_sprite(rgba, deg):
    im = Image.fromarray((rgba * 255).astype(np.uint8)).convert("RGBa").rotate(deg, Image.BICUBIC, expand=True)
    a = np.asarray(im.convert("RGBA"), np.float32) / 255
    return a, ndi.gaussian_filter(a[..., 3], a.shape[0] * 0.04)


def cta(out, t, cam):
    for p in text_layout():
        if t < p["t"]: continue
        u = min((t - p["t"] + 1 / FPS) / (0.3 + 1 / FPS), 1.0); e = 1 - (1 - u) ** 3
        img = p["img"]
        put(out, img, p["x"] - 40, p["y"] - 40 + 22 * (1 - e), e)
        if p["icon"]:
            sz = p["isz"]
            if "rep" not in ICONS: ICONS["rep"] = icon_sprite("repost", sz)
            v = float(smooth(np.clip((t - p["t"] - 0.15) / 0.9, 0, 1)))
            spr, sh = rotate_sprite(ICONS["rep"][0], -360 * v)
            cx, cy = p["x"] + p["w"] + p["gap"] + sz / 2, p["y"] + p["h"] / 2 + 22 * (1 - e)
            put(out, spr, cx - spr.shape[1] / 2, cy - spr.shape[0] / 2, e, sh)
    if 58.4 <= t < 59.75:
        if "plane" not in ICONS: ICONS["plane"] = icon_sprite("plane", 190)
        u = (t - 58.4) / 1.2
        tx, ty = to_screen(cam, *P[24]["tip"])
        p0, p1, p2 = np.array([tx, ty]), np.array([tx + 40, ty - 520]), np.array([W * 0.70, -260])
        e = u * u * 0.4 + u * 0.6
        pos = (1 - e) ** 2 * p0 + 2 * (1 - e) * e * p1 + e * e * p2
        vel = 2 * (1 - e) * (p1 - p0) + 2 * e * (p2 - p1)
        ang = math.degrees(math.atan2(-vel[1], vel[0]))
        sc = 0.65 + 0.35 * float(smooth(u * 4))
        base = ICONS["plane"][0]
        if sc < 0.999:
            base = np.asarray(Image.fromarray((base * 255).astype(np.uint8)).resize((int(190 * sc), int(190 * sc)), Image.LANCZOS), np.float32) / 255
        spr, sh = rotate_sprite(base, ang - 5)
        put(out, spr, pos[0] - spr.shape[1] / 2, pos[1] - spr.shape[0] / 2, min(1.0, 0.6 + (t - 58.4) * FPS * 0.4), sh, (8, 12))


# ---------------------------------------------------------------- full frame
def scene_of(n):
    return next(s for s in SCENES if s["f0"] <= n < s["f1"])


def render(n, frozen=False):
    sc = scene_of(n)
    t = n / FPS
    if sc.get("freeze") and t >= sc["freeze"] and not frozen:
        return photo(sc)
    if 1350 <= n < 1354:
        return np.zeros((H, W, 3), np.float32)
    r = scene_res(sc["id"])
    cam = camera(sc, t)
    out = np.asarray(warp(source_frame(sc, r, t), cam), np.float32) / 255
    if sc["id"] in SNOW: snow(out, t - sc["t0"], sc["id"], 0.55 if sc["id"] == 13 else 1.0)
    gain = 1.0
    if "dips" in sc and not sc["dips"].get("warm") and n in sc["dips"]["frames"]: gain *= sc["dips"]["gain"]
    if sc["id"] in CANDLE: gain *= 1 + 0.04 * noise1(t, 77)
    if sc["id"] == 19: gain *= float(smooth((n - 1353) / 24)) ** 1.3
    out *= gain
    v, vs = vignette()
    out *= v
    out += grain()[n % 8][..., None]
    if sc.get("xfade") and t < sc["t0"] + sc["xfade"]:
        a = float(smooth((t - sc["t0"]) / sc["xfade"]))
        out = photo(SCENES[22]) * (1 - a) + out * a
    if sc["id"] == 24: cta(out, t, cam)
    return out


@lru_cache(maxsize=1)
def _photo(sid):
    sc = SCENES[sid - 1]
    n = round(sc["freeze"] * FPS)
    img = render(n, frozen=True) / vignette()[0]
    sep = img @ np.array([[0.393, 0.349, 0.272], [0.769, 0.686, 0.534], [0.189, 0.168, 0.131]], np.float32)
    img = (img * 0.65 + sep * 0.35) * vignette()[1]
    return np.clip(img, 0, 1)


def photo(sc):
    return _photo(sc["id"])


def frame_u8(n):
    out = render(n)
    sc = scene_of(n)
    if sc.get("freeze"):
        k = n - round(sc["freeze"] * FPS)
        if 0 <= k < 3: out = out + (1 - out) * [1.0, 0.75, 0.4][k]
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


# ---------------------------------------------------------------- segments / encode
def encode(sid):
    sc = SCENES[sid - 1]
    path, done = f"{BUILD}/seg/seg_{sid:02d}.mp4", f"{BUILD}/seg/seg_{sid:02d}.done"
    if os.path.exists(done): return sid
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-r", str(FPS), path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for n in range(sc["f0"], sc["f1"]):
        p.stdin.write(frame_u8(n).tobytes())
    p.stdin.close(); p.wait()
    open(done, "w").write("ok")
    print(f"segment {sid} done", flush=True)
    return sid


if __name__ == "__main__":
    mode = sys.argv[4] if len(sys.argv) > 4 else "keys"
    if mode == "keys":
        os.makedirs(f"{BUILD}/keys", exist_ok=True)
        ts = sys.argv[5].split(",") if len(sys.argv) > 5 else None
        frames = [round(float(x) * FPS) for x in ts] if ts else sorted({0, 108, 936, 1350, 1428, 1686, 1752, 1770, 1800, 1830, 1870} | {(s["f0"] + s["f1"]) // 2 for s in SCENES})
        with Pool(4) as pool:
            for n, im in zip(frames, pool.map(frame_u8, frames)):
                Image.fromarray(im).save(f"{BUILD}/keys/f{n:04d}.png")
        print(len(frames), "key frames")
    else:
        os.makedirs(f"{BUILD}/seg", exist_ok=True)
        order = sorted(range(1, 25), key=lambda s: -(SCENES[s - 1]["f1"] - SCENES[s - 1]["f0"]))
        with Pool(4) as pool:
            list(pool.imap_unordered(encode, order))
        with open(f"{BUILD}/seg/list.txt", "w") as fl:
            fl.writelines(f"file 'seg_{s:02d}.mp4'\n" for s in range(1, 25))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{BUILD}/seg/list.txt", "-c", "copy", f"{BUILD}/video_noaudio.mp4"], check=True)
        print("joined")
