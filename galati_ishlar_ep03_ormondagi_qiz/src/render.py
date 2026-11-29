"""Episode 3 «O'rmondagi qiz» — frame renderer.
The scene frames are used as final drawings: motion comes only from camera moves and code overlays
(light beams, rain, particles, local jitter warps, flashes/flicker, text)."""
import json, sys, os, math, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import map_coordinates

W, H, FPS = 1080, 1920, 30
SRC_W, SRC_H = 1350, 2400
HERE = os.path.dirname(os.path.abspath(__file__))
BD = os.environ.get("BUILD_DIR")
FR = os.environ.get("FRAMES_DIR")
FONT = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
FONT_HOOK = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
YEL = (0xF2 / 255, 0xC1 / 255, 0x4E / 255)
WARM = np.array([0.97, 0.84, 0.55], np.float32)
SPARK = np.array([0xCF / 255, 0xE6 / 255, 1.0], np.float32)
FLASH_BLUE = np.array([0xDD / 255, 0xE8 / 255, 1.0], np.float32)
RAIN_COL = np.array([0xA9, 0xB8, 0xCC], np.float32) / 255

tl = json.load(open(os.path.join(BD, "timeline.json")))
NF = tl["nframes"]; EV = tl["events"]
def fr(t): return int(round(t * FPS))
SC = {s["id"]: dict(s, f0=fr(s["start"]), f1=fr(s["end"])) for s in tl["scenes"]}
SCENE_OF = np.zeros(NF, int)
for s in SC.values(): SCENE_OF[s["f0"]:s["f1"]] = s["id"]
F_13B, F_15B, F_NOL, F_JON, F_DAV = fr(EV["cut_k13b"]), fr(EV["cut_k15b"]), fr(EV["nol"]), fr(EV["jonating"]), fr(EV["davomi"])
F_FADE0 = fr(EV["bor_end"]); F_FADE1 = F_FADE0 + 9          # 0.3 s fade to black
RING = [(SC[17]["start"], SC[17]["start"] + 0.95), (SC[17]["start"] + 1.75, min(SC[17]["start"] + 2.7, SC[18]["start"] - 0.02))]
GAP_FRAMES = set()
for g0, g1 in tl["gaps"]: GAP_FRAMES.update(range(fr(g0), fr(g1)))

# ---------------------------------------------------------------- helpers
def clamp(x, a, b): return max(a, min(b, x))
def ease_io(u): u = clamp(u, 0, 1); return 0.5 - 0.5 * math.cos(math.pi * u)
def ease_out(u, p=3): u = clamp(u, 0, 1); return 1 - (1 - u) ** p
def ease_out_back(u, s=1.7):
    u = clamp(u, 0, 1) - 1; return 1 + (s + 1) * u ** 3 + s * u ** 2
def lerp(a, b, u): return a + (b - a) * u
def hn(t, seed, freqs=(0.37, 0.71, 1.31, 2.3)):
    r = np.random.default_rng(seed); ph = r.uniform(0, 2 * np.pi, len(freqs))
    return sum(math.sin(2 * math.pi * f * t + p) / (1 + i * 0.6) for i, (f, p) in enumerate(zip(freqs, ph))) / 1.9
def h01(*k):  # deterministic hash -> [0,1)
    x = 0
    for v in k: x = (x * 1000003 + int(v) * 2654435761 + 0x9E3779B9) & 0xFFFFFFFF
    x ^= x >> 16; x = (x * 0x45D9F3B) & 0xFFFFFFFF; x ^= x >> 16
    return x / 4294967296.0

# ---------------------------------------------------------------- images
_IMG = {}
def src(name):
    if name not in _IMG:
        im = Image.open(os.path.join(FR, name + ".jpg")).convert("RGB").resize((SRC_W, SRC_H), Image.Resampling.LANCZOS)
        _IMG[name] = im.filter(ImageFilter.UnsharpMask(radius=1.4, percent=45, threshold=2))
    return _IMG[name]

class Cam:
    def __init__(self, z, cx, cy, rot=0.0, dx=0.0, dy=0.0, sw=SRC_W, sh=SRC_H):
        self.sw, self.sh = sw, sh
        th = math.radians(rot); hwx = (W / 2 * abs(math.cos(th)) + H / 2 * abs(math.sin(th)) + abs(dx)) / W
        hwy = (W / 2 * abs(math.sin(th)) + H / 2 * abs(math.cos(th)) + abs(dy)) / H
        z = max(z, 2 * hwx + 0.002, 2 * hwy + 0.002)
        cx = clamp(cx, hwx / z, 1 - hwx / z); cy = clamp(cy, hwy / z, 1 - hwy / z)
        self.z, self.cx, self.cy = z, cx, cy
        k = sw / (W * z); c, s = math.cos(th), math.sin(th)
        a, b, d, e = k * c, -k * s, k * s, k * c
        cc = cx * sw - (a * W / 2 + b * H / 2) - (a * dx + b * dy)
        ff = cy * sh - (d * W / 2 + e * H / 2) - (d * dx + e * dy)
        self.aff = (a, b, cc, d, e, ff)
        self.inv = np.linalg.inv(np.array([[a, b], [d, e]]))
        self.scale = W * z  # screen px per source-normalized unit
    def fwd(self, u, v):  # source-normalized -> screen px
        a, b, cc, d, e, ff = self.aff
        p = self.inv @ np.array([u * self.sw - cc, v * self.sh - ff]); return float(p[0]), float(p[1])
    def render(self, name):
        if self.sw != SRC_W: return self.render_pil(src_hi(name))
        return self.render_pil(src(name))
    def render_pil(self, im):
        return np.asarray(im.transform((W, H), Image.Transform.AFFINE, self.aff, resample=Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

# ---------------------------------------------------------------- v2 continuity fixes
# Crops were given on the rendered 1080x1920 frame of each source shot; they are mapped to source-normalized
# coordinates through that shot's camera at its middle frame (src/cropmap.py -> build/fix_crops.json).
HI_W, HI_H = 2700, 4800           # hi-res upscale for tight crops (single LANCZOS pass from the 756x1344 original)
FIX_CROP = {1: ("k15a", (0.0361, 0.3261, 0.5580, 0.8479)),   # fix 1: Mubosher + Doniyor
            2: ("k12", (0.0000, 0.3680, 0.4800, 0.8480)),    # fix 2: Yetti smiling (narrowed from 0.5306 wide: Mubosher's knee starts at x=0.489)
            3: ("k17g", (0.0435, 0.3067, 0.5897, 0.8529)),   # fix 3: carpet, lamp, ringing phone (graded)
            4: ("k18", (0.3702, 0.3337, 0.9449, 0.9084)),    # fix 4: hand + handset + cord + phone base
            5: ("k19", (0.1353, 0.0957, 0.8247, 0.7850)),    # fix 5: mother's face, tighter
            6: ("k22", (0.1934, 0.1804, 0.6804, 0.6674))}    # fix 6: Yetti's face and shoulders
PHONE_BASE = (0.775, 0.800)        # k18: top of the black phone base (spark/smoke origin)
def srgb_to_lab(rgb):
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def lab_to_srgb(lab):
    fy = (lab[..., 0] + 16) / 116; fx = fy + lab[..., 1] / 500; fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1); xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    Mi = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    c = np.clip(xyz @ Mi.T, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
def graded_k17():
    """Fix 3 grade: LAB mean/std transfer from k18 onto k17 (stats of the visible crop), strength 0.7."""
    a = np.asarray(Image.open(os.path.join(FR, "k17.jpg")).convert("RGB"), np.float64) / 255
    b = np.asarray(Image.open(os.path.join(FR, "k18.jpg")).convert("RGB"), np.float64) / 255
    la, lb = srgb_to_lab(a), srgb_to_lab(b)
    x0, y0, x1, y1 = FIX_CROP[3][1]; hh, ww = la.shape[:2]
    reg = la[int(y0 * hh):int(y1 * hh), int(x0 * ww):int(x1 * ww)].reshape(-1, 3)
    ms, ss = reg.mean(0), reg.std(0); mt, st = lb.reshape(-1, 3).mean(0), lb.reshape(-1, 3).std(0)
    out = lab_to_srgb((la - ms) / ss * st + mt)
    out = 0.3 * a + 0.7 * out
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
_HI = {}
def src_hi(name):
    if name not in _HI:
        im = graded_k17() if name == "k17g" else Image.open(os.path.join(FR, name + ".jpg")).convert("RGB")
        im = im.resize((HI_W, HI_H), Image.Resampling.LANCZOS)
        _HI[name] = im.filter(ImageFilter.UnsharpMask(radius=2.6, percent=45, threshold=2))
    return _HI[name]
def crop_cam(fix, u, push, dx=0.0, dy=0.0):
    x0, y0, x1, y1 = FIX_CROP[fix][1]
    return Cam((1 / (x1 - x0)) * (1 + push * ease_io(u)), (x0 + x1) / 2, (y0 + y1) / 2, 0.0, dx, dy, HI_W, HI_H)
F_ZOOM_END = fr(63.30)            # fix 7: zoom-out 1.06 -> 1.00 ends at 63.30 s
def fixed_shot(sid, f):
    """Return (cam, image array) for the v2 fixed shots, or None for unchanged shots."""
    s = SC[sid]; t = f / FPS
    def uu(a, b): return (f - a) / max(1, b - 1 - a)
    if sid == 13 and f < F_13B:                       # fix 1 (32.60-34.17)
        cam = crop_cam(1, uu(s["f0"], F_13B), 0.04); return cam, cam.render("k15a")
    if sid == 13:                                     # fix 2 (34.17-36.33)
        cam = crop_cam(2, uu(F_13B, s["f1"]), 0.04); return cam, cam.render("k12")
    if sid == 17:                                     # fix 3 (46.80-49.70)
        cam = crop_cam(3, uu(s["f0"], s["f1"]), 0.03); return cam, cam.render("k17g")
    if sid == 20:                                     # fix 4 (55.07-56.87): 6 px shake for 8 frames
        k = f - s["f0"]; dx, dy = (6 * (2 * h01(k, 41) - 1), 6 * (2 * h01(k, 42) - 1)) if k < 8 else (0, 0)
        cam = crop_cam(4, uu(s["f0"], s["f1"]), 0.02, dx, dy); return cam, cam.render("k18")
    if sid == 21:                                     # fix 5 (56.87-60.17)
        cam = crop_cam(5, uu(s["f0"], s["f1"]), 0.05); return cam, cam.render("k19")
    if sid == 22:                                     # fix 6 (60.17-62.47)
        cam = crop_cam(6, uu(s["f0"], s["f1"]), 0.03); return cam, cam.render("k22")
    if sid == 23:                                     # fix 7 (62.47-): k15a full frame, zoom-out 1.06 -> 1.00
        cam = Cam(lerp(1.06, 1.00, ease_io(uu(s["f0"], F_ZOOM_END + 1))), 0.5, 0.5); return cam, cam.render("k15a")
    return None

# ---------------------------------------------------------------- camera per scene
def camera(sid, f):
    s = SC[sid]; t = f / FPS; tl_ = t - s["start"]; u = tl_ / max(1e-6, s["end"] - s["start"])
    hand = lambda amp, seed, sp=1.0: (amp * hn(t * sp, seed), amp * hn(t * sp, seed + 1))
    if sid == 1:
        dx, dy = hand(5, 11); return Cam(lerp(1.05, 1.13, ease_io(u)), 0.5, lerp(0.56, 0.53, u), 0.35 * hn(t, 13), dx, dy)
    if sid == 2:
        dx, dy = hand(3, 21); return Cam(lerp(1.06, 1.22, ease_io(u)), lerp(0.5, 0.48, u), lerp(0.55, 0.49, ease_io(u)), 0.2 * hn(t, 23), dx, dy)
    if sid == 3:
        sw = math.sin(2 * math.pi * 0.55 * tl_)
        return Cam(lerp(1.08, 1.12, u), 0.5 + 0.018 * sw, 0.5, 0.45 * sw, 3 * hn(t, 31), 3 * hn(t, 32))
    if sid == 4:
        return Cam(1.09, lerp(0.47, 0.53, ease_io(u)), lerp(0.53, 0.50, u), 0.15 * hn(t, 41))
    if sid == 5:
        return Cam(1.04 * (1 + 0.05 * ease_out(tl_ / 0.5)), 0.55, 0.52, 0, 1.5 * hn(t * 2, 51), 1.5 * hn(t * 2, 52))
    if sid == 6:
        amp = 16 * math.exp(-tl_ / 0.22) + 2.5
        return Cam(1.08, 0.5, 0.5, 1.3 * math.exp(-tl_ / 0.3) * math.sin(tl_ * 28) + 0.25 * hn(t, 61), amp * hn(t * 6, 63), amp * 0.6 * hn(t * 6, 64))
    if sid == 7:
        return Cam(1.12, lerp(0.43, 0.53, ease_out(tl_ / 0.45)) + 0.01 * ease_io(u), 0.5, -0.5 * math.exp(-tl_ / 0.25), 2 * hn(t, 71), 2 * hn(t, 72))
    if sid == 8:
        return Cam(lerp(1.04, 1.17, ease_io(u)), lerp(0.55, 0.62, ease_io(u)), lerp(0.5, 0.46, ease_io(u)), 0, 1.5 * hn(t, 81), 1.5 * hn(t, 82))
    if sid == 9:
        return Cam(lerp(1.03, 1.13, ease_io(u)), lerp(0.5, 0.53, u), lerp(0.5, 0.45, ease_io(u)))
    if sid == 10:
        return Cam(1.2, 0.56, lerp(0.40, 0.60, ease_io(u)))
    if sid == 11:
        return Cam(lerp(1.05, 1.26, ease_io(u)), lerp(0.48, 0.42, ease_io(u)), lerp(0.5, 0.5, u))
    if sid == 12:
        return Cam(lerp(1.03, 1.16, ease_io(u)), lerp(0.48, 0.38, ease_io(u)), lerp(0.55, 0.5, ease_io(u)))
    if sid == 13:
        z = lerp(1.03, 1.05, u); dy = 0.0
        if f >= F_13B:
            tb = (f - F_13B) / FPS; z *= 1 + 0.03 * math.exp(-tb / 0.12) * math.cos(tb * 30); dy = -14 * math.exp(-tb / 0.1) * math.cos(tb * 32)
        return Cam(z, 0.5, 0.52, 0, 0, dy)
    if sid == 14:
        return Cam(1.13, lerp(0.42, 0.58, ease_io(u)), lerp(0.52, 0.48, u))
    if sid == 15:
        if f < F_15B: return Cam(lerp(1.02, 1.05, (f - s["f0"]) / max(1, F_15B - s["f0"])), 0.5, 0.5)
        tb = (f - F_15B) / FPS
        z = 1.03 * (1 + 0.08 * ease_out(tb / 0.12)) * (1 + 0.012 * tb)
        sh = 3 * math.sin(2 * math.pi * 6.5 * tb) * math.exp(-tb * 2.5) if tb < 0.6 else 0
        return Cam(z, 0.5, 0.43, 0.5 * sh / 3, sh, 0)
    if sid == 16:
        return Cam(lerp(1.03, 1.11, ease_io(u)), lerp(0.5, 0.47, ease_io(u)), lerp(0.5, 0.47, ease_io(u)))
    if sid == 17:
        return Cam(lerp(1.03, 1.17, ease_io(u)), lerp(0.5, 0.46, ease_io(u)), lerp(0.5, 0.57, ease_io(u)))
    if sid == 18:
        return Cam(lerp(1.03, 1.13, ease_io(u)), lerp(0.5, 0.5, u), lerp(0.48, 0.42, ease_io(u)))
    if sid == 19:
        return Cam(lerp(1.02, 1.07, u), 0.48, lerp(0.47, 0.45, u))
    if sid == 20:
        amp = 13 * math.exp(-tl_ / 0.18) + 2.0
        return Cam(1.07, 0.5, 0.5, 0.6 * math.exp(-tl_ / 0.25) * math.sin(tl_ * 40), amp * hn(t * 7, 201), amp * hn(t * 7, 202))
    if sid == 21:
        return Cam(lerp(1.03, 1.14, ease_io(u)), lerp(0.5, 0.42, ease_io(u)), lerp(0.5, 0.40, ease_io(u)))
    if sid == 22:
        return Cam(lerp(1.03, 1.19, ease_io(u)), 0.5, lerp(0.45, 0.36, ease_io(u)))
    if sid == 23:
        z = lerp(1.02, 1.03, u) * (1 + 0.012 * math.exp(-tl_ / 0.08))
        return Cam(z, 0.5, 0.5)
    raise ValueError(sid)

def frame_name(sid, f):
    if sid == 1: return "k01_flash" if 14 <= f <= 18 else "k01"
    if sid == 13: return "k13b" if f >= F_13B else "k13a"
    if sid == 15: return "k15b" if f >= F_15B else "k15a"
    return SC[sid]["frame"]

# ---------------------------------------------------------------- light cones
QS = 4; GW, GH = W // QS, H // QS
GX, GY = np.meshgrid((np.arange(GW) + 0.5) * QS, (np.arange(GH) + 0.5) * QS)
GX = GX.astype(np.float32); GY = GY.astype(np.float32)
def cones_layer(cones, glare=True):
    L = np.zeros((GH, GW), np.float32)
    for ox, oy, ang, half, length, it in cones:
        vx = GX - ox; vy = GY - oy; d = np.hypot(vx, vy) + 1e-3
        a = np.arctan2(vy, vx) - ang; a = (a + np.pi) % (2 * np.pi) - np.pi
        e = np.clip((half - np.abs(a)) / (half * 0.6), 0, 1); e = e * e * (3 - 2 * e)
        fall = np.clip(1 - d / length, 0, 1) ** 1.25
        near = np.clip(d / 26, 0, 1)
        core = np.exp(-(a / (half * 0.4)) ** 2)
        L += it * e * fall * near * (0.7 + 0.5 * core)
        if glare: L += it * 1.1 * np.exp(-(d / 22) ** 2)
    return np.asarray(Image.fromarray(L, "F").resize((W, H), Image.Resampling.BILINEAR))
def screen_blend(img, L, col=WARM):
    return 1 - (1 - img) * (1 - np.clip(L, 0, 1)[..., None] * col)
def cone_from(cam, o, tgt, half_deg, len_mult, it, dang=0.0):
    ox, oy = cam.fwd(*o); tx, ty = cam.fwd(*tgt)
    ang = math.atan2(ty - oy, tx - ox) + math.radians(dang)
    return (ox, oy, ang, math.radians(half_deg), math.hypot(tx - ox, ty - oy) * len_mult, it)

# ---------------------------------------------------------------- rain
_RAIN = {}
def rain_tex():
    if not _RAIN:
        for name, n, ln, wd, seed in (("far", 900, (26, 48), 2, 5), ("near", 240, (70, 120), 4, 6)):
            r = np.random.default_rng(seed); th = 2 * H
            im = Image.new("L", (W * 2, th * 2), 0); d = ImageDraw.Draw(im)
            for _ in range(n):
                x, y = r.uniform(0, W * 2), r.uniform(0, th * 2); l = r.uniform(*ln) * 2; a = int(r.uniform(110, 255))
                sx, sy = 0.17, 1.0; nrm = math.hypot(sx, sy)
                for dxw in (0, W * 2):  # wrap horizontally
                    d.line([(x - dxw, y), (x - dxw + sx / nrm * l, y + sy / nrm * l)], fill=a, width=wd)
                    d.line([(x - dxw, y - th * 2), (x - dxw + sx / nrm * l, y - th * 2 + sy / nrm * l)], fill=a, width=wd)
            _RAIN[name] = np.asarray(im.resize((W, th), Image.Resampling.BOX), dtype=np.float32) / 255
    return _RAIN
def rain_alpha(t):
    R = rain_tex(); out = {}
    for name, speed in (("far", 1500.0), ("near", 2600.0)):
        tex = R[name]; th = tex.shape[0]; oy = int(t * speed) % th; ox = int(t * speed * 0.17) % W
        rows = (np.arange(H) - oy) % th; cols = (np.arange(W) - ox) % W
        out[name] = tex[rows][:, cols]
    return out

# ---------------------------------------------------------------- particles
_K = {}
def kernel(r):
    if r not in _K:
        n = int(r * 3) | 1; y, x = np.mgrid[:n, :n] - n // 2; _K[r] = np.exp(-(x * x + y * y) / (2 * r * r)).astype(np.float32)
    return _K[r]
def splat(img, x, y, r, col, a):
    k = kernel(r); n = k.shape[0]; x0, y0 = int(round(x)) - n // 2, int(round(y)) - n // 2
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + n), min(H, y0 + n)
    if xa >= xb or ya >= yb: return
    kk = k[ya - y0:yb - y0, xa - x0:xb - x0][..., None]
    img[ya:yb, xa:xb] += kk * a * np.asarray(col, np.float32)
def glitter(img, cone, t, n, seed, it=0.9):
    ox, oy, ang, half, length, _ = cone
    for k in range(n):
        life = 0.18 + 0.22 * h01(seed, k, 1); ph = h01(seed, k, 2) * life
        cyc = math.floor((t + ph) / life); age = (t + ph) - cyc * life
        r = length * (0.12 + 0.8 * math.sqrt(h01(seed, k, cyc, 3))); aa = ang + half * 0.85 * (2 * h01(seed, k, cyc, 4) - 1)
        x = ox + r * math.cos(aa); y = oy + r * math.sin(aa) + 520 * age
        b = math.sin(math.pi * age / life) ** 2 * (0.45 + 0.55 * h01(seed, k, cyc, 5)) * (1 - r / length) ** 0.6
        splat(img, x, y, 1.3 + 1.2 * h01(seed, k, cyc, 6), (1.0, 0.95, 0.8), b * it)

def local_warp(img, cx, cy, rx, ry, dx, dy, feather=1.7):
    x0, x1 = max(0, int(cx - rx * feather) - 2), min(W, int(cx + rx * feather) + 3)
    y0, y1 = max(0, int(cy - ry * feather) - 2), min(H, int(cy + ry * feather) + 3)
    if x0 >= x1 or y0 >= y1: return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    w = np.clip((feather - r) / (feather - 1), 0, 1); w = w * w * (3 - 2 * w)
    sx, sy = xx - dx * w, yy - dy * w
    out = img.copy()
    for c in range(3): out[y0:y1, x0:x1, c] = map_coordinates(img[..., c], [sy, sx], order=1, mode="nearest")
    return out

# ---------------------------------------------------------------- text sprites
_TXT = {}
def text_sprite(text, size, fill, stroke=6, max_w=None, font=FONT, shadow=True, spacing=0):
    key = (text, size, fill, stroke, max_w, font)
    if key in _TXT: return _TXT[key]
    lines = text.split("\n")
    while True:
        f = ImageFont.truetype(font, size)
        boxes = [f.getbbox(l, stroke_width=stroke) for l in lines]
        tw = max(b[2] - b[0] for b in boxes)
        if max_w is None or tw <= max_w or size < 30: break
        size = int(size * max_w / tw) - 1
    lh = int(size * 1.18); pad = stroke + 30
    th = lh * (len(lines) - 1) + (boxes[-1][3] - boxes[0][1])
    im = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, (l, b) in enumerate(zip(lines, boxes)):
        x = pad + (tw - (b[2] - b[0])) // 2 - b[0]; y = pad - boxes[0][1] + i * lh
        d.text((x, y), l, font=f, fill=tuple(int(c * 255) for c in fill) + (255,), stroke_width=stroke, stroke_fill=(17, 17, 17, 255))
    if shadow:
        a = im.split()[3].filter(ImageFilter.GaussianBlur(10))
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); sh.putalpha(a.point(lambda v: int(v * 0.6)))
        base = Image.new("RGBA", im.size, (0, 0, 0, 0)); base.alpha_composite(sh, (0, 8)); base.alpha_composite(im)
        im = base
    arr = np.asarray(im, dtype=np.float32) / 255
    _TXT[key] = arr; return arr
def paste(img, spr, cx, cy, scale=1.0, alpha=1.0):
    if scale != 1.0:
        h, w = spr.shape[:2]; nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        spr = np.asarray(Image.fromarray((spr * 255).astype(np.uint8), "RGBA").resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255
    h, w = spr.shape[:2]; x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    s = spr[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:4] * alpha
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a

def disp(word):  # script word -> on-screen form (proper Uzbek oʻ gʻ ʼ, no quotes / trailing . , :)
    w = word.replace("«", "").replace("»", "")
    w = w.rstrip(".,:;")
    out = ""
    for i, ch in enumerate(w):
        if ch in "'’`‘ʻʼ":
            out += "ʻ" if i and w[i - 1].lower() in "og" else "ʼ"
        else: out += ch
    return out
KEY = ("sardor", "nol", "yigirma", "yetti", "yomon", "odamlar", "tirik", "jo'nating", "davomi", "bor")
def is_key(word):
    n = word.lower().replace("«", "").replace("»", "").rstrip(".,:;!?")
    return n.startswith("sardor") or n in KEY
SUBS = []
WS = tl["words"]
for i, w in enumerate(WS):
    on = fr(w["t"]); off = fr(WS[i + 1]["t"]) if i + 1 < len(WS) else NF
    for g0, g1 in tl["gaps"]:
        if w["t"] < g0 < (WS[i + 1]["t"] if i + 1 < len(WS) else 1e9): off = min(off, fr(g0))
    if w["scene"] == 23 and w["text"] in ("Davomi", "bor"): continue     # fix 8: title 'Davomi bor' replaces them
    SUBS.append((on, off, disp(w["text"]), is_key(w["text"])))
SUB_Y = 1340; SUB_MAXW = 800

# paper plane sprite
_PLANE = []
def plane_sprite():
    if not _PLANE:
        s = 2; im = Image.new("RGBA", (200 * s, 200 * s), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        P = lambda pts: [(x * s, y * s) for x, y in pts]
        yl = tuple(int(c * 255) for c in YEL) + (255,)
        d.polygon(P([(190, 95), (12, 28), (72, 108)]), fill=(255, 255, 255, 255), outline=yl, width=7 * s)
        d.polygon(P([(190, 95), (72, 108), (50, 172)]), fill=(255, 255, 255, 255), outline=yl, width=7 * s)
        d.polygon(P([(72, 108), (98, 126), (50, 172)]), fill=(226, 232, 240, 255), outline=yl, width=6 * s)
        im = im.resize((200, 200), Image.Resampling.LANCZOS)
        _PLANE.append(im)
    return _PLANE[0]

# ---------------------------------------------------------------- fix 4: flash, sparks, smoke
def glow_blob(img, x, y, sig, col, a):       # soft radial glow, kernel extends to 4 sigma (no square edge)
    r = int(4 * sig); x0, y0 = int(x) - r, int(y) - r; xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + 2 * r + 1), min(H, y0 + 2 * r + 1)
    if xa >= xb or ya >= yb: return img
    yy, xx = np.mgrid[ya:yb, xa:xb]; g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)).astype(np.float32)
    img[ya:yb, xa:xb] += g[..., None] * a * np.asarray(col, np.float32); return img
ORANGE = np.array([1.0, 0.58, 0.18], np.float32); HOTW = np.array([1.0, 0.95, 0.82], np.float32)
def fix4_effects(img, cam, f, tl_):
    k = f - SC[20]["f0"]; ox, oy = cam.fwd(*PHONE_BASE); zs = cam.z / 1.8
    if k == 0: img = img * 0.1 + 0.9            # white flash, 2 frames
    elif k == 1: img = img * 0.3 + 0.7
    # smoke wisps rising from the phone base once the sparks die down
    if tl_ > 0.70:
        bx0, by0, bw, bh = int(ox - 230), int(oy - 760), 460, 820
        lay = Image.new("L", (bw, bh), 0); d = ImageDraw.Draw(lay)
        for j in range(70):
            b = 0.70 + j * 0.022; age = tl_ - b
            if age <= 0: continue
            y = oy - by0 - 70 - 300 * age - 80 * age * age
            x = ox - bx0 + (h01(4, j) - 0.5) * 40 + 45 * math.sin(2.2 * age + j * 0.9) * age
            r = (7 + 34 * age) * zs; a = int(255 * 0.7 * min(1, age / 0.15) * max(0, 1 - age / 1.6))
            d.ellipse([x - r, y - r, x + r, y + r], fill=a)
        L = np.clip(np.asarray(lay.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32) / 255 * 1.5, 0, 0.7)
        xa, ya, xb, yb = max(0, bx0), max(0, by0), min(W, bx0 + bw), min(H, by0 + bh)
        if xa < xb and ya < yb:
            Lc = L[ya - by0:yb - by0, xa - bx0:xb - bx0][..., None]
            img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - Lc) + np.array([0.58, 0.58, 0.60], np.float32) * Lc
    # sparks: 1.2 s from the first frame of the shot (burst, then trailing off), gravity + fade.
    # Each frame shows the end of its 1/30 s exposure, so the very first frame (55.07 s) already has short streaks.
    te = tl_ + 1 / FPS
    if te < 1.2 + 1 / FPS:
        lay = Image.new("L", (W, H), 0); d = ImageDraw.Draw(lay)
        for j in range(380):
            b = 0.9 * h01(44, j, 1) ** 2.4; age = te - b; life = 0.22 + 0.38 * h01(44, j, 2)
            if age < 0 or age > life or b + life > 1.2: continue
            ang = math.radians(-176 + 172 * h01(44, j, 3)); sp = (600 + 1300 * h01(44, j, 4)) * zs
            vx, vy = sp * math.cos(ang), sp * math.sin(ang)
            p = lambda a: (ox + vx * a, oy + vy * a + 0.5 * 2000 * zs * a * a)
            x1, y1 = p(age); x0, y0 = p(max(0.0, age - 0.028))
            d.line([(x0, y0), (x1, y1)], fill=int(255 * (1 - age / life) ** 0.7), width=4 if j % 3 == 0 else 3)
        core = np.asarray(lay.filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)[..., None] / 255
        glow = np.asarray(lay.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)[..., None] / 255
        a = np.clip(core * 1.6, 0, 1)
        img = img * (1 - a) + (np.array([1.0, 0.45, 0.05], np.float32) if k < 2 else HOTW) * a   # saturated orange on the flash frames
        img = img + glow * ORANGE * 2.0
        burst = math.exp(-tl_ / 0.12) * 0.9 + 0.35 * max(0.0, 1 - tl_ / 1.2)
        img = glow_blob(img, ox, oy, 40, ORANGE, burst); img = glow_blob(img, ox, oy, 10, HOTW, burst)
    return img

# ---------------------------------------------------------------- frame
def render(f):
    t = f / FPS; sid = int(SCENE_OF[f]); s = SC[sid]; tl_ = t - s["start"]; u = tl_ / (s["end"] - s["start"])
    fx = fixed_shot(sid, f)
    if fx: cam, img = fx; name = None
    else:
        cam = camera(sid, f); name = frame_name(sid, f)
        img = cam.render(name)
    light = None; rain_on = 0.0; beam_cones = []
    # ---- per-scene overlays (pre-rain)
    if sid == 1 and name == "k01":
        lamps = [((0.345, 0.585), (0.62, 0.43)), ((0.585, 0.605), (0.80, 0.44)), ((0.735, 0.645), (0.94, 0.48))]
        for i, (o, tg) in enumerate(lamps):
            sw = 7 * math.sin(2 * math.pi * 0.45 * t + i * 2.1) + 2.5 * hn(t, 100 + i)
            beam_cones.append(cone_from(cam, o, tg, 12, 1.3, 0.36, sw))
    if sid == 2:
        lamps = [(0.30, 0.645), (0.555, 0.665), (0.70, 0.645)]; starts = [(0.16, 0.47), (0.66, 0.43), (0.88, 0.46)]
        spot = [(0.47, 0.485), (0.485, 0.49), (0.50, 0.485)]
        e = ease_out(tl_ / 0.9, 3)
        for i, o in enumerate(lamps):
            tg = (lerp(starts[i][0], spot[i][0], e), lerp(starts[i][1], spot[i][1], e))
            beam_cones.append(cone_from(cam, o, tg, 10, 1.15, 0.34, 1.5 * hn(t, 200 + i)))
    if sid == 3:
        beam_cones.append(cone_from(cam, (0.40, 0.712), (1.0, 0.775), 11, 1.35, 0.30, 10 * math.sin(2 * math.pi * 0.55 * tl_)))
    if sid == 4:
        beam_cones.append(cone_from(cam, (0.0, 0.68), (0.72, 0.36), 10, 1.15, 0.2, 2 * hn(t, 400)))
    if sid == 5:
        # girl trembling (1-2 px jitter, local)
        gx, gy = cam.fwd(0.56, 0.60)
        img = local_warp(img, gx, gy, 0.12 * cam.scale, 0.30 * cam.scale * H / W, 1.6 * (2 * h01(f, 1) - 1), 1.0 * (2 * h01(f, 2) - 1), 1.5)
        rv = ease_out((tl_ - 0.07) / 0.5, 2)                       # beam swings onto her
        c = cone_from(cam, (-0.02, 0.71), (0.56, 0.55), lerp(6, 11, rv), 1.3, lerp(0.15, 0.32, rv), lerp(22, 0, rv))
        beam_cones.append(c)
        lift = ease_io((tl_ - 0.25) / 0.7)
        mask = cones_layer([c[:5] + (1.0,)], glare=False)
        dark = 0.22 + 0.78 * np.maximum(np.clip(mask * 1.6, 0, 1), lift)
        img *= dark[..., None]
    if sid == 17:
        ring = any(a <= t <= b for a, b in RING)
        if ring:
            px, py = cam.fwd(0.455, 0.595)
            img = local_warp(img, px, py, 0.14 * cam.scale, 0.075 * cam.scale * H / W, 3.2 * (2 * h01(f, 7) - 1), 1.6 * (2 * h01(f, 8) - 1), 1.7)
    if sid == 15 and f >= F_15B:
        tb = (f - F_15B) / FPS
        if tb < 0.6:
            hx, hy = cam.fwd(0.5, 0.40)
            amp = 15 * math.sin(2 * math.pi * 6.5 * tb) * math.exp(-tb * 2.2)
            img = local_warp(img, hx, hy, 0.27 * cam.scale, 0.15 * cam.scale * (H / W), amp, 0, 1.9)
    # ---- flicker / brightness
    m = 1.0
    if sid == 11: m = 1 - 0.035 * (0.5 + 0.5 * hn(t * 3, 110))
    if sid == 15 and f >= F_15B:
        k = f - F_15B
        m = {1: 0.6, 2: 0.75, 5: 0.55, 6: 0.85, 9: 0.62, 10: 0.9}.get(k, 1.0)
    if sid == 16:
        k = f - s["f0"]; m = {18: 0.9, 19: 0.82, 20: 0.95, 57: 0.88, 58: 0.93, 88: 0.86, 89: 0.95}.get(k, 1.0) - 0.015 * (0.5 + 0.5 * hn(t * 4, 160))
    if sid == 22:
        k = f - s["f0"]; m = {26: 0.6, 27: 0.82, 28: 0.55, 29: 0.9}.get(k, 1.0)
    if m != 1.0: img *= m
    # ---- beams + lit rain + glitter
    if beam_cones:
        light = cones_layer(beam_cones); img = screen_blend(img, light)
        if sid in (3, 4, 5):
            gl = np.zeros_like(img); glitter(gl, beam_cones[0], t, 110 if sid == 4 else 70, 30 + sid, 0.9 if sid == 4 else 0.6)
            img += gl
    if sid <= 9:
        rain_on = 1.0 if sid < 9 else 1 - ease_io(u * 1.05)
    if rain_on > 0.001:
        ra = rain_alpha(t); A = (0.75 * ra["far"] + ra["near"]) * 0.35 * rain_on
        img = img * (1 - A[..., None]) + RAIN_COL * A[..., None]
        if light is not None: img += (ra["near"] + 0.5 * ra["far"])[..., None] * np.clip(light, 0, 1)[..., None] * WARM * 0.55 * rain_on
    # ---- particles
    if sid == 19:
        for (p0, p1, d0, it) in (((0.600, 0.425), (0.604, 0.530), 0.15, 1.0), ((0.305, 0.43), (0.31, 0.50), 0.9, 0.55)):
            uu = ease_io((tl_ - d0) / 2.2)
            if tl_ > d0:
                x, y = cam.fwd(lerp(p0[0], p1[0], uu), lerp(p0[1], p1[1], uu)); x0, y0 = cam.fwd(*p0)
                gl = np.zeros_like(img)
                for k in range(12):  # faint wet trail
                    q = k / 12; splat(gl, lerp(x0, x, q), lerp(y0, y, q), 1.6, (1, 1, 1), 0.07 * it)
                tw = 0.75 + 0.25 * math.sin(t * 9)
                splat(gl, x, y, 3.2, (1, 1, 1), 0.55 * it * tw); splat(gl, x - 1.5, y - 2, 1.3, (1, 1, 1), 0.9 * it * tw)
                img += gl
    if sid == 20:
        img = fix4_effects(img, cam, f, tl_)
    if False:
        ox, oy = cam.fwd(0.21, 0.665)
        lay = Image.new("L", (W, H), 0); d = ImageDraw.Draw(lay)
        for k in range(150):
            b = 0.55 * h01(20, k, 1) ** 1.6; age = tl_ - b; life = 0.22 + 0.35 * h01(20, k, 2)
            if age < 0 or age > life: continue
            ang = math.radians(-175 + 170 * h01(20, k, 3)); sp = 350 + 900 * h01(20, k, 4)
            vx, vy = sp * math.cos(ang), sp * math.sin(ang)
            p = lambda a: (ox + vx * a, oy + vy * a + 0.5 * 1800 * a * a)
            x1, y1 = p(age); x0, y0 = p(max(0, age - 0.03))
            br = int(255 * (1 - age / life) ** 0.7)
            d.line([(x0, y0), (x1, y1)], fill=br, width=3)
        L1 = np.asarray(lay.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255
        L2 = np.asarray(lay.filter(ImageFilter.GaussianBlur(7)), dtype=np.float32) / 255
        glow = math.exp(-tl_ / 0.12) * 0.9 + 0.25 * max(0, 1 - tl_ / 0.6)
        gl = np.zeros((H, W, 3), np.float32); splat(gl, ox, oy, 26, SPARK, glow); splat(gl, ox, oy, 8, (1, 1, 1), glow)
        img += L1[..., None] * np.array([1, 1, 1], np.float32) * 1.2 + L2[..., None] * SPARK * 1.6 + gl
        if tl_ < 0.14: img += SPARK * 0.55 * (1 - tl_ / 0.14)   # short flash
    if False:
        for (ex, ey, seed, sc_) in ((0.765, 0.64, 1, 1.0), (0.80, 0.30, 2, 0.8)):
            sx, sy = cam.fwd(ex, ey)
            bx0, by0 = int(sx - 160), int(sy - 620); bw, bh = 320, 660
            lay = Image.new("L", (bw, bh), 0); d = ImageDraw.Draw(lay)
            for k in range(60):
                life = 2.4; b = k * 0.07 - 2.4 + (h01(seed, k) * 0.05)
                age = (tl_ - b) % (60 * 0.07)
                if age > life: continue
                y = sy - by0 - 75 * age - 10 * age * age; x = sx - bx0 + 14 * math.sin(1.4 * age + k * 0.7) * age + 6 * (h01(seed, k, 2) - 0.5)
                r = 6 + 16 * age; a = int(255 * 0.5 * sc_ * min(1, age / 0.25) * (1 - age / life))
                d.ellipse([x - r, y - r, x + r, y + r], fill=a)
            L = np.asarray(lay.filter(ImageFilter.GaussianBlur(9)), dtype=np.float32) / 255 * 0.42
            xa, ya, xb, yb = max(0, bx0), max(0, by0), min(W, bx0 + bw), min(H, by0 + bh)
            if xa < xb and ya < yb:
                Lc = L[ya - by0:yb - by0, xa - bx0:xb - bx0][..., None]
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - Lc) + np.array([0.82, 0.82, 0.84], np.float32) * Lc
    # ---- flashes and fades
    if sid == 1 and f in (12, 13):
        img[:] = (1.0, 1.0, 1.0) if f == 12 else FLASH_BLUE
    if sid == 1 and 14 <= f <= 18:
        img = img + FLASH_BLUE * 0.28 * (1 - (f - 14) / 5)
    if sid == 5 and f - s["f0"] in (0, 1):
        img[:] = (1.0, 1.0, 1.0) if f == s["f0"] else FLASH_BLUE
    elif sid == 5 and f - s["f0"] < 7:
        img = img + FLASH_BLUE * 0.35 * (1 - (f - s["f0"] - 2) / 5)
    if sid == 23: img *= 0.85
    if sid == 23 and f >= F_FADE0:
        img *= max(0.0, 1 - (f - F_FADE0 + 1) / (F_FADE1 - F_FADE0))
    img = np.clip(img, 0, 1)
    # ---- graphics: paper plane (scene 16)
    if sid == 16 and f >= F_JON:
        tp = (f - F_JON) / FPS; ax, ay = cam.fwd(0.168, 0.362)
        pl = plane_sprite()
        if tp < 0.14:
            sc_ = 0.55 + 0.45 * ease_out_back(tp / 0.14); x, y, ang = ax, ay - 30 * ease_out(tp / 0.14), 28
        else:
            q = clamp((tp - 0.14) / 0.62, 0, 1.2) ** 1.5
            P0, P1, P2 = np.array([ax, ay - 30]), np.array([ax + 220, ay - 300]), np.array([W + 220, -260.0])
            pos = (1 - q) ** 2 * P0 + 2 * (1 - q) * q * P1 + q * q * P2; tan = 2 * (1 - q) * (P1 - P0) + 2 * q * (P2 - P1)
            x, y = pos; ang = -math.degrees(math.atan2(tan[1], tan[0])); sc_ = 1 + 0.25 * q
        if -200 < x < W + 200 and -200 < y < H + 200:
            spr = pl.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True)
            spr = spr.resize((int(spr.width * 0.9 * sc_), int(spr.height * 0.9 * sc_)), Image.Resampling.BICUBIC)
            sh = Image.new("RGBA", spr.size, (0, 0, 0, 0)); sh.putalpha(spr.split()[3].filter(ImageFilter.GaussianBlur(8)).point(lambda v: int(v * 0.45)))
            arr = np.asarray(sh, np.float32) / 255; paste(img, arr, x + 6, y + 10)
            paste(img, np.asarray(spr, np.float32) / 255, x, y)
    # ---- text: hook, 027, Davomi bor, subtitles
    if sid in (1, 2):
        paste(img, text_sprite("Yoʻqolgan Sardor\noʻrniga kim chiqdi?", 92, (1, 1, 1), 7, 940, FONT), W / 2, 450)
    if sid == 11 and f >= F_NOL:
        k = f - F_NOL; x, y = cam.fwd(0.42, 0.335)
        paste(img, text_sprite("027", 230, YEL, 9), x, y, 0.6 + 0.4 * ease_out_back(k / 6), min(1, (k + 1) / 2))
    if sid == 23:
        k = f - F_DAV
        paste(img, text_sprite("Davomi bor", 150, (1, 1, 1), 8, 900), W / 2, 880, 0.82 + 0.18 * ease_out_back(k / 6) + 0.01 * math.sin(t * 3), min(1, (k + 1) / 2))
    if f not in GAP_FRAMES:
        for on, off, txt, key in SUBS:
            if on <= f < off:
                spr = text_sprite(txt, 124, YEL if key else (1, 1, 1), 6, SUB_MAXW)
                k = f - on; paste(img, spr, W / 2, SUB_Y, 0.88 + 0.12 * ease_out(k / 3), 1.0)
                break
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

def render_bytes(f): return render(f).tobytes()

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "frames":   # preview: render frames to PNG
        out = sys.argv[2]; os.makedirs(out, exist_ok=True)
        for a in sys.argv[3:]:
            f = int(a); Image.fromarray(render(f)).save(os.path.join(out, f"f{f:04d}.png")); print("ok", f, SCENE_OF[f])
    elif mode == "video":
        out = sys.argv[2]; procs = int(os.environ.get("PROCS", "4"))
        from multiprocessing import Pool
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
               "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-profile:v", "high", "-g", "60", out]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        with Pool(procs) as pool:
            for i, b in enumerate(pool.imap(render_bytes, range(NF), chunksize=6)):
                p.stdin.write(b)
                if i % 150 == 0: print(f"frame {i}/{NF}", flush=True)
        p.stdin.close(); p.wait(); print("video done", out)
