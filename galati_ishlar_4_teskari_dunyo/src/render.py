# Render «Teskari dunyo» (G'alati ishlar, 4-qism): camera moves, overlays and subtitles over the Flow frames.
import os, sys, json, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
from script_data import FRAME_FILES

W, H, FPS = 1080, 1920, 30
SW, SH = 756, 1344
K = W / SW
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, '..', 'fonts', 'InterDisplay-ExtraBold.otf')
CREAM = (246, 238, 222)
SUB_Y = 1390            # subtitle centre (lower third, above the bottom UI zone)
SUB_MAXW = 780
TOP_Y = 350             # on-screen text centre (top third, below the top UI zone)

def c01(x): return 0.0 if x < 0 else 1.0 if x > 1 else x
def lerp(a, b, t): return a + (b - a) * t
def eio(x): x = c01(x); return -(math.cos(math.pi * x) - 1) / 2
def eout(x): x = c01(x); return 1 - (1 - x) ** 3
def eback(x, s=1.7): x = c01(x) - 1; return x * x * ((s + 1) * x + s) + 1
def damped(t, f, dec): return 0.0 if t < 0 else math.exp(-dec * t) * math.sin(2 * math.pi * f * t)
def shake(t, amp, seed, f=(7.1, 11.3, 4.3)):
    r = np.random.default_rng(seed).uniform(0, 6.28, 6)
    dx = amp * (0.5 * math.sin(2 * math.pi * f[0] * t + r[0]) + 0.3 * math.sin(2 * math.pi * f[1] * t + r[1]) + 0.2 * math.sin(2 * math.pi * f[2] * t + r[2]))
    dy = amp * (0.5 * math.sin(2 * math.pi * f[1] * t + r[3]) + 0.3 * math.sin(2 * math.pi * f[0] * t + r[4]) + 0.2 * math.sin(2 * math.pi * f[2] * t + r[5]))
    return dx, dy

G = {}

# ------------------------------------------------------------------ sprites
def text_sprite(text, size, color, maxw=None, shadow=True):
    font = ImageFont.truetype(FONT, size)
    if maxw:
        while max(font.getlength(l) for l in text.split('\n')) > maxw and size > 40:
            size -= 4; font = ImageFont.truetype(FONT, size)
    lines = text.split('\n')
    asc, desc = font.getmetrics(); lh = int((asc + desc) * 1.08)
    tw = int(max(font.getlength(l) for l in lines)); th = lh * len(lines)
    pad = 40
    im = Image.new('RGBA', (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    mask = Image.new('L', im.size, 0); d = ImageDraw.Draw(mask)
    for i, l in enumerate(lines):
        d.text(((im.size[0] - font.getlength(l)) / 2, pad + i * lh), l, font=font, fill=255)
    out = Image.new('RGBA', im.size, (0, 0, 0, 0))
    if shadow:
        sh1 = mask.filter(ImageFilter.GaussianBlur(12)).point(lambda v: int(v * 0.70))
        sh2 = mask.filter(ImageFilter.GaussianBlur(3)).point(lambda v: int(v * 0.55))
        for sh, off in ((sh1, 6), (sh2, 2)):
            layer = Image.new('RGBA', im.size, (8, 6, 4, 0)); layer.putalpha(sh)
            out.alpha_composite(layer, (0, off))
    fill = Image.new('RGBA', im.size, color + (0,)); fill.putalpha(mask)
    out.alpha_composite(fill)
    a = np.asarray(out).astype(np.float32) / 255
    return a  # straight RGBA

def plane_sprite(size=210):
    """flat cream-white paper plane, nose pointing right (rotate with blit)"""
    s = 4; n = size * s
    im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * n, y * n) for x, y in pts]
    top = [(0.04, 0.16), (0.98, 0.50), (0.34, 0.56)]
    low = [(0.34, 0.56), (0.98, 0.50), (0.44, 0.88)]
    fold = [(0.34, 0.56), (0.44, 0.88), (0.39, 0.66)]
    d.polygon(P(top), fill=(248, 242, 228, 255))
    d.polygon(P(low), fill=(222, 212, 192, 255))
    d.polygon(P(fold), fill=(190, 178, 156, 255))
    d.line(P([(0.34, 0.56), (0.98, 0.50)]), fill=(200, 189, 167, 255), width=s * 3)
    im = im.resize((size, size), Image.LANCZOS)
    pad = 36; big = Image.new('RGBA', (size + 2 * pad, size + 2 * pad), (0, 0, 0, 0))
    sh = Image.new('RGBA', big.size, (10, 8, 6, 0))
    m = Image.new('L', big.size, 0); m.paste(im.getchannel('A'), (pad, pad + 10))
    sh.putalpha(m.filter(ImageFilter.GaussianBlur(11)).point(lambda v: int(v * 0.6)))
    big.alpha_composite(sh); big.alpha_composite(im, (pad, pad))
    return np.asarray(big).astype(np.float32) / 255

def blit(f, spr, cx, cy, scale=1.0, angle=0.0, alpha=1.0):
    """composite a straight-RGBA sprite centred at (cx, cy), scaled and rotated (degrees, ccw)"""
    if alpha <= 0.002 or scale <= 0.01: return
    h, w = spr.shape[:2]
    if scale != 1.0 or angle != 0.0:
        diag = int(math.ceil(math.hypot(w, h) * scale)) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        M[0, 2] += diag / 2 - w / 2; M[1, 2] += diag / 2 - h / 2
        pm = spr.copy(); pm[..., :3] *= pm[..., 3:4]           # premultiply for clean edges
        pm = cv2.warpAffine(pm, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        a = pm[..., 3:4]; rgb = np.where(a > 1e-4, pm[..., :3] / np.maximum(a, 1e-4), 0)
        spr = np.concatenate([rgb, a], -1); h = w = diag
    x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb: return
    s = spr[ya - y0:yb - y0, xa - x0:xb - x0]
    a = s[..., 3:4] * alpha
    f[ya:yb, xa:xb] = f[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a

def radial_glow(f, cx, cy, radius, color, strength):
    if strength <= 0: return
    r = int(radius * 3)
    xa, ya, xb, yb = max(int(cx) - r, 0), max(int(cy) - r, 0), min(int(cx) + r, W), min(int(cy) + r, H)
    if xa >= xb or ya >= yb: return
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(np.float32)
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (radius ** 2)
    g = (np.exp(-d2) * strength)[..., None]
    f[ya:yb, xa:xb] = 1 - (1 - f[ya:yb, xa:xb]) * (1 - g * np.array(color, np.float32))   # screen blend

# ------------------------------------------------------------------ camera
def camera(sid, u, d, p, t):
    """-> zoom (1 = full frame), centre (normalized), rotation (deg), shake (output px)"""
    ev = G['ev']; z, cx, cy, rot, dx, dy = 1.04, 0.5, 0.5, 0.0, 0.0, 0.0
    if sid == '1a':      # fast push-in 105 -> 115 % + small shake, jolts on each knock
        z = 1.05 + 0.10 * eout(u / 1.3); cx, cy = 0.47, 0.455
        dx, dy = shake(t, 4.0, 1)
        for tk in G['knocks']: dy += 9 * damped(t - tk, 9, 12); dx += 3 * damped(t - tk, 7, 12)
    elif sid == '1b':    # quick shake, slight rotation (+ motion blur in fx)
        z = 1.10 + 0.04 * p; cx, cy = 0.46, 0.47
        rot = 2.4 * math.sin(2 * math.pi * 1.4 * u + 0.4) * (1 - 0.5 * p)
        a = 11 * (1 - 0.6 * p); dx, dy = shake(t, a, 2, (8.3, 12.7, 5.1))
        dy += 10 * damped(t - 3.22, 8, 10)
    elif sid == '1c':    # very slow push-in, no shake
        z = 1.04 + 0.05 * eio(p); cx, cy = 0.5, 0.30
    elif sid == '2a':
        z = 1.03 + 0.06 * eio(p); cx, cy = 0.55, 0.45
    elif sid == '2b':    # quick punch-in on the bite
        z = 1.04 + 0.10 * eback(u / 0.22) + 0.03 * p; cx, cy = 0.42, 0.45
    elif sid == '2c':    # slow pan left -> right
        z = 1.16; cx = lerp(0.40, 0.60, eio(p)); cy = 0.50
    elif sid == '2d':
        z = 1.03 + 0.05 * eio(p); cx, cy = 0.50, 0.42
    elif sid == '3a':    # slow dolly toward the photo
        z = 1.03 + 0.19 * eio(p); cx = lerp(0.45, 0.18, eio(p)); cy = lerp(0.45, 0.32, eio(p))
    elif sid == '3b':    # slow push-in on the finger
        z = 1.04 + 0.14 * eio(p); cx, cy = 0.50, 0.55
    elif sid == '4':     # slow push-in on MUBOSHER's eyes
        z = 1.03 + 0.17 * eio(p); cx = lerp(0.52, 0.60, eio(p)); cy = lerp(0.40, 0.20, eio(p))
    elif sid == '5a':    # sharp 20-degree rotation and back (+ flash in fx)
        z = 1.06 + 0.06 * p; cx, cy = 0.46, 0.47
        if u < 0.11: rot = 20 * eout(u / 0.11)
        elif u < 0.19: rot = 20
        else: rot = 20 * (1 - eio((u - 0.19) / 0.30))
    elif sid == '5b':    # slow tilt down
        z = 1.15; cx = 0.5; cy = lerp(0.40, 0.62, eio(p))
    elif sid == '5c':
        z = 1.03 + 0.12 * eio(p); cx, cy = 0.50, 0.52
    elif sid == '5d':    # slow push-in from a low angle
        z = 1.03 + 0.11 * eio(p); cx = 0.5; cy = lerp(0.45, 0.30, eio(p))
    elif sid == '6a':    # gentle pan
        z = 1.12; cx = lerp(0.44, 0.56, eio(p)); cy = 0.45
    elif sid == '6b':    # slight rotation following the globe
        z = 1.14; cx, cy = 0.60, 0.48; rot = lerp(-3.0, 3.0, eio(p))
    elif sid == '7a':
        z = 1.02 + 0.05 * eio(p); cx, cy = 0.45, 0.45
    elif sid == '7b':    # push-in toward her face, shake grows with the crackle
        z = 1.04 + 0.12 * eio(p); cx, cy = 0.42, 0.36
        fi = min(int(t * FPS), len(G['crk']) - 1)
        dx, dy = shake(t, 1.0 + 5.0 * G['crk'][fi], 3, (9.1, 13.3, 6.2))
    elif sid == '8a':    # almost still push-in
        z = 1.02 + 0.02 * p; cx, cy = 0.5, 0.5
    elif sid == '8b':    # very slow push-in toward the indicator light
        z = 1.03 + 0.05 * eio(p); cx, cy = 0.517, 0.477
    elif sid == '9a':
        z = 1.03 + 0.09 * eio(p); cx, cy = 0.45, 0.33
    elif sid == '9b':    # slow pan
        z = 1.12; cx = lerp(0.56, 0.44, eio(p)); cy = 0.45
    elif sid == '10':    # quick shake on the shout, then hold
        z = 1.05 + 0.02 * p; cx, cy = 0.42, 0.42
        ts = ev['sardor_shout_start']
        if t >= ts:
            a = 14 * math.exp(-(t - ts) / 0.22); dx, dy = shake(t, a, 4, (11.2, 15.7, 7.3))
    elif sid == '11a':   # slow push-in toward the figure
        z = 1.03 + 0.12 * eio(p); cx, cy = 0.49, 0.57
    elif sid == '11b':   # slow drift
        z = 1.10; cx = lerp(0.47, 0.53, eio(p)); cy = lerp(0.50, 0.47, eio(p))
    elif sid == '11c':
        z = 1.03 + 0.07 * eio(p); cx, cy = 0.42, 0.48
    elif sid == '11d':   # wider than 11a, hold; ends on the flipped board
        z = 1.0 + 0.012 * p; cx, cy = 0.5, 0.5
    return z, cx, cy, rot, dx, dy

def matrix(z, cx, cy, rot, dx, dy):
    th = math.radians(rot); c, s = math.cos(th), math.sin(th); ac, as_ = abs(c), abs(s)
    m = abs(dx) + abs(dy)
    S = K * z
    S = max(S, (540 * ac + 960 * as_ + m) / (SW / 2), (540 * as_ + 960 * ac + m) / (SH / 2))
    ex = (540 * ac + 960 * as_ + m) / S; ey = (540 * as_ + 960 * ac + m) / S
    px = min(max(cx * SW, ex), SW - ex); py = min(max(cy * SH, ey), SH - ey)
    R = np.array([[c, -s], [s, c]]) * S
    off = np.array([W / 2 + dx, H / 2 + dy]) - R @ np.array([px, py])
    return np.hstack([R, off[:, None]]).astype(np.float64)

def warp(src, M):
    return cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT101)

def tp(M, x, y):   # normalized source point -> output px
    v = M @ np.array([x * SW, y * SH, 1.0]); return float(v[0]), float(v[1])

# ------------------------------------------------------------------ init
def init(frames_dir, tl_path, env_path):
    tl = json.load(open(tl_path)); env = json.load(open(env_path))
    G['scenes'] = tl['scenes']; G['subs'] = tl['subs']; G['ev'] = tl['events']
    G['knocks'] = env['knocks']
    le = np.array(env['lullaby_env']); k = np.ones(5) / 5
    G['lenv'] = np.convolve(le, k, 'same'); G['crk'] = np.array(env['crackle_env'])
    G['img'] = {}
    for sid, fn in FRAME_FILES.items():
        im = cv2.cvtColor(cv2.imread(os.path.join(frames_dir, fn)), cv2.COLOR_BGR2RGB)
        if im.shape[:2] != (SH, SW): im = cv2.resize(im, (SW, SH), interpolation=cv2.INTER_LANCZOS4)
        G['img'][sid] = im
    r = np.random.default_rng(9)
    G['grain'] = [cv2.resize(r.standard_normal((H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * 0.011
                  for _ in range(8)]
    G['sub_spr'] = {}
    G['top'] = {"hook": text_sprite("Sardor qayerda?\nJavob taxtada", 86, CREAM, maxw=880),
                "2a": text_sprite("Bir soat oldin", 86, CREAM, maxw=880),
                "11d": text_sprite("Davomi bor", 96, CREAM, maxw=880)}
    G['plane'] = plane_sprite(210)
    pr = np.random.default_rng(12); n = 130
    G['fib'] = dict(x=pr.uniform(-60, W + 60, n), y=pr.uniform(-60, H + 60, n), vx=pr.uniform(-14, 10, n),
                    vy=pr.uniform(10, 34, n), L=pr.uniform(16, 52, n), ang=pr.uniform(0, 6.28, n),
                    spin=pr.uniform(-0.5, 0.5, n), bend=pr.uniform(-0.6, 0.6, n), a=pr.uniform(0.35, 0.80, n),
                    th=pr.choice([1, 2, 2, 3], n), sway=pr.uniform(0.2, 0.7, n), ph=pr.uniform(0, 6.28, n),
                    g=pr.uniform(0.66, 0.88, n))
    G['blurk'] = {}

def scene_at(fi):
    for s in G['scenes']:
        if s['f0'] <= fi < s['f1']: return s
    return G['scenes'][-1]

def line_kernel(L, ang):
    key = (L, ang)
    if key not in G['blurk']:
        k = np.zeros((L, L), np.float32); c = L // 2
        dx, dy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        cv2.line(k, (int(c - dx * c), int(c - dy * c)), (int(c + dx * c), int(c + dy * c)), 1.0, 1, cv2.LINE_AA)
        G['blurk'][key] = k / k.sum()
    return G['blurk'][key]

# ------------------------------------------------------------------ frame
def render(fi):
    t = fi / FPS; sc = scene_at(fi); sid = sc['id']
    d = sc['end'] - sc['start']; u = t - sc['start']; p = c01(u / d)
    src = G['img'][sc['frame']]
    cam = camera(sid, u, d, p, t); M = matrix(*cam)
    # motion blur: sub-frame average where the camera moves fast
    sub = 0
    if sid == '1b': sub = 4
    elif sid == '5a' and u < 0.5: sub = 5
    elif sid == '2b' and u < 0.22: sub = 3
    if sub:
        acc = np.zeros((H, W, 3), np.float32)
        for k in range(sub):
            tt = t + (k / (sub - 1) - 0.5) * (1.6 / FPS)
            acc += warp(src, matrix(*camera(sid, tt - sc['start'], d, c01((tt - sc['start']) / d), tt))).astype(np.float32)
        f = acc / (255 * sub)
    else:
        f = warp(src, M).astype(np.float32) / 255
    ev = G['ev']

    if sid == '1b':          # motion-blur streaks
        s = 0.42 * (1 - 0.7 * p)
        f = f * (1 - s) + cv2.filter2D(f, -1, line_kernel(41, -28)) * s
        for k in range(5):
            q = (u * 2.2 + k * 0.23) % 1.3
            if q < 1.0:
                y0 = int(-200 + q * 2400 + k * 120); x0 = int(k * 230 - 100)
                lay = np.zeros((H, W), np.float32)
                cv2.line(lay, (x0, y0), (x0 + 520, y0 - 280), 1.0, 3, cv2.LINE_AA)
                lay = cv2.GaussianBlur(lay, (0, 0), 3)[..., None] * 0.16 * (1 - p)
                f = 1 - (1 - f) * (1 - lay)
    if sid == '2a' and fi - sc['f0'] < 6:     # 6-frame soft rewind flicker at the cut
        k = fi - sc['f0']; w = 1 - k / 6
        r = np.random.default_rng(100 + k)
        for _ in range(3):
            y0 = int(r.uniform(0, H - 140)); hh = int(r.uniform(30, 130)); sh = int(r.uniform(-1, 1) * 34 * w)
            f[y0:y0 + hh] = np.roll(f[y0:y0 + hh], sh, axis=1)
        cs = int(8 * w); f[..., 0] = np.roll(f[..., 0], cs, axis=1); f[..., 2] = np.roll(f[..., 2], -cs, axis=1)
        gray = f.mean(2, keepdims=True); f = f * (1 - 0.4 * w) + gray * 0.4 * w
        f *= [1.22, 0.86, 1.16, 0.90, 1.08, 0.97][k]
        yb = int(H * (0.18 + 0.13 * k)); band = r.uniform(0.6, 1.0, (22, W, 1)).astype(np.float32)
        f[yb:yb + 22] = f[yb:yb + 22] * (1 - 0.35 * w) + band * 0.35 * w
    if sid == '5a':          # short flash on the turn
        fl = 0.8 * math.exp(-((u - 0.11) / 0.07) ** 2)
        f = f * (1 - fl) + fl
    if sid == '8a':          # light flicker of the bulb
        m = 1 + 0.02 * math.sin(2 * math.pi * 7.3 * u) * math.sin(2 * math.pi * 2.1 * u)
        for td, dep in ((0.30, .11), (0.37, .08), (0.95, .12), (1.48, .09), (1.55, .07)):
            m -= dep * math.exp(-((u - td) / 0.03) ** 2)
        f *= m
        bx, by = tp(M, 0.502, 0.232)
        radial_glow(f, bx, by, 95, (1.0, 0.82, 0.55), 0.22 * m ** 6)
    if sid == '8b':          # indicator glow pulses with the lullaby
        lv = float(G['lenv'][min(fi, len(G['lenv']) - 1)])
        lx, ly = tp(M, 0.517, 0.477); sc_ = M[0, 0] ** 2 + M[1, 0] ** 2
        radial_glow(f, lx, ly, 70, (1.0, 0.32, 0.16), 0.20 + 0.55 * lv)
        radial_glow(f, lx, ly, 16, (1.0, 0.55, 0.40), 0.35 + 0.60 * lv)
    if sid == '10' and t < ev['sardor_shout_end'] - 0.5 / FPS:   # radio light, off at the end of «Sardor»
        lx, ly = tp(M, 0.293, 0.495); cr = float(G['crk'][min(fi, len(G['crk']) - 1)])
        radial_glow(f, lx, ly, 40, (1.0, 0.36, 0.18), 0.45 + 0.2 * cr)
        radial_glow(f, lx, ly, 10, (1.0, 0.6, 0.45), 0.7)
    if sid == '11b':         # slow grey fibre-like particles
        P = G['fib']; lay = np.zeros((H, W), np.float32); col = np.zeros((H, W), np.float32)
        for i in range(len(P['x'])):
            x = (P['x'][i] + P['vx'][i] * t + 18 * math.sin(P['sway'][i] * t + P['ph'][i])) % (W + 120) - 60
            y = (P['y'][i] + P['vy'][i] * t) % (H + 120) - 60
            a0 = P['ang'][i] + P['spin'][i] * t; L = P['L'][i]
            pts = []
            for j in range(5):
                s = (j / 4 - 0.5) * L; aa = a0 + P['bend'][i] * (j / 4 - 0.5)
                pts.append((x + s * math.cos(aa), y + s * math.sin(aa)))
            pts = np.array(pts, np.int32).reshape(-1, 1, 2)
            cv2.polylines(lay, [pts], False, float(P['a'][i]), int(P['th'][i]), cv2.LINE_AA)
            cv2.polylines(col, [pts], False, float(P['g'][i]), int(P['th'][i]), cv2.LINE_AA)
        lay = cv2.GaussianBlur(lay, (0, 0), 0.8)
        fade = c01(u / 0.4) * c01((d - u) / 0.25 + 0.0001)
        a = (lay * fade)[..., None]; g = np.maximum(col, 0.55)[..., None]
        tint = np.concatenate([g * 0.96, g * 0.99, g * 1.04], -1)
        f = f * (1 - a) + tint * a

    f += G['grain'][fi % 8][..., None]   # subtle film grain

    # on-screen text (top third)
    if sid in ('1a', '1b', '1c'):
        spr = G['top']['hook']; blit(f, spr, W / 2, TOP_Y)
    elif sid == '2a':
        blit(f, G['top']['2a'], W / 2, TOP_Y)
    elif sid == '11d' and t >= ev['davomi'] - 0.5 / FPS:
        k = (t - ev['davomi']) / 0.18
        blit(f, G['top']['11d'], W / 2, TOP_Y, scale=0.82 + 0.18 * eback(k))
    # CTA icon: paper plane next to the radio at «do'stingizga», flies out at «jo'nating»
    if sid == '11c' and t >= ev['dostingizga'] - 0.5 / FPS:
        ax, ay = tp(M, 0.135, 0.55)
        ta, tf = ev['dostingizga'], ev['jonating']
        if t < tf:
            k = (t - ta) / 0.25
            blit(f, G['plane'], ax, ay + 6 * math.sin(2 * math.pi * 1.2 * (t - ta)), scale=max(0.01, eback(k)), angle=25 + 4 * math.sin(2 * math.pi * 0.9 * (t - ta)))
        else:
            def path(q):
                q = c01(q) ** 1.7
                p0 = np.array([ax, ay]); p1 = p0 + np.array([170, -300]); p2 = np.array([W + 260.0, 120.0])
                return (1 - q) ** 2 * p0 + 2 * (1 - q) * q * p1 + q ** 2 * p2
            q = (t - tf) / 0.5
            if q < 1.0:
                for g_, al in ((0.10, 0.12), (0.05, 0.25), (0.0, 1.0)):
                    qq = q - g_
                    if qq < 0: continue
                    pos = path(qq); nx = path(qq + 0.02) - pos
                    ang = math.degrees(math.atan2(-nx[1], nx[0])) if np.linalg.norm(nx) > 1e-3 else 25
                    ang = lerp(25, ang, c01(qq * 4))
                    blit(f, G['plane'], pos[0], pos[1], scale=1 + 0.3 * qq, angle=ang, alpha=al)
    # subtitle: one word at a time, exactly on its onset
    for s in G['subs']:
        a0, a1 = int(round(s['start'] * FPS)), int(round(s['end'] * FPS))
        if a0 <= fi < max(a1, a0 + 1):
            if s['text'] not in G['sub_spr']:
                G['sub_spr'][s['text']] = text_sprite(s['text'], 112, (255, 255, 255), maxw=SUB_MAXW)
            age = fi - a0
            blit(f, G['sub_spr'][s['text']], W / 2, SUB_Y, scale=(0.9, 0.96, 1.0)[min(age, 2)])
            break
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()

def main(frames_dir, tl_path, env_path, out_mp4, nframes=None, only=None):
    tl = json.load(open(tl_path))
    total = tl['events']['total']; N = int(round(total * FPS))
    frames = list(range(N)) if not only else [int(x) for x in only.split(',')]
    if out_mp4.endswith('.png') or only:
        init(frames_dir, tl_path, env_path)
        for fi in frames:
            buf = np.frombuffer(render(fi), np.uint8).reshape(H, W, 3)
            Image.fromarray(buf).save(out_mp4.replace('.png', f'_{fi:04d}.png'))
        return
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
           '-profile:v', 'high', '-movflags', '+faststart', out_mp4]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import threading
    sem = threading.BoundedSemaphore(48)      # bound the frames waiting for the encoder
    def feed():
        for fi in frames:
            sem.acquire(); yield fi
    with Pool(4, initializer=init, initargs=(frames_dir, tl_path, env_path)) as pool:
        for k, buf in enumerate(pool.imap(render, feed(), chunksize=2)):
            pr.stdin.write(buf); sem.release()
            if k % 150 == 0: print('frame', k, '/', N, flush=True)
    pr.stdin.close(); pr.wait()
    print('video frames', N)

if __name__ == '__main__':
    main(*sys.argv[1:5], only=(sys.argv[5] if len(sys.argv) > 5 else None))
