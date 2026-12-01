#!/usr/bin/env python3
"""DEKABR: wordless 15 s vertical video. Text, timing and colours come from spec.json; frame(t) is pure."""
import json, math, os, re, sys, subprocess, time
from multiprocessing import Pool
import numpy as np, cairo
from scipy import signal, ndimage
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
SP = json.load(open(os.path.join(HERE, 'spec.json'), encoding='utf-8'))
W, H = map(int, SP['output']['resolution'].split('x'))
FPS = SP['output']['fps']
NF = int(re.search(r'(\d+) frames', SP['output']['duration'])[1])
SR, SPF = 48000, 48000 // SP['output']['fps']
WORK = os.environ.get('WORK', os.path.join(HERE, 'work'))
OUT = os.path.join(HERE, 'dekabr_2026.mp4')
num = lambda s: [int(x) for x in re.findall(r'\d+', s)]
rx = lambda p, s, f=int: f(re.search(p, s)[1])

# ---------- data ----------
SCN = {s['id']: dict(s, a=num(s['frames'])[0], b=num(s['frames'])[1]) for s in SP['scenes']}
FT = SP['fire_timeline']
MONTHS = rx(r'top to bottom: ([A-Z, ]+);', SP['style']['cubes'], str).split(', ')
IG = [FT['ignite_frames'][m] for m in MONTHS[:11]]
ATT0, ATT1 = rx(r'frame (\d+):', FT['dekabr_attempt']), rx(r'until frame (\d+)', FT['dekabr_attempt'])
DIE = IG[2:] + [ATT0, ATT1]
CNT = [(int(n), int(f)) for n, f in re.findall(r'(\d+) at (\d+)', FT['counter_frames'])]
assert all(sum(d <= f for d in DIE) == n for n, f in CNT)
LEAD = rx(r'starting (\d+) frames', FT['row_jumps'])
ARCS = [(MONTHS.index(a), MONTHS.index(b), FT['ignite_frames'][b] - LEAD) for a, b in re.findall(r'([A-Z]+)→([A-Z]+)', FT['row_jumps'])]
S4, S5, S6 = SCN[4]['a'], SCN[5]['a'], SCN[6]['a']
LOOP = rx(r'Loop on (\d+)', SCN[6]['visual'])
HB = SP['sfx']['schedules']['heartbeat']
LUBS, DUB = num(rx(r'lub at ([\d, ]+)', HB, str)), rx(r'dub (\d+) frames', HB)
V4 = SCN[4]['visual']
RING_IN, PULSE = rx(r'in (\d+) frames', V4), rx(r'\+(\d+)%', V4) / 100
ROT0, ROTN, DARK = rx(r'at (\d+) the ring', V4), rx(r'circle in (\d+) frames', V4), rx(r'darken (\d+)%', V4) / 100
SHR = rx(r'(\d+)% shrink', SP['style']['ash']) / 100
SIL0, SIL1 = num(rx(r'total silence on (\d+-\d+)', SCN[3]['sfx'], str))
SIL1 += 1
FZ = SP['dekabr_freeze']; FZ0, FZN = FZ['from_frame'], FZ['grow_frames']

def hx(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
P = {k: hx(v) for k, v in dict(
    bg='#050506', lift='#0C0C0E', top='#3A434B', front='#2A3138', side='#1E2429', label='#8C9AA3', ember='#F2A55C',
    smoke='#1A1A1D', glow='#E1742F', atop='#1B1D20', afront='#141517', aside='#101113', crack='#C2471F',
    crack2='#2C2F33', alabel='#2E3236', cream='#F4EDDF',
    accent='#E1742F', ink='#050506').items()}
FLAME = [hx(c) for c in ('#7A2414', '#C2471F', '#E1742F', '#F2A55C', '#F7D08A')]
TH = (0.05, 0.22, 0.4, 0.58, 0.76)
IP = {k: hx(v) for k, v in FZ['palette'].items()}

# ---------- helpers ----------
def cl(x, a=0.0, b=1.0): return min(max(x, a), b)
def ss(x): x = cl(x); return x * x * (3 - 2 * x)
def ramp(t, a, b): return cl((t - a) / (b - a))
def mix(a, b, u): return a + (b - a) * u
EASE = {'lin': lambda u: u, 'io': ss, 'in': lambda u: u * u}

# ---------- geometry & camera ----------
FW, FH, TD, SD = 190, 170, 50, 30
BW, BH, GX, GY = FW + SD, FH + TD, 60, 50
GCX, GCY = 0.47 * W, 0.50 * H
GL, GT = GCX - (3 * BW + 2 * GX) / 2, GCY - (4 * BH + 3 * GY) / 2
ORG = [(GL + (i % 3) * (BW + GX), GT + (i // 3) * (BH + GY) + TD) for i in range(12)]
CEN = [(x + BW / 2, y - TD + BH / 2) for x, y in ORG]
DK = 11
G, DKC = np.array([GCX, GCY]), np.array(CEN[DK])
R34 = np.array([GCX, GT + 3 * (BH + GY) - GY / 2])
RR = 165.0
PDK = np.array([0.5 * W, 0.64 * H - 4 - RR * 1.9 * (1 + PULSE)])
scl = lambda i: [float(x) for x in re.findall(r'scale ([\d.]+)→([\d.]+)', SCN[i]['camera'])[0]]
CAMK = [(0, scl(1)[0], G, G, None), (SCN[1]['b'] + 1, scl(1)[1], G, G, ('lin', 'lin')),
        (ATT0, scl(2)[1], R34, G, ('lin', 'io')), (S4, scl(2)[1], R34, G, ('lin', 'lin')),
        (SCN[4]['b'], scl(4)[1], mix(R34, DKC, .5), mix(G, PDK, .5), ('io', 'io')),
        (SCN[5]['b'], scl(5)[1], DKC, PDK, ('io', 'io')), (rx(r'until (\d+)', SCN[6]['camera']), scl(6)[1], DKC, PDK, ('lin', 'lin')),
        (NF - 1, rx(r'scale ([\d.]+), grid', SCN[6]['camera'], float), G, G, ('in', 'in'))]

def cam(t):
    for (f0, a0, F0, P0, _), (f1, a1, F1, P1, e) in zip(CAMK, CAMK[1:]):
        if t <= f1:
            u = ramp(t, f0, f1); s = mix(a0, a1, EASE[e[0]](u)); w = EASE[e[1]](u)
            o = mix(P0, P1, w) - s * mix(F0, F1, w)
            return s, o[0], o[1]

KU = np.linspace(0, 1, 9)
JAG = [np.random.default_rng(100 + k).uniform(3, 15, 9) * np.where(np.arange(9) % 2, 1, .3) for k in range(12)]

def fpts(f, d, k, u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    if f == 0: A, B = (190 * u, 0 * u), (190 * u, 170 + 0 * u)
    elif f == 1: A, B = (190 * u, 0 * u), (30 + 190 * u, -50 + d * np.interp(u, KU, JAG[k]))
    else: A, B = (190 + 30 * u, (d * JAG[k][-1] - 50) * u), (190 + 30 * u, 170 - 50 * u)
    x, y, sc = (1 - v) * A[0] + v * B[0], (1 - v) * A[1] + v * B[1], 1 - SHR * d
    return np.stack([95 + (x - 95) * sc, 170 + (y - 170) * sc], -1)

def solid(d, k):
    top = np.concatenate([fpts(1, d, k, [0, 1], [0, 0]), fpts(1, d, k, KU[::-1], np.ones(9))])
    sil = np.concatenate([fpts(0, d, k, [0, 0], [1, 0]), fpts(1, d, k, KU, np.ones(9)), fpts(2, d, k, [1, 0], [1, 1])])
    q = lambda f: fpts(f, d, k, [0, 1, 1, 0], [0, 0, 1, 1])
    return sil, q(0), top, q(2)

def pieces(k, d):
    tris, face = [], []
    for f, nu, nv in ((0, 8, 7), (1, 8, 4), (2, 2, 7)):
        uu, vv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        r = np.random.default_rng(k * 10 + f)
        inner = np.zeros_like(uu, bool); inner[1:-1, 1:-1] = True
        uu = uu + inner * r.uniform(-.28, .28, uu.shape) / nu; vv = vv + inner * r.uniform(-.28, .28, vv.shape) / nv
        g = fpts(f, d, k, uu, vv)
        for j in range(nv):
            for i in range(nu):
                a, b, c, e = g[j, i], g[j, i + 1], g[j + 1, i], g[j + 1, i + 1]
                tris += [(a, b, e), (a, e, c)] if (i + j) % 2 else [(a, b, c), (b, e, c)]
                face += [f, f]
    return np.array(tris) + ORG[k], np.array(face)

# ---------- fire state ----------
OFF = 64
def _grow(k, t): return 0.0 if t < IG[k] else 1 - (1 - min(1, (t - IG[k] + 1) / 10)) ** 2
def ashd(k, t): return ramp(t, DIE[k] - 1, DIE[k] + 14) if k < 11 else 0.0
AF = np.array([[_grow(k, f) * (1 - ashd(k, f)) if f < LOOP else 0 for f in range(-OFF, NF + 1)] for k in range(11)])
def fa(k, t): return AF[k, int(t) + OFF]
def flick(k, t):
    s = t / FPS
    return 1 + .09 * math.sin(2 * math.pi * 9.1 * s + k) + .06 * math.sin(2 * math.pi * 11.3 * s + 2.1 * k) + .05 * math.sin(2 * math.pi * 8.2 * s + 4.4 * k)
def hf(k, t): return fa(k, t) * FH * cl(1.4 + flick(k, t) - 1, 1.2, 1.6)
def lean(k, t):
    n = k + 1; dirx = 1 if n % 3 else -.5
    return dirx * (.24 if t < (IG[n] if n < 11 else 10 ** 6) else .08) + .06 * math.sin(2 * math.pi * .7 * t / FPS + k)

LAT = np.random.default_rng(11).random((256, 256), dtype=np.float32)
def vnoise(x, y):
    xf, yf = np.floor(x), np.floor(y); fx, fy = x - xf, y - yf
    xi, yi = xf.astype(np.int64) & 255, yf.astype(np.int64) & 255; xj, yj = (xi + 1) & 255, (yi + 1) & 255
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b, c, d = LAT[yi, xi], LAT[yi, xj], LAT[yj, xi], LAT[yj, xj]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy
def fbm(x, y): return (vnoise(x, y) * 4 + vnoise(x * 2 + 17.3, y * 2 + 9.1) * 2 + vnoise(x * 4 + 3.7, y * 4 + 41.2)) / 7

def flame_field(k, t):
    x0, y0 = ORG[k]; a, Hf, ln, sec = fa(k, t), hf(k, t), lean(k, t), t / FPS
    def F(X, Y):
        lx, ly = X - x0, Y - y0
        h = -25.0 - ly; vc = np.clip(h / (1.2 * Hf * (.72 + .56 * vnoise(lx / 42 + 3.3 * k, np.float32(sec * 2.2) + 0 * lx))), 0, 1)
        sway = vnoise(np.float32(k * 7.3 + sec * .9) + 0 * ly, ly / 110 + sec * 1.3)
        cx = 110 + ln * np.maximum(h, 0) + (sway - .5) * 60 * vc
        hw = 122 * (.25 + .75 * a) * (1 - .72 * vc ** .9) + 1e-3
        u = (lx - cx) / hw
        body = np.clip(1 - u * u, 0, 1) ** .7 * (1 - vc) ** .9 * np.clip(1 + h / 28, 0, 1)
        reach = -25 + 100 * cl((a - .3) / .7) ** 1.2
        ew = 21 * np.clip((reach - ly) / (reach + 25 + 1e-3), 0, 1) ** .5 * np.clip(1 - h / (.3 * Hf), 0, 1) + 1e-3
        n = fbm(lx / 30 + 13.7 * k, (ly + sec * 240) / 50) * .8 + vnoise(lx / 13 + 5.1 * k, (ly + sec * 330) / 21) * .2
        edge = ss((a - .3) / .4) * .7 * (.35 + n) * np.maximum(np.clip(1 - ((lx - 4) / ew) ** 2, 0, 1), np.clip(1 - ((lx - 216) / ew) ** 2, 0, 1))
        return np.maximum(body, edge) - n * (.2 + .6 * vc)
    sh = ln * 1.2 * Hf
    return F, (x0 - 40 + min(0, sh), y0 - 25 - 1.25 * Hf - 4, x0 + 260 + max(0, sh), y0 + max(10, -25 + 125 * a) + 10)

TA, TB = np.array(ORG[10]) + (205, -30), np.array(ORG[DK]) + (6, 58)
def tongue_field(t):
    life = ramp(t, ATT0 - 1, ATT0 + 2) * (1 - ramp(t, ATT0 + 3, ATT1)); sec = t / FPS
    d = TB - TA; L = np.hypot(*d); ux, uy = d / L
    def F(X, Y):
        dx, dy = X - TA[0], Y - TA[1]
        s = (dx * ux + dy * uy) / L; p = dx * uy - dy * ux - 42 * np.sin(np.pi * np.clip(s, 0, 1))
        wd = (36 * (1 - .8 * np.clip(s, 0, 1)) + 3) * (.4 + .6 * life)
        E = np.clip(1 - (p / wd) ** 2, 0, 1) ** .7 * np.clip((min(1, life * 1.5) - s) / .08, 0, 1) * np.clip((s + .15) / .15, 0, 1)
        n = fbm(s * 12 - sec * 9 + 3, p / 14 + 8.3)
        return E - n * (.15 + .6 * np.clip(s, 0, 1))
    return F, (min(TA[0], TB[0]) - 30, min(TA[1], TB[1]) - 90, max(TA[0], TB[0]) + 30, max(TA[1], TB[1]) + 40), life

def flame_patch(ctx, F, wb, cm, alpha=1.0):
    s, ox, oy = cm
    ix0, iy0 = max(0, int(wb[0] * s + ox)), max(0, int(wb[1] * s + oy))
    ix1, iy1 = min(W, int(math.ceil(wb[2] * s + ox))), min(H, int(math.ceil(wb[3] * s + oy)))
    if ix1 - ix0 < 3 or iy1 - iy0 < 3: return
    X = ((np.arange(ix0, ix1, dtype=np.float32) + .5 - ox) / s)[None, :]
    Y = ((np.arange(iy0, iy1, dtype=np.float32) + .5 - oy) / s)[:, None]
    f = np.broadcast_to(F(X, Y), (iy1 - iy0, ix1 - ix0)).astype(np.float32)
    gy, gx = np.gradient(f); g = np.hypot(gx, gy) + 1e-4
    col = np.empty(f.shape + (3,), np.float32); col[:] = FLAME[0]
    for c, th in zip(FLAME[1:], TH[1:]): col += (c - col) * np.clip((f - th) / g + .5, 0, 1)[..., None]
    A = np.clip((f - TH[0]) / g + .5, 0, 1) * alpha
    buf = np.empty(f.shape + (4,), np.uint8)
    buf[..., :3] = (col[..., ::-1] * A[..., None] * 255 + .5).astype(np.uint8); buf[..., 3] = (A * 255 + .5).astype(np.uint8)
    ctx.save(); ctx.identity_matrix()
    ctx.set_source_surface(cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, ix1 - ix0, iy1 - iy0), ix0, iy0)
    ctx.rectangle(ix0, iy0, ix1 - ix0, iy1 - iy0); ctx.fill(); ctx.restore()

# ---------- particles (fixed seeds) ----------
def particles(seed, t0, t1, rate):
    r = np.random.default_rng(seed); n = r.poisson(rate * (t1 - t0))
    return np.sort(r.uniform(t0, t1, n)), r.random((n, 9))
EMB = [particles(500 + k, IG[k] - 14, DIE[k] + 1, 1.7) for k in range(11)]
SMK = [particles(700 + k, IG[k] - 40, DIE[k] + 90, .5) for k in range(11)]
def smoke_rate(k, f):
    D = DIE[k]; return .45 * fa(k, f) + (.35 if D <= f < D + 45 else .14 * (1 - (f - D - 45) / 45) if D + 45 <= f < D + 90 else 0)

# ---------- flakes for the gust and the loop ----------
def flakes(d):
    T, Fc, K_ = [], [], []
    for k in range(11):
        t_, f_ = pieces(k, d); T.append(t_); Fc.append(f_); K_ += [k] * len(f_)
    T, Fc = np.concatenate(T), np.concatenate(Fc); cen = T.mean(1); r = np.random.default_rng(31 + d).random((len(T), 9))
    rel = np.maximum(S5 + 15 * (cen[:, 0] - GL) / (3 * BW + 2 * GX) + 4 * r[:, 0] - 1.5 * (Fc == 1), S5)
    prm = np.stack([2 + 4 * r[:, 1], 2.6 + .8 * r[:, 2], .3 + 1.3 * r[:, 3], 10 + 22 * r[:, 4], .15 + .2 * r[:, 5],
                    6.28 * r[:, 6], (r[:, 7] - .5) * .45, .08 + .25 * r[:, 8]], 1)
    s, ox, _ = cam(SCN[5]['b']); xneed = (W + 60 - ox) / s + 40
    tau = SCN[5]['b'] - rel + 1
    prm[:, 1] = np.maximum(prm[:, 1], 2 * (xneed - cen[:, 0] - prm[:, 0] * tau + prm[:, 3]) / tau ** 2 * 1.05)
    return T, Fc, cen, rel, prm, np.array(K_), 30 + 12 * r[:, 2]
FLK = {1: flakes(1), 0: flakes(0)}

def fly(T, cen, tau, prm):
    v0, acc, lift, tamp, tw, tph, spin, flp = prm.T
    w = np.minimum(1, tau / 6)
    dx = v0 * tau + .5 * acc * tau ** 2 + .6 * tamp * np.sin(.7 * tw * tau + 1.3 * tph) * w - .6 * tamp * np.sin(1.3 * tph) * w
    dy = -lift * tau - .015 * tau ** 2 + tamp * (np.sin(tw * tau + tph) - np.sin(tph)) * w
    th, sq = spin * tau, np.cos(flp * tau)
    rel = T - cen[:, None]; rel[..., 1] *= sq[:, None]
    c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
    rot = np.stack([rel[..., 0] * c - rel[..., 1] * s_, rel[..., 0] * s_ + rel[..., 1] * c], -1)
    return rot + (cen + np.stack([dx, dy], 1))[:, None], sq

# ---------- cached sprites & surfaces ----------
def to_surf(rgb, a):
    buf = np.empty(a.shape + (4,), np.uint8)
    buf[..., :3] = (rgb[..., ::-1] * a[..., None] * 255 + .5).astype(np.uint8); buf[..., 3] = (a * 255 + .5).astype(np.uint8)
    return cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, a.shape[1], a.shape[0]), buf
def radial(n, rgb, prof):
    y, x = np.mgrid[0:n, 0:n] + .5; r = np.minimum(np.hypot(x - n / 2, y - n / 2) / (n / 2), 1)
    return to_surf(np.broadcast_to(rgb, (n, n, 3)), prof(r))
GLOW = radial(512, P['glow'], lambda r: np.exp(-4 * r * r) * (1 - r) ** .5)
BLOB = radial(128, P['smoke'], lambda r: (1 - r * r) ** 2)
STEAM = radial(128, IP['steam'], lambda r: (1 - r * r) ** 2)
def build_bg():
    y, x = np.mgrid[0:H, 0:W] + .5; r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2))
    bg = to_surf(mix(P['bg'], P['lift'], np.exp(-1.6 * r * r)[..., None]), np.ones((H, W)))
    rg = np.random.default_rng(3)
    grain = .5 + .16 * rg.standard_normal((H, W)) + .1 * ndimage.gaussian_filter(rg.standard_normal((H, W)), (1.2, 3.5)) * 3
    g, v = .03, .32 * np.clip((r - .55) / .75, 0, 1) ** 1.6
    a = 1 - (1 - g) * (1 - v)
    return bg, to_surf(np.clip(grain, 0, 1)[..., None] * g * (1 - v)[..., None] / np.maximum(a, 1e-6)[..., None] * np.ones(3), a)
BG, POST = build_bg()

def blob(ctx, spr, x, y, r, a, op=cairo.OPERATOR_OVER):
    n = spr[0].get_width(); ctx.save(); ctx.translate(x - r, y - r); ctx.scale(2 * r / n, 2 * r / n)
    ctx.set_source_surface(spr[0], 0, 0); ctx.set_operator(op); ctx.rectangle(0, 0, n, n); ctx.clip(); ctx.paint_with_alpha(a); ctx.restore()

def poly(ctx, pts, rgb, a=1.0):
    ctx.move_to(*pts[0])
    for p in pts[1:]: ctx.line_to(*p)
    ctx.close_path(); ctx.set_source_rgba(*np.clip(rgb, 0, 1), a); ctx.fill()

# ---------- text ----------
FACE = cairo.ToyFontFace('DejaVu Sans', cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
FO = cairo.FontOptions(); FO.set_hint_style(cairo.HINT_STYLE_NONE); FO.set_hint_metrics(cairo.HINT_METRICS_OFF); FO.set_antialias(cairo.ANTIALIAS_GRAY)
MC = cairo.Context(cairo.ImageSurface(cairo.FORMAT_A8, 4, 4))
def font(ctx, sz): ctx.set_font_face(FACE); ctx.set_font_options(FO); ctx.set_font_size(sz)
def ext(txt, sz): font(MC, sz); return MC.text_extents(txt)
def uz(s): return re.sub(r"(?<=[oOgG])'", 'ʻ', s).replace("'", 'ʼ')
MAXW = 0.78 * W
BOXES = []

def lay(text, accent, sz0, maxw=MAXW):
    words, acc = uz(text).split(), uz(accent).split()
    A = next((set(range(i, i + len(acc))) for i in range(len(words)) if acc and words[i:i + len(acc)] == acc), set())
    probe = ['11' if w == 'N' else w for w in words]
    def fit(sz):
        wd = [ext(w, sz)[4] for w in probe]; sp = ext(' ', sz)[4]
        width = lambda a, b: sum(wd[a:b]) + sp * (b - a - 1)
        return width, min((max(width(0, i), width(i, len(words))), i) for i in range(1, len(words)))
    for sz in range(sz0, int(sz0 * .92) - 1, -1):
        if fit(sz)[0](0, len(words)) <= maxw: return dict(w=words, A=A, sz=sz, brk=[len(words)])
    for sz in range(sz0, 20, -1):
        m, i = fit(sz)[1]
        if m <= maxw: return dict(w=words, A=A, sz=sz, brk=[i, len(words)])

def block_runs(L, cx, cy, nval=None, align='c'):
    sz = L['sz']; lh = 1.2 * sz; sp = ext(' ', sz)[4]; runs = []; prev = 0
    for li, b in enumerate(L['brk']):
        ws = [(str(nval) if w == 'N' else w, i in L['A'], w == 'N') for i, w in enumerate(L['w'][prev:b], prev)]
        wd = [ext(w, sz)[4] for w, _, _ in ws]; x = cx - (sum(wd) + sp * (len(ws) - 1)) / 2 if align == 'c' else cx
        yb = cy - (len(L['brk']) - 1) * lh / 2 + li * lh + .36 * sz
        for (w, acc, isn), d in zip(ws, wd): runs.append((w, x, yb, sz, acc, isn, d)); x += d + sp
        prev = b
    return runs

def draw_runs(ctx, runs, alpha, dy=0.0, pop=1.0, col=None):
    for w, x, yb, sz, acc, isn, d in runs:
        ctx.save(); font(ctx, sz)
        if isn and pop != 1: ctx.translate(x + d / 2, yb - .36 * sz + dy); ctx.scale(pop, pop); ctx.translate(-x - d / 2, -yb + .36 * sz - dy)
        ctx.move_to(x, yb + dy); ctx.text_path(w)
        ctx.set_source_rgba(*(col if col is not None else P['accent'] if acc else P['cream']), alpha); ctx.fill(); ctx.restore()
        e = ext(w, sz); BOXES.append(ctx.user_to_device(x + e[0], yb + dy + e[1]) + ctx.user_to_device(x + e[0] + e[2], yb + dy + e[1] + e[3]))

SHADOWS = {}
def shadow(ctx, key, draw, alpha, dy):
    if key not in SHADOWS:
        surf = cairo.ImageSurface(cairo.FORMAT_A8, W, H); c = cairo.Context(surf); c.set_source_rgba(0, 0, 0, 1); c.set_line_width(9)
        draw(c); surf.flush(); st = surf.get_stride()
        a = np.ndarray((H, st), np.uint8, surf.get_data())[:, :W] / 255.0
        ys, xs = np.nonzero(a); y0, y1, x0, x1 = max(0, ys.min() - 40), min(H, ys.max() + 41), max(0, xs.min() - 40), min(W, xs.max() + 41)
        a = np.clip(ndimage.gaussian_filter(a[y0:y1, x0:x1], 12) * 1.9, 0, 1) * .88
        SHADOWS[key] = (to_surf(np.zeros(a.shape + (3,)), a), x0, y0)
    (s, _), x0, y0 = SHADOWS[key]
    ctx.save(); ctx.set_source_surface(s, x0, y0 + dy + 4); ctx.rectangle(x0, y0 + dy + 4, s.get_width(), s.get_height()); ctx.clip()
    ctx.paint_with_alpha(alpha); ctx.restore()

def runs_path(c, runs):
    for w, x, yb, sz, *_ in runs: font(c, sz); c.move_to(x, yb); c.text_path(w)
    c.fill_preserve(); c.stroke()

MAINC = (0.47 * W, 0.17 * H)
CUES = []
for s in SCN.values():
    if CUES and CUES[-1]['text'] == s['on_screen_text']: CUES[-1]['b'] = s['b'] + 1
    else: CUES.append(dict(text=s['on_screen_text'], acc=s['accent'], a=s['a'], b=s['b'] + 1))
CUES[-1]['b'] = LOOP + 5
CUES.append(dict(CUES[0], a=LOOP + 6, b=NF + 6))
for c in CUES: c['L'] = lay(c['text'], c['acc'], 80)
CTAS = {s['cta']['type']: dict(s['cta'], a=s['cta']['from_frame']) for s in SCN.values() if 'cta' in s}
CTAS['repost']['b'], CTAS['comment']['b'] = S6, LOOP + 5
RP = CTAS['repost']; RP['L'] = lay(RP['text'], '', 44, MAXW - 100)
CM = CTAS['comment']
CM['q'], CM['sub'] = CM['text'].split('? ')
CM['pills'] = re.search(r"with (.+?) and (.+?) drawn as pills", CM['position']).groups()
CM['lit'] = (rx(r'lights at (\d+)', CM['position']), rx(r'pill at (\d+)', CM['position']))

def fade(t, a, b, first=False):
    fin = 1.0 if (first and a == 0) else ramp(t, a - 1, a + 5)
    return fin * cl((b - t) / 6), ss(fin)

def draw_text(ctx, t):
    for c in CUES:
        al, e = fade(t, c['a'], c['b'], True)
        if al <= 0: continue
        nval = sum(d <= t for d in DIE) if 'N' in c['L']['w'] else None
        tc = max([f for _, f in CNT if f <= t], default=-99)
        pop = 1 + .15 * (1 - ramp(t, tc, tc + 5)) if nval is not None else 1
        runs = block_runs(c['L'], *MAINC, nval); dy = 12 * (1 - e)
        shadow(ctx, (c['text'], nval), lambda k: runs_path(k, runs), al, dy); draw_runs(ctx, runs, al, dy, pop)
    al, e = fade(t, RP['a'], RP['b'])
    if al > 0:
        L = RP['L']; wmax = max(r[1] + r[6] for r in block_runs(L, 0, 0, align='l'))
        x0 = MAINC[0] - (wmax + 76) / 2; cy = MAINC[1] + 180; dy = 12 * (1 - e)
        runs = block_runs(L, x0 + 76, cy, align='l')
        shadow(ctx, 'rp', lambda k: runs_path(k, runs), al, dy); draw_runs(ctx, runs, al, dy)
        ring(ctx, x0 + 26, cy + dy, 25, 5, 1, .45, 0, P['accent'], al, 12)
        BOXES.append((x0, cy + dy - 32, x0 + 52, cy + dy + 32))
    al, e = fade(t, CM['a'], CM['b'])
    if al > 0: bubble(ctx, t, al, 12 * (1 - e))

def bubble(ctx, t, al, dy):
    sz, ph = 44, 66; items = [x for x in re.split('(' + '|'.join(map(re.escape, sorted(CM['pills'], key=len, reverse=True))) + ')', CM['q']) if x.strip()] + ['?']
    wd = [ext(uz(x.strip()), sz)[4] + (56 if x in CM['pills'] else 0) for x in items]
    gaps = [18 if x not in ('?',) else 6 for x in items[1:]]
    rw = sum(wd) + sum(gaps); bx0, by0 = MAINC[0] - rw / 2 - 34, 0.645 * H + dy; bw, bh = rw + 68, ph + 52; r = 34
    ctx.new_path(); ctx.arc(bx0 + bw - r, by0 + r, r, -math.pi / 2, 0); ctx.arc(bx0 + bw - r, by0 + bh - r, r, 0, math.pi / 2)
    ctx.line_to(bx0 + 112, by0 + bh); ctx.line_to(bx0 + 58, by0 + bh + 34); ctx.line_to(bx0 + 74, by0 + bh)
    ctx.arc(bx0 + r, by0 + bh - r, r, math.pi / 2, math.pi); ctx.arc(bx0 + r, by0 + r, r, math.pi, 1.5 * math.pi); ctx.close_path()
    ctx.set_line_width(4); ctx.set_line_join(cairo.LINE_JOIN_ROUND); ctx.set_source_rgba(*P['cream'], al); ctx.stroke()
    x, cy = bx0 + 34, by0 + bh / 2
    for it, w_ in zip(items, wd):
        txt = uz(it.strip()); tw = ext(txt, sz)[4]
        if it in CM['pills']:
            lf = CM['lit'][CM['pills'].index(it)]; lit = t >= lf; pop = 1 + .1 * (1 - ramp(t, lf, lf + 4)) if lit else 1
            ctx.save(); ctx.translate(x + w_ / 2, cy); ctx.scale(pop, pop); ctx.new_path()
            ctx.arc(-w_ / 2 + ph / 2, 0, ph / 2, math.pi / 2, 1.5 * math.pi); ctx.arc(w_ / 2 - ph / 2, 0, ph / 2, -math.pi / 2, math.pi / 2); ctx.close_path()
            ctx.set_source_rgba(*P['cream'], al)
            if lit: ctx.fill()
            else: ctx.set_line_width(3); ctx.stroke()
            draw_runs(ctx, [(txt, -tw / 2, .36 * sz, sz, False, False, tw)], al, col=P['ink'] if lit else P['cream']); ctx.restore()
        else: draw_runs(ctx, [(txt, x, cy + .36 * sz, sz, False, False, tw)], al)
        x += w_ + (gaps.pop(0) if gaps else 0)
    sub = uz(CM['sub']); tw = ext(sub, sz)[4]
    draw_runs(ctx, [(sub, MAINC[0] - tw / 2, by0 + bh + 72 + .36 * sz, sz, False, False, tw)], al)
    BOXES.append((bx0, by0, bx0 + bw, by0 + bh + 34))

def ring(ctx, cx, cy, R, lw, prog, gap, rot, rgb, a, arr):
    ctx.set_line_width(lw); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_source_rgba(*rgb, a)
    if gap <= 0:
        ctx.new_sub_path(); ctx.arc(cx, cy, R, -math.pi / 2 + rot, -math.pi / 2 + rot + 2 * math.pi * prog); ctx.stroke(); return
    for h in (0, math.pi):
        a0 = -math.pi / 2 + rot + h + gap; a1 = a0 + math.pi - 2 * gap
        ctx.new_sub_path(); ctx.arc(cx, cy, R, a0, a1); ctx.stroke()
        c, s = math.cos(a1), math.sin(a1); px, py = cx + R * c, cy + R * s; L = arr * min(1, gap / .3)
        ctx.move_to(px - s * L * 1.1, py + c * L * 1.1); ctx.line_to(px + c * L * .8, py + s * L * .8); ctx.line_to(px - c * L * .8, py - s * L * .8)
        ctx.close_path(); ctx.fill()

# ---------- scene drawing ----------
def beat(t):
    e = 0.0
    for L in LUBS:
        x = t - L
        if 0 <= x < 24: e = max(e, math.exp(-x / 4) + (.35 * math.exp(-(x - DUB) / 3) if x >= DUB else 0))
    return min(e, 1.0)

CRK = []
for k in range(11):
    r = np.random.default_rng(900 + k); cr = []
    for f, n in ((0, 2), (1, 1)):
        for _ in range(n):
            u, v = [r.uniform(.2, .8)], [0.0]
            while v[-1] < (.75 if f == 0 else 1): u.append(cl(u[-1] + r.normal(0, .07), .05, .95)); v.append(min(1, v[-1] + r.uniform(.12, .22)))
            cr.append((f, np.array(u), np.array(v)))
    CRK.append(cr)

def cube_label(ctx, k, d, rgb, glow=0.0, a=1.0, edge=0.0):
    sz = min(34, .76 * FW / ext(MONTHS[k], 1)[4]) * (1 - SHR * d); e = ext(MONTHS[k], sz)
    ctx.save(); font(ctx, sz); ctx.move_to(95 - e[0] - e[2] / 2, 170 - 85 * (1 - SHR * d) - e[1] - e[3] / 2); ctx.text_path(MONTHS[k])
    if edge > 0: ctx.set_line_width(5); ctx.set_source_rgba(.11, .17, .21, .55 * edge * a); ctx.stroke_preserve()
    if glow > 0:
        for lw, ga in ((8, .14), (4, .25)): ctx.set_line_width(lw); ctx.set_source_rgba(*P['ember'], ga * glow * a); ctx.stroke_preserve()
    ctx.set_source_rgba(*rgb, a); ctx.fill(); ctx.restore()

def draw_cube(ctx, k, t, d, cols, lab, glow=0.0, pulse=1.0, a=1.0, deco=None, edge=0.0):
    ctx.save()
    if pulse != 1: ctx.translate(*CEN[k]); ctx.scale(pulse, pulse); ctx.translate(-CEN[k][0], -CEN[k][1])
    ctx.translate(*ORG[k]); sil, fr, top, side = solid(d, k)
    poly(ctx, sil, cols[2], a); poly(ctx, fr, cols[1], a); poly(ctx, top, cols[0], a); poly(ctx, side, cols[2], a)
    if k < 11 and DIE[k] <= t < LOOP:
        hot = 1 - ss(ramp(t, DIE[k] + 15, DIE[k] + 45)); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        for f, u, v in CRK[k]:
            m = max(2, int(round(len(u) * min(1, d * 1.4)))); pts = fpts(f, d, k, u[:m], v[:m])
            for lw, c, ca in ((7, P['crack'], .3 * hot), (2.2, mix(P['crack2'], P['crack'], hot), 1)):
                if ca <= 0: continue
                ctx.move_to(*pts[0]); [ctx.line_to(*p) for p in pts[1:]]
                ctx.set_line_width(lw); ctx.set_source_rgba(*c, ca * a); ctx.stroke()
    if deco: deco(ctx)
    cube_label(ctx, k, d, lab, glow, a, edge)
    ctx.restore()
    return fr, top

UNB = [P['top'], P['front'], P['side']]
ASH = [P['atop'], P['afront'], P['aside']]
def ash_cols(k, t):
    ch = max(.22 * _grow(k, t), ashd(k, t)); dk = 1 - DARK * ss(ramp(t, S4, S4 + 15)) * ashd(k, t)
    return [mix(u, a, ch) * dk for u, a in zip(UNB, ASH)], dk

def frost_geo():
    r = np.random.default_rng(1212); segs = []
    def grow(x, y, ang, ln, depth):
        for _ in range(int(ln / 9)):
            nx, ny = x + 9 * math.cos(ang), y + 9 * math.sin(ang)
            if not (2 <= nx <= 188 and 6 <= ny <= 168): return
            segs.append((x, y, nx, ny))
            if depth < 2 and r.random() < .35: grow(nx, ny, ang + r.choice([-1, 1]) * 1.05, ln * .45, depth + 1)
            x, y, ang = nx, ny, ang + r.normal(0, .18)
    for y0 in np.linspace(20, 160, 7) + r.normal(0, 6, 7): grow(2, y0, r.normal(0, .35), r.uniform(90, 170), 0)
    for _ in range(3): grow(r.uniform(10, 60), 168, -r.uniform(.6, 1.2), r.uniform(60, 120), 1)
    xs = np.linspace(-3, 193, 14); ys = 3 + 7 * r.random(14)
    cap = [(-3, 0)] + list(zip(xs, ys)) + [(223, -48), (28, -53)]
    ic = [(x, 3 + 7 * np.interp(x, xs, ys / 7 - 3 / 7) + 3, r.uniform(10, 30), r.uniform(7, 10)) for x in np.sort(r.uniform(12, 182, 7))]
    segs = np.array(segs); mx, my = (segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2
    return segs[~((mx > 20) & (mx < 170) & (my > 56) & (my < 114))], cap, ic
FROST = frost_geo()

def frost(ctx, p, a):
    if a <= 0: return
    sx = -10 + 260 * p; segs, cap, ic = FROST
    g = cairo.LinearGradient(0, 0, 190, 0); g.add_color_stop_rgba(0, *IP['frost'], .2 * a); g.add_color_stop_rgba(1, *IP['frost'], .05 * a)
    ctx.save(); ctx.rectangle(-30, -80, 290, 280); ctx.clip()
    if p < 1: ctx.push_group()
    ctx.rectangle(0, 0, 190, 170); ctx.set_source(g); ctx.fill()
    ctx.set_line_width(1.5); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_source_rgba(*IP['frost'], .65 * a)
    for x0, y0, x1, y1 in segs[(segs[:, 0] + segs[:, 2]) / 2 < sx]: ctx.move_to(x0, y0); ctx.line_to(x1, y1)
    ctx.stroke(); poly(ctx, cap, IP['snow'], a)
    if p < 1:
        m = cairo.LinearGradient(sx - 45, 0, sx, 0); m.add_color_stop_rgba(0, 0, 0, 0, 1); m.add_color_stop_rgba(1, 0, 0, 0, 0)
        ctx.pop_group_to_source(); ctx.mask(m)
    ctx.restore()
    for x, yb, L, w in ic:
        gr = cl((sx - x) / 40)
        if gr > 0: poly(ctx, [(x - w / 2, yb), (x + w / 2, yb), (x + .1 * w, yb + L * gr)], IP['icicle'], .95 * a)

def draw_cubes(ctx, t, s):
    loop = t >= LOOP; T, Fc, cen, rel, prm, K_, tb = FLK[0 if loop else 1]
    whole = [k for k in range(11) if not loop and t + 1 <= rel[K_ == k].min()]
    for k in whole:
        g = fa(k, t) * (1 - ashd(k, t)); d = ashd(k, t)
        cols, dk = ash_cols(k, t); draw_cube(ctx, k, t, d, cols, mix(mix(P['label'], P['ember'], min(1, g * 1.5)), P['alabel'], d) * dk, g)
    if t >= S5:
        tau = tb * (1 - ramp(t, LOOP - 1, NF - 1)) ** 1.6 if loop else np.maximum(t - rel + 1, 0)
        pts, sq = fly(T, cen, tau, prm)
        base = np.array(UNB)[Fc] * (.78 + .3 * sq)[:, None] if loop else mix(np.array(ASH)[Fc] * (1 - DARK), P['crack2'] * 1.25, (np.minimum(tau / 6, 1) * (.5 + .5 * sq))[:, None])
        sc_ = pts * s; ok = ~((sc_[..., 0].max(1) < -cam(t)[1]) | (sc_[..., 0].min(1) > W - cam(t)[1]) | (sc_[..., 1].max(1) < -cam(t)[2]) | (sc_[..., 1].min(1) > H - cam(t)[2]) | np.isin(K_, whole))
        for i in np.argsort(tau > 0, kind='stable'):
            if ok[i]: poly(ctx, pts[i], base[i])
        if loop and t > NF - 7:
            a = ramp(t, NF - 7, NF - 1); ctx.push_group() if a < 1 else None
            for k in range(11): draw_cube(ctx, k, t, 0, UNB, P['label'])
            if a < 1: ctx.pop_group_to_source(); ctx.paint_with_alpha(a)
        if not loop:
            r = np.random.default_rng(77); n = 320; c0 = cen[r.integers(0, len(cen), n)] + r.normal(0, 25, (n, 2))
            rl = S5 + 15 * (c0[:, 0] - GL) / (3 * BW + 2 * GX) + 3 * r.random(n); ta = np.maximum(t - rl + 1, 0)
            for (x, y), q, rr in zip(c0 + np.stack([3 * ta + 2.2 * ta ** 2, -1.5 * ta + 14 * np.sin(.3 * ta + 6 * r.random(n))], 1), ta, 1.2 + 2 * r.random(n)):
                if q > 0: ctx.arc(x, y, rr, 0, 2 * math.pi); ctx.set_source_rgba(*P['crack2'], .9); ctx.fill()
    thaw = 1 - ss(ramp(t, LOOP, NF - 1)); frz = ss(ramp(t, FZ0 - 1, FZ0 + FZN - 1)) * thaw; light = ss(ramp(t, S5, S5 + 30)) * thaw
    lab = mix(mix(P['label'], IP['label'], frz), P['cream'], ss(ramp(t, S4, S4 + RING_IN)) * thaw)
    pul = 1 + PULSE * beat(t)
    fr, top = draw_cube(ctx, DK, t, 0, [mix(mix(u, IP[k], frz), IP['light_' + k], light) for u, k in zip(UNB, ('top', 'front', 'side'))], lab, pulse=pul,
                        deco=lambda c: frost(c, ss(ramp(t, FZ0 - 1, FZ0 + FZN - 1)), frz), edge=frz)
    ig = ss(ramp(t, S5, SCN[5]['b'])) * (1 - ss(ramp(t, LOOP, LOOP + 8)))
    ctx.save(); ctx.translate(*CEN[DK]); ctx.scale(pul, pul); ctx.translate(-CEN[DK][0], -CEN[DK][1]); ctx.translate(*ORG[DK])
    if ig > 0:
        g = cairo.RadialGradient(95, 45, 0, 95, 45, 170); g.add_color_stop_rgba(0, *IP['inner_glow'], .3 * ig); g.add_color_stop_rgba(1, *IP['inner_glow'], 0)
        for pp in solid(0, DK)[1:]: ctx.move_to(*pp[0]); [ctx.line_to(*p) for p in pp[1:]]; ctx.close_path()
        ctx.set_source(g); ctx.fill()
    fl = (1 - ramp(t, ATT0 + 3, ATT1)) * (ATT0 <= t < ATT1) * (.65 + .35 * flick(3, t))
    if fl > 0:
        g = cairo.LinearGradient(0, 0, 95, 0); g.add_color_stop_rgba(0, *P['glow'], .75 * fl); g.add_color_stop_rgba(1, *P['glow'], 0)
        for pp in (fr, top): ctx.move_to(*pp[0]); [ctx.line_to(*p) for p in pp[1:]]; ctx.close_path()
        ctx.set_source(g); ctx.fill()
    ctx.restore()
    ra = (1 - ss(ramp(t, LOOP, LOOP + 6))) * (t >= S4)
    if ra > 0:
        gap = .3 * ss(ramp(t, ROT0, ROT0 + 4)) * (1 - ss(ramp(t, S6 - 6, S6)))
        rot = 2 * math.pi * ss(ramp(t, ROT0, ROT0 + ROTN))
        ring(ctx, *CEN[DK], RR * pul * (1 - .1 * (1 - ra)), 6 / s, ss(ramp(t, S4 - 1, S4 + RING_IN - 1)), gap, rot, P['cream'], ra, 20 / s)

def draw_fire(ctx, t, cm):
    s = cm[0]
    if t >= LOOP:
        y = ramp(t, LOOP + 5, NF - 1)
        if y > 0:
            x0, y0 = ORG[0]; blob(ctx, GLOW, x0 + 110, y0 - 25, 150, .35 * y, cairo.OPERATOR_ADD)
            ctx.save(); ctx.translate(x0, y0); top = solid(0, 0)[2]
            g = cairo.LinearGradient(0, -50, 0, 0); g.add_color_stop_rgba(0, *P['glow'], .9 * y); g.add_color_stop_rgba(1, *P['glow'], .15 * y)
            ctx.move_to(*top[0]); [ctx.line_to(*p) for p in top[1:]]; ctx.close_path(); ctx.set_source(g); ctx.fill(); ctx.restore()
        return
    act = [k for k in range(11) if fa(k, t) > 0]
    for k in act:
        x0, y0 = ORG[k]; blob(ctx, GLOW, x0 + 110, y0 - 25 - .35 * hf(k, t), 1.7 * BW * (.6 + .4 * fa(k, t)), .35 * fa(k, t) * flick(k, t), cairo.OPERATOR_ADD)
    F, wb, life = tongue_field(t)
    if life > 0: blob(ctx, GLOW, *(TA + TB) / 2, 220, .3 * life, cairo.OPERATOR_ADD)
    for k in range(11):
        sp, r = SMK[k]; tau = t - sp; life_ = 45 + 30 * r[:, 7]
        for i in np.nonzero((tau >= 0) & (tau < life_))[0]:
            f = int(sp[i]); acc = smoke_rate(k, f) / .5
            if r[i, 0] > acc: continue
            x0, y0 = ORG[k]; hb = hf(k, f) * .8 if fa(k, f) > .05 else 0; q = tau[i]
            x = x0 + 110 + (r[i, 1] - .5) * 120 + (.25 * r[i, 2] - .05) * q + 16 * math.sin(.06 * q + 6.28 * r[i, 3]) * q / 40
            y = y0 - 35 - hb - (1.1 + r[i, 4]) * q
            thin = .55 if f >= DIE[k] else 1
            blob(ctx, BLOB, x, y, 10 + .8 * q * (.7 + .6 * r[i, 5]), (.4 + .2 * r[i, 6]) * thin * math.sin(math.pi * q / life_[i]))
    if ATT0 + 4 <= t:
        r = np.random.default_rng(55).random((9, 5))
        for i in range(9):
            q = t - (ATT0 + 4) - 2 * r[i, 0]
            if 0 <= q < 35 + 15 * r[i, 1]:
                blob(ctx, STEAM, TB[0] - 8 + 20 * r[i, 2] + .3 * q, TB[1] - 10 + 50 * r[i, 3] - (.6 + .5 * r[i, 4]) * q, 8 + .7 * q, .3 * math.sin(math.pi * q / (35 + 15 * r[i, 1])))
    for k in act:
        F_, wb_ = flame_field(k, t); flame_patch(ctx, F_, wb_, cm)
    if life > 0: flame_patch(ctx, F, wb, cm)
    for k in range(11):
        sp, r = EMB[k]; tau = t - sp; life_ = 18 + 24 * r[:, 0]; now = fa(k, t)
        if now <= 0: continue
        x0, y0 = ORG[k]
        for i in np.nonzero((tau >= 0) & (tau < life_))[0]:
            f = int(sp[i]); q = tau[i]
            if r[i, 1] > fa(k, f): continue
            ln = lean(k, f)
            x = x0 + 110 + (r[i, 2] - .5) * 190 + ln * 40 * q / 10 + (6 + 8 * r[i, 3]) * math.sin(.25 * q + 6.28 * r[i, 4])
            y = y0 - 25 - r[i, 5] * .5 * hf(k, f) - (1.6 + 2.4 * r[i, 6]) * q - .03 * q * q
            al = (1 - q / life_[i]) ** 1.3 * min(1, q / 3 + .3) * now; rr = 1.4 + 2.2 * r[i, 7]
            ctx.arc(x, y, rr * 2.6, 0, 2 * math.pi); ctx.set_source_rgba(*P['ember'], .2 * al); ctx.fill()
            ctx.arc(x, y, rr, 0, 2 * math.pi); ctx.set_source_rgba(*P['ember'], .95 * al); ctx.fill()
    for a_, b_, st in ARCS:
        u = (t - st + 1) / LEAD
        if not 0 < u <= 1: continue
        p0 = np.array(ORG[a_]) + (110 + 40, -25 - .8 * hf(a_, t)); p2 = np.array(ORG[b_]) + (110, -25); p1 = (p0 + p2) / 2 + (0, -170)
        rg = np.random.default_rng(int(t) * 7 + a_)
        for j in range(16):
            uj = u - j * .035
            if uj <= 0: break
            ue = 1 - (1 - uj) ** 1.6; pt = (1 - ue) ** 2 * p0 + 2 * ue * (1 - ue) * p1 + ue ** 2 * p2 + rg.normal(0, 2.5 * j ** .5, 2)
            rr = 8.5 - .45 * j; al = 1 - j / 16
            ctx.arc(*pt, rr * 3.4, 0, 2 * math.pi); ctx.set_source_rgba(*P['ember'], .28 * al); ctx.fill()
            ctx.arc(*pt, rr, 0, 2 * math.pi); ctx.set_source_rgba(*(FLAME[4] if j == 0 else P['ember']), al); ctx.fill()

def draw_drift(ctx, t):
    vis = ramp(t, S6 - 1, S6 + 8) * (1 - ramp(t, LOOP - 1, LOOP + 5))
    if vis <= 0: return
    for j in range(4):
        per = 64 + 9 * j; q = (t - S6 + 17 * j) % per; c = int((t - S6 + 17 * j) // per)
        r = np.random.default_rng(1000 + 10 * j + c).random(4); th = math.pi * (.15 + .7 * r[0]) + math.pi * (j % 2)
        x = CEN[DK][0] + (185 + 45 * r[1]) * math.cos(th) + 10 * math.sin(.07 * q + 6 * r[2]); y = CEN[DK][1] + 150 * math.sin(th) - 60 + .7 * q
        al = vis * math.sin(math.pi * q / per) ** 1.5; rot = .02 * q + 6 * r[3]; sz = 8 + 4 * r[2]
        ctx.set_line_width(1.6); ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_source_rgba(*IP['snowflake'], .9 * al)
        for i in range(3):
            c, s_ = math.cos(rot + i * math.pi / 3) * sz, math.sin(rot + i * math.pi / 3) * sz
            ctx.move_to(x - c, y - s_); ctx.line_to(x + c, y + s_)
        ctx.stroke()

SURF = None
def frame(t):
    global SURF
    SURF = SURF or cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); ctx = cairo.Context(SURF); BOXES.clear()
    ctx.set_operator(cairo.OPERATOR_SOURCE); ctx.set_source_surface(BG[0]); ctx.paint(); ctx.set_operator(cairo.OPERATOR_OVER)
    cm = cam(t); ctx.set_matrix(cairo.Matrix(cm[0], 0, 0, cm[0], cm[1], cm[2]))
    draw_cubes(ctx, t, cm[0]); draw_fire(ctx, t, cm); draw_drift(ctx, t)
    ctx.identity_matrix(); draw_text(ctx, t)
    ctx.set_source_surface(POST[0]); ctx.paint(); SURF.flush()
    return np.ndarray((H, W, 4), np.uint8, SURF.get_data())

# ---------- audio ----------
def nfreq(nm):
    m = re.match(r'([A-G])(b?)(\d)', nm); return 440 * 2 ** ((12 * (int(m[3]) + 1) + 'C D EF G A B'.index(m[1]) - (m[2] == 'b') - 69) / 12)
def tt(d): return np.arange(int(d * SR)) / SR
def ev(t, att, dec): return (1 - np.exp(-t / att)) * np.exp(-t / dec)
def filt(x, kind, fc, order=2): return signal.sosfilt(signal.butter(order, fc, kind, fs=SR, output='sos'), x)
def noise(n, seed): return np.random.default_rng(seed).standard_normal(n)
def partials(f, d, ps, amps, decs, att=.004, seed=0):
    t = tt(d); r = np.random.default_rng(seed)
    return sum(a * np.sin(2 * np.pi * f * p * t + r.uniform(0, 6.28)) * ev(t, att, dc) for p, a, dc in zip(ps, amps, decs))
def norm(x): return x / (np.abs(x).max() + 1e-9)

def snd(name, dur=None, big=False, f=None, seed=0):
    if name == 'accent':
        t = tt(1.4); ph = 2 * np.pi * np.cumsum(45 + 10 * np.exp(-t / .05)) / SR
        return norm(np.sin(ph) * ev(t, .004, .22) + .25 * np.sin(2 * ph) * ev(t, .004, .12))
    if name == 'ignite':
        k = 1.6 if big else 1; t = tt(.35 * k + .2); n = noise(len(t), seed)
        ph = 2 * np.pi * np.cumsum(45 + 25 * np.exp(-t / .06)) / SR
        x = filt(n, 'low', 320) * ev(t, .012, .11 * k) * 2.2 + filt(n, 'low', 1400 if not big else 2400) * ev(t, .006, .05 * k) * .7 + .6 * np.sin(ph) * ev(t, .005, .08 * k)
        return norm(x)
    if name == 'note':
        x = partials(f, 1.6, [1, 2, 3, 4.07, 5.2, 1.003], [1, .42, .2, .1, .05, .35], [.42, .25, .17, .11, .08, .4], seed=seed)
        t = tt(1.6); x = filt(x, 'low', 2400) + filt(noise(len(t), seed), 'low', 1200) * ev(t, .001, .008) * .15
        return norm(x * np.minimum(1, (1.6 - t) / .2))
    if name == 'tick':
        t = tt(.07); x = np.sin(2 * np.pi * 1900 * t) * ev(t, .0004, .006) + .5 * np.sin(2 * np.pi * 3100 * t) * ev(t, .0003, .003)
        return norm(filt(x + .6 * filt(noise(len(t), seed), 'band', [1200, 4000]) * ev(t, .0002, .002), 'low', 6000))
    if name == 'ember_swish':
        t = tt(.25); u = t / .25; return norm(filt(noise(len(t), seed), 'band', [1400, 6000]) * np.sin(np.pi * u ** .7) ** 1.5)
    if name == 'puff':
        t = tt(dur); u = t / dur; n = noise(len(t), seed)
        x = filt(n, 'low', 4000) * (1 - u) ** 2 + filt(n, 'low', 1500) * 2 * u * (1 - u) + filt(n, 'low', 450) * u * u
        return norm(x * (1 - np.exp(-t / .01)) * np.minimum(1, (dur - t) / .03))
    if name == 'dong':
        return norm(filt(partials(nfreq('D2'), 2.8, [.5, 1, 1.19, 1.5, 2, 2.52, 3], [.35, 1, .35, .22, .3, .12, .08], [1.8, 1.1, .8, .7, .55, .4, .3], .01, seed), 'low', 2500))
    if name in ('lub', 'dub'):
        t = tt(.3); b = 60 if name == 'lub' else 74; ph = 2 * np.pi * np.cumsum(b + 15 * np.exp(-t / .03)) / SR
        return norm(np.sin(ph) * ev(t, .004, .07) + .3 * filt(noise(len(t), seed), 'low', 150) * ev(t, .002, .03)) * (1 if name == 'lub' else .62)
    if name == 'repost_swish':
        dur = ROTN / FPS; t = tt(dur); u = t / dur; sp = 6 * u * (1 - u) / 1.5; n = noise(len(t), seed)
        x = (filt(n, 'low', 900) * (1 - sp) + filt(n, 'band', [1500, 4500]) * sp) * sp ** 1.2
        th = 2 * np.pi * (u * u * (3 - 2 * u)); return norm(np.stack([x * (1 - .7 * np.sin(th)), x * (1 + .7 * np.sin(th))]))
    if name == 'wind':
        t = tt(dur); u = t / dur; n = noise(len(t), seed)
        x = (filt(n, 'band', [250, 1300]) + .25 * filt(n, 'band', [1500, 3000])) * (1 + .3 * np.sin(2 * np.pi * 2.3 * t) + .2 * np.sin(2 * np.pi * 5.1 * t))
        x *= np.clip(u / .3, 0, 1) ** 1.5 * (1 - np.clip((u - .55) / .45, 0, 1)) ** 1.5; p = -.8 + 1.6 * u
        return norm(np.stack([x * np.sqrt(1 - p) , x * np.sqrt(1 + p)]))
    if name == 'bell':
        return norm(filt(partials(nfreq('D5'), 2.2, [1, 2, 2.76, 4.07, 5.4, .5], [1, .45, .3, .14, .07, .12], [.75, .5, .32, .2, .12, .9], .002, seed), 'low', 7000))
    if name == 'low_tone':
        t = tt(1.0); f0 = nfreq('D3'); x = np.sin(2 * np.pi * f0 * t) + .25 * np.sin(4 * np.pi * f0 * t) + .1 * np.sin(6 * np.pi * f0 * t)
        return norm(x * np.clip(t / .35, 0, 1) ** 2 * (1 - np.clip((t - .45) / .55, 0, 1)) ** 2)
    if name == 'freeze':
        t = tt(dur); r = np.random.default_rng(seed); x = np.zeros(len(t))
        for c in np.sort(r.uniform(0, 1, 18) ** .7 * dur):
            i = int(c * SR); L = min(len(t) - i, 900); tl = np.arange(L) / SR
            x[i:i + L] += r.uniform(.2, 1) * np.sin(2 * np.pi * r.uniform(2200, 5200) * tl) * ev(tl, .0003, r.uniform(.003, .009))
        sh = sum(np.sin(2 * np.pi * nfreq(n) * t * (1 + dt)) for n in ('D6', 'A6') for dt in (0, .004)) * .08 * (t / dur) ** 2
        return norm(filt(x + sh, 'low', 6000))
    if name == 'tuk':
        t = tt(.15); x = np.sin(2 * np.pi * 520 * t) * ev(t, .0008, .03) + .4 * np.sin(2 * np.pi * 1150 * t) * ev(t, .0005, .012)
        return norm(filt(x + .25 * filt(noise(len(t), seed), 'low', 2500) * ev(t, .0005, .004), 'low', 3000))
    if name == 'reverse_whoosh':
        n1 = int(dur * SR); t = tt(dur + 1 / FPS); fw = filt(noise(len(t), seed), 'band', [300, 5000]) * np.exp(-t / .1)
        fw = filt(fw, 'low', 2500) * .6 + fw * .4
        return norm(np.concatenate([fw[:n1][::-1], fw[:SPF] * np.exp(-np.arange(SPF) / SR / .006)]))

def lufs(x):
    sos = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1, -1.69065929318241, .73248077421585],
                    [1, -2, 1, 1, -1.99004745483398, .99007225036621]])
    y = signal.sosfilt(sos, x, axis=-1) ** 2; blk, hop = int(.4 * SR), int(.1 * SR)
    ms = np.array([y[:, i:i + blk].mean(1).sum() for i in range(0, y.shape[1] - blk + 1, hop)])
    l = -.691 + 10 * np.log10(ms + 1e-12); ms = ms[l > -70]
    if not len(ms): return -70.0
    rel = -.691 + 10 * np.log10(ms.mean()) - 10; ms = ms[-.691 + 10 * np.log10(ms) > rel]
    return -.691 + 10 * np.log10(ms.mean())

def limit(x, thr):
    need = np.maximum(np.abs(x).max(0) / thr, 1); red = 1 - 1 / need
    red = ndimage.uniform_filter1d(ndimage.maximum_filter1d(red, int(.05 * SR) + 1), int(.03 * SR) + 1)
    return x * (1 - red)

def cues():
    names = SP['sfx']['sounds']; notes = re.findall(r'\b([A-G]b?\d)\b', names['note'].split(':')[1]); out = []
    for s in SCN.values():
        for part in s['sfx'].split(';'):
            m = re.search(r'\b(at|from|on) ([\d ,\-]+)$', part.strip())
            if not m: continue
            nm = [w for w in re.findall(r'[a-z_]+', part.strip()[:m.start()]) if w in names and w not in ('heartbeat', 'tick')]
            spans = [tuple(num(m[2].replace('-', ' ')))] if m[1] == 'on' else [(x, None) for x in num(m[2])]
            out += [(n, a, b, 'big' in part) for n in nm for a, b in spans]
    nf = [c for c in out if c[0] == 'note']
    out = [c for c in out if c[0] != 'note'] + [('note', a, nfreq(notes[i]), False) for i, (_, a, _, _) in enumerate(nf)]
    tk = SP['sfx']['schedules']['ticks']
    ticks = sorted({f for st, a, b in re.findall(r'every (\d+)(?: frames)? on (\d+)-(\d+)', tk) for f in range(int(a), int(b) + 1, int(st))} | {rx(r'last tick at (\d+)', tk)})
    soft = re.search(r'(\d+) dB softer from (\d+)', HB)
    out += [('tick', f, None, False) for f in ticks]
    out += [(n, L + o, None, L >= int(soft[2])) for L in LUBS for n, o in (('lub', 0), ('dub', DUB))]
    return out

def scr_pan(k, f):
    s, ox, _ = cam(max(0, f)); return cl((CEN[k][0] * s + ox) / W * 1.2 - .6, -.6, .6)

def audio(path):
    n = NF * SPF; S = np.zeros((2, n)); M = np.zeros((2, n))
    def add(buf, x, f, pan=0.0, g=1.0):
        i = int(round(f * SPF)); x = np.atleast_2d(x); x = x if x.shape[0] == 2 else np.stack([x[0] * math.sqrt(1 - pan), x[0] * math.sqrt(1 + pan)])
        m = min(x.shape[1], n - i)
        if m > 0: buf[:, i:i + m] += g * x[:, :m]
    G_ = dict(accent=.9, ignite=.55, note=.42, tick=.16, ember_swish=.22, puff=.3, dong=.75, lub=.8, dub=.8, repost_swish=.32, wind=.45, bell=.32, low_tone=.5, tuk=.35, reverse_whoosh=.5, freeze=.22)
    for i, (nm, a, b, flag) in enumerate(cues()):
        if nm == 'note':
            k = IG.index(a) if a in IG else 0; add(S, snd(nm, f=b, seed=i), a, scr_pan(k, a), G_[nm])
        elif nm in ('lub', 'dub'): add(S, snd(nm, seed=i), a, 0, G_[nm] * (10 ** (-4 / 20) if flag else 1))
        elif nm == 'ignite':
            k = IG.index(a) if a in IG else 10; add(S, snd(nm, big=flag, seed=i), a, scr_pan(k, a), G_[nm] * (1.5 if flag else 1))
        elif nm == 'ember_swish':
            src, dst, _ = next(x for x in ARCS if x[2] == a); x = snd(nm, seed=i); p = np.linspace(scr_pan(src, a), scr_pan(dst, a + 8), x.size)
            add(S, np.stack([x * np.sqrt(1 - p), x * np.sqrt(1 + p)]), a, 0, G_[nm])
        else: add(S, snd(nm, None if b is None else (b - a + 1) / FPS, seed=i), a, 0, G_[nm])
    r = np.random.default_rng(9); bsum = AF[:, OFF:OFF + NF].sum(0) * (np.arange(NF) < SIL0)
    cr = np.zeros((2, n))
    for tc in np.sort(r.uniform(0, NF / FPS, r.poisson(30 * NF / FPS))):
        f = int(tc * FPS)
        if r.random() > bsum[f] / 2.2: continue
        k = r.choice(11, p=AF[:, OFF + f] / AF[:, OFF + f].sum()); L = int(r.integers(60, 320)); t = np.arange(L) / SR
        x = noise(L, int(r.integers(1 << 30))) * np.exp(-t / r.uniform(.0003, .0025)) * (.15 + .85 * r.random() ** 2)
        if r.random() < .25: x = filt(x, 'band', [1500, 4000]) * 2
        add(cr, x, tc * FPS, scr_pan(k, f))
    roar = filt(noise(n, 4), 'low', 380) * np.interp(np.arange(n) / SPF, np.arange(NF), bsum) * .05
    S += filt(cr, 'low', 7000, 4) * .5 + roar
    secs = re.findall(r'(\d+)-(\d+) ([a-z ]*?)([A-G]b?\d(?:\+[A-G]b?\d)+)', SP['music']['drone'])
    for j, (a, b, kind, nts) in enumerate(secs):
        a, b = int(a), int(b); i0 = a * SPF; last = j == len(secs) - 1; nxt = not last and int(secs[j + 1][0]) == b + 1
        i1 = n if last else (b + 1) * SPF + (int(.4 * SR) if nxt else 0); t = np.arange(i1 - i0) / SR
        br = (.9 + .15 * np.sin(2 * np.pi * t / 4.1)) if 'dark' in kind else (1.2 + 1.4 * np.clip(t / 1.5, 0, 1) + .3 * np.sin(2 * np.pi * t / 3.7)) if 'open' in kind else (1.6 + .9 * np.sin(2 * np.pi * t / 5.3) + .3 * np.sin(2 * np.pi * t / 2.1))
        x = np.zeros((2, len(t))); rr = np.random.default_rng(40 + j)
        for fq in map(nfreq, nts.split('+')):
            for ch, det in ((0, -.0018), (1, .0021)):
                for hm in range(1, 13):
                    if fq * hm > 4000: break
                    x[ch] += np.exp(-(hm - 1) / br) / hm * np.sin(2 * np.pi * fq * (1 + det) * hm * t + rr.uniform(0, 6.28))
        att = .03 if a == 0 else .4 if j and int(secs[j - 1][1]) + 1 == a else .35
        env = np.clip(t / att, 0, 1)
        if nxt: env *= np.clip(((b + 1) * SPF - i0 + int(.4 * SR) - np.arange(len(t))) / (.4 * SR), 0, 1)
        elif last: env *= 1 - np.clip((np.arange(len(t)) + i0 - LOOP * SPF) / ((NF - LOOP) * SPF), 0, 1) ** .8
        else: env *= np.clip(((b + 1) * SPF - i0 - np.arange(len(t))) / (.12 * SR), 0, 1)
        M[:, i0:i1] += x * env
    M *= 10 ** ((lufs(S) - 10 - lufs(M)) / 20)
    x = filt(S + M, 'low', 9000, 6)
    gate = np.ones(n); i = SIL0 * SPF; gate[i - int(.02 * SR):i] = np.linspace(1, 0, int(.02 * SR)); gate[i:SIL1 * SPF] = 0
    x *= gate
    for _ in range(3): x = limit(x * 10 ** ((-14 - lufs(x)) / 20), 10 ** (-1.2 / 20))
    x[:, -64:] *= np.linspace(1, 0, 64)
    wavfile.write(path, SR, x.T.astype(np.float32))
    return x, S, M

# ---------- render pipeline ----------
SEGS = [(s['a'], s['b']) for s in SCN.values()]

def render_seg(seg):
    a, b = seg; out = os.path.join(WORK, f'seg_{a:03d}_{b:03d}.mp4')
    if os.path.exists(out): return out
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                          '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', out + '.part.mp4'], stdin=subprocess.PIPE)
    t0 = time.time()
    for t in range(a, b + 1):
        p.stdin.write(np.ascontiguousarray(frame(t)[..., 2::-1]).tobytes())
        if (t - a) % 10 == 0:
            with open(os.path.join(WORK, 'progress.log'), 'a') as lg: lg.write(f'seg {a}-{b}: frame {t} ({time.time() - t0:.1f}s)\n')
    p.stdin.close(); assert p.wait() == 0
    os.rename(out + '.part.mp4', out); return out

def decode(path, idx):
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-vf', 'select=' + '+'.join(f'eq(n\\,{i})' for i in idx), '-vsync', '0',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
    return dict(zip(sorted(idx), np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(float)))

def qa(outdir):
    from PIL import Image
    R = []; ok = lambda name, cond, info='': R.append((('PASS' if cond else 'FAIL'), name, info))
    pr = lambda sel, ent: subprocess.run(['ffprobe', '-v', 'error', '-select_streams', sel, '-count_packets', '-show_entries', ent, '-of', 'csv=p=0', OUT], capture_output=True, text=True).stdout.strip()
    nfr, vd, ad = int(pr('v:0', 'stream=nb_read_packets')), float(pr('v:0', 'stream=duration')), float(pr('a:0', 'stream=duration'))
    ok('450 frames, 15.000 s video, audio same length', nfr == NF and abs(vd - NF / FPS) < 1e-3 and abs(ad - vd) < .03, f'{nfr} frames, video {vd:.3f}s, audio {ad:.3f}s')
    qf = num(SP['qa'][0].split(':')[0]); fr = decode(OUT, qf)
    for t, im in fr.items(): Image.fromarray(im.astype(np.uint8)).save(os.path.join(outdir, f'qa_{t:03d}.png'))
    burn = [[k for k in range(11) if _grow(k, f) > 0 and ashd(k, f) == 0] for f in range(NF)]
    ok('at most 2 cubes burn at once', max(map(len, burn)) <= 2, f'max {max(map(len, burn))}')
    ok('cube k dies when k+2 ignites; DEKABR never ignites', DIE[:9] == IG[2:] and AF.shape[0] == 11, f'die {DIE}')
    ok('frame 0: YANVAR full blaze, hook text fully visible', fa(0, 0) == 1 and fade(0, CUES[0]['a'], CUES[0]['b'], True)[0] == 1)
    diffs = []
    for t in range(0, SIL0 - 1):
        k = max(range(11), key=lambda k: fa(k, t)); F0, wb = flame_field(k, t); F1, _ = flame_field(k, t + 1)
        X, Y = np.linspace(wb[0], wb[2], 120, dtype=np.float32)[None], np.linspace(wb[1], wb[3], 160, dtype=np.float32)[:, None]
        diffs.append(np.mean(np.abs((F0(X, Y) > TH[0]) ^ (F1(X, Y) > TH[0]))))
    ok('flame shape changes every frame (0-227)', min(diffs) > 0, f'min changed area {min(diffs):.3f}')
    cs = cues(); at = lambda n: sorted(c[1] for c in cs if c[0] == n)
    ev = dict(ignite=sorted(IG[1:] + [0, ATT0]), note=sorted(IG[1:] + [0]), ember_swish=[a for _, _, a in ARCS], dong=[S4], repost_swish=[ROT0],
              wind=[S5], bell=[S5], low_tone=[S6], tuk=[CM['a'], *CM['lit']], reverse_whoosh=[LOOP], lub=LUBS, accent=[0], freeze=[FZ0])
    bad = {n: (at(n), v) for n, v in ev.items() if at(n) != v}
    ok('every sound starts on its visual event frame', not bad, str(bad) if bad else f'{len(cs)} cues checked')
    ok('ring pulse peaks on every lub', all(beat(L) == 1 and beat(L - 1) < 1 for L in LUBS))
    au = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', OUT, '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'], capture_output=True).stdout
    au = np.frombuffer(au, np.float32).reshape(-1, 2); sil = au[SIL0 * SPF + 600:SIL1 * SPF]
    ok('total silence 228-245 (decoded AAC)', 20 * np.log10(np.abs(sil).max() + 1e-12) < -60, f'max {20 * np.log10(np.abs(sil).max() + 1e-12):.1f} dBFS')
    sur = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H); bx = []
    for t in range(NF): BOXES.clear(); draw_text(cairo.Context(sur), t); bx += BOXES
    bx = np.array(bx); lim = (.08 * W, .12 * H, .86 * W, .80 * H)
    ok('all text and icons inside x 0.08-0.86 W, y 0.12-0.80 H', bx[:, 0].min() >= lim[0] and bx[:, 1].min() >= lim[1] and bx[:, 2].max() <= lim[2] and bx[:, 3].max() <= lim[3],
       f'x {bx[:, 0].min() / W:.3f}-{bx[:, 2].max() / W:.3f} W, y {bx[:, 1].min() / H:.3f}-{bx[:, 3].max() / H:.3f} H')
    ok('oʻ gʻ ʼ glyphs present in font', all(ext(c, 80)[4] > 5 for c in 'ʻʼ') and 'ʻ' in uz(CUES[-2]['text']))
    vis = [t for t in range(NF) if fade(t, RP['a'], RP['b'])[0] > 0]
    ok('repost icon and line share frames; pills light at 386/408', vis[0] == RP['a'] and CM['lit'] == (386, 408), f'repost {vis[0]}-{vis[-1]}')
    cams = np.array([cam(t) for t in range(NF)]); d2 = np.abs(np.diff(cams[:, 0], 2))
    ok('smooth camera: no scale jumps, subpixel affine', d2[:LOOP - 2].max() < 2e-3, f'max scale accel {d2[:LOOP - 2].max():.5f}')
    lp = decode(OUT, [0, NF - 1]); m = np.ones((H, W), bool); m[:int(ORG[0][1] + FH + 40), :int(ORG[0][0] + BW + 60)] = False
    dd = np.abs(lp[0] - lp[NF - 1]).mean(2)
    ok('frame 449 matches frame 0 composition (outside YANVAR fire)', dd[m].mean() < 3, f'mean abs diff {dd[m].mean():.2f} /255')
    js = sorted({x for a, b in SEGS for x in (a - 1, a) if a > 0}); dec = decode(OUT, js); worst = 99
    for j in js:
        e = {o: np.mean((dec[j] - frame(j + o)[..., 2::-1]) ** 2) for o in (-1, 0, 1) if 0 <= j + o < NF}
        worst = min(worst, 10 * np.log10(255 ** 2 / e[0])); ok(f'join frame {j} is itself', min(e, key=e.get) == 0) if min(e, key=e.get) else None
    ok('segment joins: each join frame matches its own render', worst > 35, f'min PSNR {worst:.1f} dB over {len(js)} join frames')
    ld = subprocess.run(['ffmpeg', '-hide_banner', '-i', OUT, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    li, tp = rx(r'Integrated loudness:\s+I:\s+(-?[\d.]+)', ld, float), rx(r'True peak:\s+Peak:\s+(-?[\d.]+)', ld, float)
    ok('loudness about -14 LUFS, peak about -1 dBFS', abs(li + 14) <= 1 and tp <= -.9, f'I {li} LUFS, true peak {tp} dBFS')
    for r in R: print(*r, sep=' | ')
    return all(r[0] == 'PASS' for r in R)

def main():
    os.makedirs(WORK, exist_ok=True); cmd = sys.argv[1] if len(sys.argv) > 1 else 'render'
    if cmd == 'qa': sys.exit(0 if qa(sys.argv[2]) else 1)
    if cmd == 'frames':
        from PIL import Image
        for t in map(int, sys.argv[3:]):
            Image.fromarray(np.ascontiguousarray(frame(t)[..., 2::-1])).save(os.path.join(sys.argv[2], f'f{t:03d}.png'))
        return
    if cmd == 'audio': audio(os.path.join(WORK, 'audio.wav')); return
    t0 = time.time()
    with Pool(os.cpu_count()) as pool: parts = pool.map(render_seg, sorted(SEGS, key=lambda s: s[0] - s[1]), chunksize=1)
    parts = sorted(parts)
    with open(os.path.join(WORK, 'list.txt'), 'w') as f: f.writelines(f"file '{p}'\n" for p in parts)
    wav = os.path.join(WORK, 'audio.wav'); audio(wav)
    vid = os.path.join(WORK, 'video.mp4')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(WORK, 'list.txt'), '-c', 'copy', vid], check=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', vid, '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                    '-movflags', '+faststart', OUT], check=True)
    print(f'done {OUT} in {time.time() - t0:.1f}s')

if __name__ == '__main__':
    main()
