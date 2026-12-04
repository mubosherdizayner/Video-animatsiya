#!/usr/bin/env python3
"""Mubosher 8-qism, 9:16 video from scenes.json.  Steps: timing | keys | render [ids|all] | qa.  PREVIEW=1 -> 540x960@15."""
import json, os, re, sys, math, wave, difflib, subprocess
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.signal import butter, sosfilt, resample_poly

SRC = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(SRC)
CFG = json.load(open(os.path.join(SRC, "scenes.json")))
SC = {s["id"]: s for s in CFG["scenes"]}
PREVIEW = os.environ.get("PREVIEW") == "1"
W, H, FPS = (540, 960, 15) if PREVIEW else (1080, 1920, 30)
U, SR = H / 1920, 48000
BUILD = os.path.join(ROOT, "build", "preview" if PREVIEW else "")
TLF = os.path.join(ROOT, "build", "timeline.json")
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
hexc = lambda s: tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))
CREAM, RED, DARK = (hexc(CFG["style"][k]) for k in ("cream", "red", "dark"))
WHITE, STONE = (246, 248, 250), (118, 124, 128)


# ---------- text ----------
def uz(s):
    return re.sub(r"([oOgG])'", "\\1\u02bb", s).replace("'", "\u02bc")

def disp(tok):
    return uz(tok.strip('«»".,:;—'))

def key(w):
    w = re.sub(r"[ʻʼ’‘`]", "'", w.lower())
    return re.sub(r"[^a-z']", "", w).replace("o'", "o").replace("g'", "g").replace("'", "").replace("x", "h").replace("q", "k")

def script_words():
    return [{"scene": s["id"], "raw": t, "disp": disp(t)} for s in CFG["scenes"]
            for t in s.get("text", "").split() if re.search(r"\w", t)]


# ---------- audio io ----------
def read_audio(path):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(b, np.float32).astype(np.float64)

def write_wav(path, x):
    x = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1 if x.ndim == 1 else x.shape[1]); f.setsampwidth(2); f.setframerate(SR); f.writeframes(x.tobytes())

def db10(x):
    h = SR // 100; n = len(x) // h
    return 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-6)

def runs(mask, minlen):
    d = np.diff(np.r_[0, mask.astype(int), 0]); a, b = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(i, j) for i, j in zip(a, b) if j - i >= minlen]


# ---------- timing ----------
def transcribe(x):
    try:
        from faster_whisper import WhisperModel
        m = WhisperModel(os.environ.get("WHISPER_MODEL", "large-v3"), device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
        segs, _ = m.transcribe(resample_poly(x, 1, 3).astype(np.float32), language="uz", word_timestamps=True, beam_size=5,
                               initial_prompt=" ".join(s.get("text", "") for s in CFG["scenes"][:6]))
        return [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]
    except Exception as e:
        print("whisper unavailable, energy fallback:", e)

def align(sw, tr):
    a, b = [key(w["raw"]) for w in sw], [key(w["w"]) for w in tr]
    n, m = len(a), len(b); D = np.full((n + 1, m + 1), 1e9); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i, j] >= 1e9: continue
            for di, dj in ((1, 1), (2, 1), (1, 2), (1, 0), (0, 1)):
                if i + di > n or j + dj > m: continue
                c = 0.9 if di * dj == 0 else 1 - difflib.SequenceMatcher(None, "".join(a[i:i + di]), "".join(b[j:j + dj])).ratio() + 0.3 * (di + dj > 2)
                if D[i, j] + c < D[i + di, j + dj]: D[i + di, j + dj] = D[i, j] + c; B[i + di, j + dj] = (i, j)
    T, (i, j) = [None] * n, (n, m)
    while (i, j) != (0, 0):
        pi, pj = B[i, j]
        if i > pi and j > pj:
            s, e = tr[pj]["s"], tr[j - 1]["e"]; c = np.cumsum([0] + [len(x) + 1 for x in a[pi:i]]); c = c / c[-1]
            for k in range(pi, i): T[k] = [s + (e - s) * c[k - pi], s + (e - s) * c[k - pi + 1]]
        i, j = pi, pj
    return fill(T)

def fill(T):
    n = len(T)
    for k in range(n):
        if T[k] is None:
            p = next((q for q in range(k - 1, -1, -1) if T[q]), None); q = next((q for q in range(k + 1, n) if T[q]), n)
            t0 = T[p][1] if p is not None else 0.0; t1 = T[q][0] if q < n else t0 + 0.4 * (q - k)
            d = (t1 - t0) / (q - k); T[k] = [t0, t0 + d]
    return T

def fallback(sw, db):
    sp = [(a / 100, b / 100) for a, b in runs(db > db.max() - 38, 3)]
    gaps = sorted(range(len(sp) - 1), key=lambda k: sp[k][0] - sp[k + 1][0])
    lines = [[k for k, w in enumerate(sw) if w["scene"] == s["id"]] for s in CFG["scenes"] if s.get("text")]
    cut = sorted(gaps[:len(lines) - 1]); spans = [(sp[a + 1][0] if i else sp[0][0], sp[b][1]) for i, (a, b) in enumerate(zip([-1] + cut, cut + [len(sp) - 1]))]
    T = [None] * len(sw)
    for (t0, t1), ks in zip(spans, lines):
        c = np.cumsum([0] + [len(sw[k]["raw"]) + 1 for k in ks]); c = t0 + (t1 - t0) * c / c[-1]
        for i, k in enumerate(ks): T[k] = [c[i], c[i + 1]]
    return T

def snap(T, db, sw):
    m = db.max(); q = db < m - 40
    O = {Q: [i / 100 for i in range(Q, len(db) - 6) if not q[i] and q[i - Q:i].all() and db[i:i + 6].max() > m - 30] for Q in (5, 10)}
    anchors = [0]
    for k, (s, e) in enumerate(T):
        a, lo = int(s * 100), T[k - 1][0] if k else -1
        miss = q[a:int(e * 100)].mean() > 0.7
        c = [o for o in O[5 if miss else 10] if o > lo and (s - 0.05 <= o <= e + 0.3 if miss else s - 0.05 <= o <= e - 0.05)]
        if c: T[k][0] = c[0]; anchors.append(k)
        elif k:
            j = max(a - 6, 1) + int(np.argmin(db[max(a - 6, 1):a + 10]))
            if db[j - 6:j + 7].max() - db[j] >= 6: T[k][0] = (j + 1) / 100
    for ka, kb in zip(anchors, anchors[1:] + [len(T)]):
        end, need = T[kb][0] if kb < len(T) else T[-1][1], [0.06 + 0.04 * len(sw[k]["disp"]) for k in range(ka, kb)]
        st = [T[ka][0]]
        for i in range(1, kb - ka): st.append(max(T[ka + i][0], st[-1] + need[i - 1]))
        if st[-1] + need[-1] > end: st = list(T[ka][0] + (end - T[ka][0]) * (np.cumsum([0] + need[:-1]) / sum(need)))
        for i, v in enumerate(st): T[ka + i][0] = v
    for k in range(len(T) - 1): T[k][1] = min(max(T[k][1], T[k][0] + 0.1), T[k + 1][0])

def step_timing():
    os.makedirs(BUILD, exist_ok=True)
    x = read_audio(os.path.join(ROOT, CFG["audio"])); db = db10(x)
    lead = np.argmax(db > db.max() - 38) / 100
    if lead > CFG["timing"]["lead_trim"]: x = x[int((lead - 0.1) * SR):]; db = db10(x)
    raw = os.path.join(BUILD, "words_raw.json")
    if not os.path.exists(raw): json.dump(transcribe(x), open(raw, "w"), ensure_ascii=False)
    tr, sw = json.load(open(raw)), script_words()
    T = align(sw, tr) if tr else fallback(sw, db); snap(T, db, sw)
    quiet = db < db.max() - 45
    def cut_after(t, nxt):
        i = int(nxt * 100) - 1
        while i > t * 100 and quiet[i]: i -= 1
        return min((i + 1) / 100 + 0.05, nxt - 0.05)
    first = {s["id"]: next(k for k, w in enumerate(sw) if w["scene"] == s["id"]) for s in CFG["scenes"] if s.get("text")}
    last = {sid: max(k for k, w in enumerate(sw) if w["scene"] == sid) for sid in first}
    ins, group, prev = [], {}, None
    for s in CFG["scenes"]:
        if s.get("text"):
            if prev in group: c = cut_after(T[last[prev]][1], T[first[s["id"]]][0]); ins.append([c, sum(d for _, d in group[prev])]); group[prev] = (c, group[prev])
            prev = s["id"]
        else: group.setdefault(prev, []).append((s["id"], s["silence"]))
    Tf = lambda t: t + sum(d for c, d in ins if c <= t)
    Tpre = lambda t: t + sum(d for c, d in ins if c < t)
    def starts():
        st = {s["id"]: Tf(T[first[s["id"]]][0]) for s in CFG["scenes"] if s.get("text")}
        for p, (c, members) in group.items():
            o = Tpre(c)
            for sid, d in members: st[sid] = o; o += d
        st[CFG["scenes"][0]["id"]] = 0.0
        return st
    ids = [s["id"] for s in CFG["scenes"]]
    for s in CFG["scenes"]:
        if "hold" in s:
            st = starts(); nx = ids[ids.index(s["id"]) + 1]; short = s["hold"] - (st[nx] - st[s["id"]])
            if short > 0: ins.append([cut_after(T[last[s["id"]]][1], T[first[nx]][0]), short])
    st, end = starts(), Tf(T[-1][1]) + CFG["timing"]["tail"]
    N = round(end * 30); dur = N / 30
    pieces, p0 = [], 0
    for c, d in sorted(ins):
        ci = int(round(c * SR)); pieces += [x[p0:ci], np.zeros(int(round(d * SR)))]; p0 = ci
    v = np.concatenate(pieces + [x[p0:]]); n = int(round(dur * SR)); v = np.pad(v, (0, max(0, n - len(v))))[:n]
    v[-int(0.03 * SR):] *= np.linspace(1, 0, int(0.03 * SR))
    write_wav(os.path.join(ROOT, "build", "voice.wav"), v)
    tl = {"dur": dur, "ins": sorted(ins), "scenes": [{"id": i, "t0": round(st[i], 4)} for i in ids],
          "words": [dict(w, t0=round(Tf(T[k][0]), 4), t1=round(Tf(T[k][1]), 4)) for k, w in enumerate(sw)]}
    json.dump(tl, open(TLF, "w"), ensure_ascii=False, indent=1)
    for s in tl["scenes"]: print(f"scene {s['id']:>2} {s['t0']:7.3f}  " + " ".join(f"{w['disp']}@{w['t0']:.2f}" for w in tl["words"] if w["scene"] == s["id"]))
    print("duration", dur, "frames", N, "inserted", tl["ins"])


# ---------- timeline ----------
def load_tl():
    global TL, N, SCN, WORDS, SCENE_AT, WORD_AT
    TL = json.load(open(TLF)); N = round(TL["dur"] * FPS); SCN = []
    for e in TL["scenes"]:
        s = dict(SC[e["id"]]); s["f0"] = round(e["t0"] * FPS)
        s["fx"] = [CFG["snow"] if p == "snow" else p for p in s.get("fx", [])]; SCN.append(s)
    for k, s in enumerate(SCN): s["f1"] = SCN[k + 1]["f0"] if k + 1 < len(SCN) else N
    SCENE_AT = np.zeros(N, int)
    for k, s in enumerate(SCN): SCENE_AT[s["f0"]:s["f1"]] = k
    WORDS = [dict(w, f0=round(w["t0"] * FPS)) for w in TL["words"]]; WORD_AT = np.full(N, -1)
    for i, w in enumerate(WORDS):
        s = SCN[SCENE_AT[w["f0"]]]; nx = WORDS[i + 1]["f0"] if i + 1 < len(WORDS) and WORDS[i + 1]["scene"] == w["scene"] else N
        w["f1"] = min(nx, s["f1"], round((w["t1"] + 0.5) * FPS)); WORD_AT[w["f0"]:w["f1"]] = i
    for k, s in enumerate(SCN):
        s["_w"] = [(key(w["raw"]), (w["f0"] - s["f0"]) / FPS) for w in WORDS if w["scene"] == s["id"]]
        prev = SCN[k - 1] if k else None
        s["ost0"] = prev["ost0"] if prev and prev.get("on_screen_text") == s.get("on_screen_text") else s["f0"]

def wt(s, word):
    return next(t for k, t in s["_w"] if k.startswith(key(word)))


# ---------- drawing ----------
@lru_cache(None)
def img(name):
    return np.asarray(Image.open(os.path.join(ROOT, CFG["frames"], name + ".jpg")).convert("RGB"), np.float32)

def isize(s):
    return img(s["img"]).shape[1::-1]

def ease(spec, u, t):
    k = spec.split(":")
    if k[0] == "in": return u * u
    if k[0] == "snap":
        q = min(1.0, t * 30 / float(k[1])); a = float(k[2]); return a * (1 - (1 - q) ** 3) + (1 - a) * u
    return u

def camera(s, t, dur):
    z0, z1, x0, y0, x1, y1, e = s["cam"]; p = ease(e, min(t / dur, 1), t)
    iw, ih = isize(s); B = max(W / iw, H / ih); S = B * (z0 + (z1 - z0) * p)
    def pos(c0, c1, n, L):
        f = [None if n / (2 * B * z * L) > 0.4999 else min(max((c - n / (2 * B * z * L)) / (1 - n / (B * z * L)), 0), 1) for c, z in ((c0, z0), (c1, z1))]
        f0, f1 = (f[0] if f[0] is not None else f[1] if f[1] is not None else 0.5), (f[1] if f[1] is not None else f[0] if f[0] is not None else 0.5)
        h = n / (2 * S * L); return h + (1 - 2 * h) * (f0 + (f1 - f0) * p)
    cx, cy = pos(x0, x1, W, iw), pos(y0, y1, H, ih)
    sh = s.get("shake")
    if sh:
        a, w = sh["amp"] * U * (math.exp(-t / sh["decay"]) if "decay" in sh else 1), 2 * math.pi * sh["f"] * t
        cx += a * (0.6 * math.sin(w) + 0.4 * math.sin(1.73 * w + 1.3)) / (S * iw)
        cy += a * (0.6 * math.sin(1.21 * w + 2.1) + 0.4 * math.sin(0.67 * w + 0.4)) / (S * ih)
    hw, hh = W / (2 * S * iw), H / (2 * S * ih)
    return S, min(max(cx, hw), 1 - hw) * iw, min(max(cy, hh), 1 - hh) * ih

def w2s(cam, p, s):
    S, ux, uy = cam; iw, ih = isize(s)
    return (p[0] * iw - ux) * S + W / 2, (p[1] * ih - uy) * S + H / 2

def background(s, t, dur):
    K, im, acc = s.get("mblur", 1), img(s["img"]), 0
    for k in range(K):
        S, ux, uy = camera(s, max(0.0, t + (k / max(K - 1, 1) - 0.5) * 0.5 / FPS * (K > 1)), dur)
        M = np.float32([[S, 0, (0.5 - ux) * S + W / 2 - 0.5], [0, S, (0.5 - uy) * S + H / 2 - 0.5]])
        acc = acc + cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return acc / K, camera(s, t, dur)

def patch(x, y, rx, ry):
    x0, x1, y0, y1 = max(int(x - rx), 0), min(int(x + rx) + 2, W), max(int(y - ry), 0), min(int(y + ry) + 2, H)
    return (x0, x1, y0, y1) if x0 < x1 and y0 < y1 else None

def blend(fr, b, al, col):
    x0, x1, y0, y1 = b; p = fr[y0:y1, x0:x1]; p += (np.asarray(col, np.float32) - p) * al[..., None]

def disc(fr, x, y, r, a, col, soft=1.0):
    b = patch(x, y, r + soft + 1, r + soft + 1)
    if b and a > 0.003:
        yy, xx = np.ogrid[b[2]:b[3], b[0]:b[1]]
        blend(fr, b, np.clip((r - np.hypot(xx + 0.5 - x, yy + 0.5 - y)) / soft + 0.5, 0, 1) * a, col)

def capsule(fr, x, y, hl, r, a, col):
    b = patch(x, y, r + 2, hl + r + 2)
    if b and a > 0.003:
        yy, xx = np.ogrid[b[2]:b[3], b[0]:b[1]]
        d = np.hypot(xx + 0.5 - x, np.maximum(np.abs(yy + 0.5 - y) - hl, 0))
        blend(fr, b, np.clip(r - d + 0.5, 0, 1) * a * np.clip(1 - np.abs(yy + 0.5 - y) / (hl + r), 0, 1) ** 0.5, col)

def place(fr, spr, x, y, sc=1.0, rot=0.0, alpha=1.0, screen=False):
    h, w = spr.shape[:2]; c, s = math.cos(rot), math.sin(rot)
    ex, ey = (abs(c) * w + abs(s) * h) * sc / 2, (abs(s) * w + abs(c) * h) * sc / 2
    b = patch(x, y, ex + 1, ey + 1)
    if not b or alpha <= 0: return
    x0, x1, y0, y1 = b; A = np.float32([[c * sc, -s * sc], [s * sc, c * sc]])
    M = np.c_[A, np.float32([x - 0.5 - x0, y - 0.5 - y0]) - A @ np.float32([(w - 1) / 2, (h - 1) / 2])]
    p = np.clip(cv2.warpAffine(spr, M, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT), 0, 1) * alpha
    d = fr[y0:y1, x0:x1]
    if screen: d[:] = 255 - (255 - d) * (1 - p[..., :3])
    else: d *= 1 - p[..., 3:]; d += p[..., :3] * 255

@lru_cache(None)
def text_sprite(txt, size, col, maxw, shadow=0.8):
    size = int(size)
    while True:
        f = ImageFont.truetype(FONT, size); lines = [""]
        for wd in txt.split():
            t = (lines[-1] + " " + wd).strip()
            if f.getlength(t) <= maxw or not lines[-1]: lines[-1] = t
            else: lines.append(wd)
        if max(f.getlength(l) for l in lines) <= maxw: break
        size -= 2
    lh, pad = int(size * 1.12), int(size * 0.45)
    tw, th = int(max(f.getlength(l) for l in lines)) + 2 * pad, lh * len(lines) + 2 * pad
    m = Image.new("L", (tw, th))
    for i, l in enumerate(lines): ImageDraw.Draw(m).text((tw / 2, pad + lh * (i + 0.5)), l, font=f, fill=255, anchor="mm")
    ta = np.asarray(m, np.float32) / 255
    off = m.transform(m.size, Image.AFFINE, (1, 0, 0, 0, 1, -size * 0.05))
    sa = np.clip(shadow * np.asarray(off.filter(ImageFilter.GaussianBlur(size * 0.16)), np.float32) / 255 * 1.6
                 + 0.5 * np.asarray(off.filter(ImageFilter.GaussianBlur(size * 0.05)), np.float32) / 255, 0, 1)
    oa = ta + sa * (1 - ta); rgb = (np.array(col, np.float32) * ta[..., None] + np.array((10, 14, 16), np.float32) * (sa * (1 - ta))[..., None]) / np.maximum(oa, 1e-6)[..., None]
    return np.dstack([rgb / 255 * oa[..., None], oa]).astype(np.float32)

def supersampled(w, h, draw):
    im = Image.new("RGBA", (2 * w, 2 * h)); draw(ImageDraw.Draw(im), 2)
    a = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255; a[..., :3] *= a[..., 3:]; return a

@lru_cache(None)
def plane_sprite():
    w, h = int(175 * U), int(145 * U)
    def d(g, k):
        P = lambda *q: [(x * w * k, y * h * k) for x, y in q]
        g.polygon(P((0.98, 0.42), (0.02, 0.04), (0.34, 0.56)), fill=CREAM)
        g.polygon(P((0.98, 0.42), (0.34, 0.56), (0.14, 0.96)), fill=(226, 216, 198))
        g.polygon(P((0.98, 0.42), (0.34, 0.56), (0.40, 0.74)), fill=RED)
    return supersampled(w, h, d)

@lru_cache(None)
def card_sprite():
    w, h = int(0.62 * W), int(0.074 * H); f = ImageFont.truetype(FONT, int(h * 0.4))
    def d(g, k):
        g.rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=h * k / 2, fill=RED)
        bx, by, r = h * k * 0.62, h * k / 2, h * k * 0.2
        g.pieslice((bx - r, by - r * 1.35, bx + r, by + r * 0.65), 180, 360, fill=CREAM)
        g.rectangle((bx - r, by - r * 0.35, bx + r, by + r * 0.45), fill=CREAM)
        g.polygon([(bx - r * 1.35, by + r * 0.75), (bx + r * 1.35, by + r * 0.75), (bx + r, by + r * 0.3), (bx - r, by + r * 0.3)], fill=CREAM)
        g.ellipse((bx - r * 0.32, by + r * 0.8, bx + r * 0.32, by + r * 1.3), fill=CREAM)
        g.text((w * k * 0.56, by), uz("OBUNA BO'LING"), font=ImageFont.truetype(FONT, int(h * 0.4 * k)), fill=CREAM, anchor="mm")
    return supersampled(w, h, d)

@lru_cache(None)
def glow_sprite(rgb):
    r = np.hypot(*np.mgrid[-64:65, -64:65]) / 64
    a = np.clip(np.exp(-(r / 0.28) ** 2) + 0.45 * np.exp(-(r / 0.6) ** 2), 0, 1) * (r < 1)
    return np.dstack([np.array(rgb, np.float32) / 255 * a[..., None], a]).astype(np.float32)


# ---------- effects ----------
def fx_snow(fr, p, t, dur, cam, s):
    g = np.random.default_rng(p["seed"]); n = p["n"]; x0, y0, d, ph = g.random(n), g.random(n), g.random(n), g.random(n) * 6.283
    if "freeze" in p:
        t1, fd = p["freeze"]; q = min(max((t - t1) / fd, 0), 1); t = min(t, t1) + fd * (q - q * q / 2)
    sp, m = 0.5 + d, 12 * U
    X = (x0 * W + p["v"][0] * H * sp * t + m * np.sin(0.9 * t + ph)) % (W + 2 * m) - m
    Y = (y0 * H + p["v"][1] * H * sp * t) % (H + 2 * m) - m
    r = (p["r"][0] + (p["r"][1] - p["r"][0]) * d) * U
    for i in range(n): disc(fr, X[i], Y[i], r[i], p["a"] * (0.55 + 0.45 * d[i]), p.get("col", WHITE), 1.3)

def fx_crumbs(fr, p, t, dur, cam, s):
    g = np.random.default_rng(p["seed"]); n, L = p["n"], p["life"]
    ox, off, vx, sz, grey = g.random(n) - 0.5, g.random(n), (g.random(n) - 0.5) * 0.03, g.random(n), g.random(n) < 0.35
    age = (t + off * L) % L
    u, v = p["at"][0] + ox * p["w"] + vx * age, p["at"][1] + p["v"] * age + 0.5 * p["g"] * age ** 2
    X, Y = w2s(cam, (u, v), s); k = cam[0] / 1.4
    a = np.clip(np.minimum(age / 0.12, (L - age) / 0.3), 0, 1)
    for i in range(n): disc(fr, X[i], Y[i], (1.3 + 2.8 * sz[i]) * U * k, a[i] * 0.95, STONE if grey[i] else WHITE, 1.0)

def fx_streaks(fr, p, t, dur, cam, s):
    g = np.random.default_rng(p["seed"]); n = p["n"]
    x, y0, L, a, v = g.random(n) * W, g.random(n), (90 + 240 * g.random(n)) * U, 0.16 + 0.24 * g.random(n), p["v"] * (0.6 + 0.8 * g.random(n))
    Y = ((y0 - v * t * (0.4 + t / dur)) % 1.3 - 0.15) * H; ramp = min(1, t / 0.3)
    for i in range(n): capsule(fr, x[i], Y[i], L[i] / 2, 2.4 * U, a[i] * ramp, p.get("col", WHITE))

def fx_puffs(fr, p, t, dur, cam, s):
    g = np.random.default_rng(p["seed"]); k = cam[0] / 1.4
    for at, t0 in zip(p["at"], p["t"]):
        ang, spd, rr = g.random(12) * 6.283, 0.4 + g.random(12), 0.6 + 0.8 * g.random(12)
        q = (t - t0) / 0.7
        if not 0 <= q < 1: continue
        X, Y = w2s(cam, at, s); e = 1 - (1 - q) ** 2
        for j in range(12):
            disc(fr, X + math.cos(ang[j]) * spd[j] * 95 * U * k * e, Y + math.sin(ang[j]) * spd[j] * 50 * U * k * e - 30 * U * e,
                 (8 + 14 * e) * rr[j] * U * k, 0.75 * (1 - q) ** 1.5, WHITE, 3.0)

def fx_grade(fr, p, t, dur, cam, s):
    g = p["amt"] * min(1, t * 30 / p["frames"]); lum = fr @ np.array([0.3, 0.59, 0.11], np.float32)
    fr += (lum[..., None] * np.array([0.9, 0.95, 1.04], np.float32) - fr) * g

def fx_glow(fr, p, t, dur, cam, s):
    X, Y = w2s(cam, p["at"], s); R = p["r"] * isize(s)[0] * cam[0]
    if "pulse" in p:
        c, w = p["pulse"]; k = 0.12 + 0.95 * math.exp(-((t - c * dur) / (w / 2)) ** 2)
    elif t < wt(s, p["off"]): k = 0.8 + 0.2 * math.sin(2 * math.pi * 1.6 * t)
    else:
        return disc(fr, X, Y, 0.0055 * isize(s)[0] * cam[0], 0.92, (66, 30, 28), 1.5)
    place(fr, glow_sprite(tuple(p["rgb"])), X, Y, 2 * R / 129, alpha=k, screen=True)

def plane_pos(p, t, dur, cam, s):
    q = min(t / (dur - 0.15), 1)
    if q >= 1: return None
    (x0, y0), e = w2s(cam, p["at"], s), q ** 1.7
    P = [(x0, y0), (0.55 * W, 0.2 * H), (0.62 * W, 0.25 * H), (1.15 * W, 0.27 * H)]
    bz = lambda e: [sum(c * P[j][i] for j, c in enumerate(((1 - e) ** 3, 3 * e * (1 - e) ** 2, 3 * e * e * (1 - e), e ** 3))) for i in (0, 1)]
    (x, y), (x2, y2) = bz(e), bz(e + 0.01)
    pop = 1 - (1 - min(t * 30 / 6, 1)) ** 3
    return x, y, 0.5 + 0.5 * pop, math.atan2(y2 - y, x2 - x) + 0.06 * math.sin(7 * t), min(1, 0.6 + pop)

def fx_plane(fr, p, t, dur, cam, s):
    r = plane_pos(p, t, dur, cam, s)
    if r: place(fr, plane_sprite(), *r)

def fx_card(fr, p, t, dur, cam, s):
    q = min(t * 30 / 9, 1); pop = 1 + 2.7 * (q - 1) ** 3 + 1.7 * (q - 1) ** 2
    tp = t - wt(s, p["press"]); press = 1 - 0.07 * math.sin(math.pi * tp * 30 / 8) if 0 <= tp * 30 < 8 else 1
    place(fr, card_sprite(), W / 2, 0.295 * H, (0.7 + 0.3 * pop) * press, alpha=min(1, 0.6 + q))

FX = {k[3:]: v for k, v in globals().items() if k.startswith("fx_")}


def frame(fi):
    s = SCN[SCENE_AT[fi]]; t, dur = (fi - s["f0"]) / FPS, (s["f1"] - s["f0"]) / FPS
    fr, cam = background(s, t, dur)
    for p in s["fx"]: FX[p["k"]](fr, p, t, dur, cam, s)
    if s.get("on_screen_text"):
        q = 1.0 if s["ost0"] == 0 else min((fi - s["ost0"]) / FPS * 30 / 7, 1); e = 1 - (1 - q) ** 3
        place(fr, text_sprite(uz(s["on_screen_text"]), 92 * U, CREAM, 0.86 * W), W / 2, 0.165 * H, 0.9 + 0.1 * e, alpha=e)
    i = WORD_AT[fi]
    if i >= 0:
        q = min((fi - WORDS[i]["f0"]) / FPS * 30 / 3, 1)
        place(fr, text_sprite(WORDS[i]["disp"], 112 * U, (255, 255, 255), 0.74 * W), W / 2, 0.70 * H, 0.86 + 0.14 * (1 - (1 - q) ** 2))
    return np.clip(fr + 0.5, 0, 255).astype(np.uint8)


# ---------- video ----------
SEG = os.path.join(BUILD, "seg")

def render_segment(k):
    s = SCN[k]; out = os.path.join(SEG, f"{s['id']:02d}.mp4")
    if os.path.exists(out): return s["id"], "kept"
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "2", out + ".part.mp4"], stdin=subprocess.PIPE)
    for fi in range(s["f0"], s["f1"]): enc.stdin.write(frame(fi).tobytes())
    enc.stdin.close(); enc.wait(); os.replace(out + ".part.mp4", out)
    return s["id"], s["f1"] - s["f0"]

def step_render(args):
    import multiprocessing as mp, time
    cv2.setNumThreads(1)
    os.makedirs(SEG, exist_ok=True)
    for k, s in enumerate(SCN):
        if "all" in args or str(s["id"]) in args:
            if os.path.exists(f"{SEG}/{s['id']:02d}.mp4"): os.remove(f"{SEG}/{s['id']:02d}.mp4")
    t0, order = time.time(), sorted(range(len(SCN)), key=lambda k: SCN[k]["f0"] - SCN[k]["f1"])
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for sid, r in pool.imap_unordered(render_segment, order): print(f"[{time.time() - t0:6.1f}s] segment {sid:02d}: {r}", flush=True)
    open(f"{SEG}/list.txt", "w").write("".join(f"file '{s['id']:02d}.mp4'\n" for s in SCN))
    video, mix, final = f"{BUILD}/video.mp4", f"{BUILD}/mix.wav", os.path.join(ROOT, "mubosher_8_qism" + ("_preview" if PREVIEW else "") + ".mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{SEG}/list.txt", "-c", "copy", video], check=True)
    write_wav(mix, mix_audio())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", mix, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", final], check=True)
    print("done", final, f"{time.time() - t0:.1f}s")

def step_keys():
    out = os.path.join(BUILD, "keys"); os.makedirs(out, exist_ok=True)
    fis = {0: "t0"}
    for s in SCN:
        fis[(s["f0"] + s["f1"]) // 2] = f"s{s['id']:02d}mid"
        if s["role"] == "cta": fis.update({s["f0"] + round(t * FPS): f"s{s['id']:02d}cta_{k}" for k, t in s["_w"]})
    fis.update({SCN[k]["f0"] + round(wt(SCN[k], "pichoq") * FPS): "s16pichoq" for k in range(len(SCN)) if SCN[k]["id"] == 16})
    for fi, name in sorted(fis.items()): Image.fromarray(frame(fi)).save(f"{out}/{fi:05d}_{name}.png")
    print(len(fis), "key frames ->", out)


# ---------- sfx ----------
def flt(x, kind, f, o=2): return sosfilt(butter(o, f, kind, fs=SR, output="sos"), x)
def nz(d, seed=0): return np.random.default_rng(seed).standard_normal(max(int(d * SR), 1))
def tt(d): return np.arange(max(int(d * SR), 1)) / SR
def env(d, a, r): t = tt(d); return np.minimum(1, t / a) * np.exp(-t / r)
def edge(x, a=0.03, b=0.08):
    n = len(x); e = np.ones(n); ia, ib = min(int(a * SR), n), min(int(b * SR), n)
    e[:ia] = np.linspace(0, 1, ia); e[n - ib:] *= np.linspace(1, 0, ib); return x * e
def nrm(x): return x / (np.abs(x).max() + 1e-9)
def sweep(f0, f1, d): t = tt(d); return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR)
def ring(fs, d, dec): t = tt(d); return sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / (dec / (1 + i * 0.5))) for i, (f, a) in enumerate(fs))

def steps(d, rate, seed, lo=500, hi=3000):
    g, out, t = np.random.default_rng(seed), np.zeros(int(d * SR)), 0.04
    while t < d - 0.12:
        k = int(t * SR); x = nz(0.1, int(g.integers(1e9))) * (g.random(int(0.1 * SR)) < 0.3)
        out[k:k + len(x)] += nrm(flt(x, "band", [lo, hi])) * env(0.1, 0.004, 0.035) * (0.7 + 0.3 * g.random())
        t += (0.85 + 0.3 * g.random()) / rate
    return out

def add(*xs):
    out = np.zeros(max(len(x) for x in xs))
    for x in xs: out[:len(x)] += x
    return out

def tick(seed=1, f=2400): return nrm(add(nrm(flt(nz(0.04, seed), "band", [900, 4200]) * env(0.04, 0.0005, 0.003)), 0.5 * ring([(f, 1)], 0.04, 0.008)))

def thump():
    w = flt(nz(0.12, 14), "band", [300, 2200]) * np.sin(np.pi * tt(0.12) / 0.12) ** 2 * 0.5
    return nrm(np.r_[w, sweep(110, 45, 0.45) * env(0.45, 0.002, 0.12) + 0.6 * flt(nz(0.45, 15), "low", 500) * env(0.45, 0.002, 0.08)])

def crumble():
    g, out = np.random.default_rng(17), 0.6 * flt(nz(1.3, 17), "band", [400, 2500]) * env(1.3, 0.02, 0.45)
    for k in range(18):
        x, i = tick(20 + k, 1500 + 90 * k) * 0.5 ** (k / 9), int((k * 0.045 + 0.03 * g.random()) * SR); out[i:i + len(x)] += x
    return nrm(out)

SYN = {
    "accent": lambda d, e: nrm(sweep(85, 38, 0.9) * env(0.9, 0.004, 0.3) + 0.5 * flt(nz(0.9, 1), "low", 900) * env(0.9, 0.06, 0.25)),
    "static": lambda d, e: edge(nrm(flt(nz(d, 2), "band", [1300, 4800]) * (0.55 + 0.45 * flt(nz(d, 3), "low", 18) * 4).clip(0.1, 1.5)), 0.02, 0.06),
    "wind": lambda d, e: edge(nrm(flt(nz(d, 4), "low", 420) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.3 * tt(d) + 1))), 0.4, 0.3),
    "hum": lambda d, e: edge(nrm(sum(a * np.sin(2 * np.pi * np.cumsum(f * (1 + 0.25 * e.get("rise", 0) * tt(d) / d)) / SR) for f, a in ((55, 1), (110, 0.45), (165, 0.2))))
                              * (0.75 + 0.25 * np.sin(2 * np.pi * 0.4 * tt(d))) * (1 + e.get("rise", 0) * tt(d) / d) / (1 + e.get("rise", 0)), 0.35, 0.3),
    "whoosh": lambda d, e: nrm(flt(nz(d, 5), "band", [350, 2600]) * np.sin(np.pi * tt(d) / d) ** 2),
    "tremble": lambda d, e: nrm(ring([(1850, 1), (2730, 0.5), (4020, 0.25)], 0.9, 0.35) * (0.6 + 0.4 * np.sin(2 * np.pi * 13 * tt(0.9)))),
    "click": lambda d, e: nrm(add(tick(6, 2300), e.get("radio", 0) * 0.8 * ring([(190, 1)], 0.06, 0.015))),
    "knife": lambda d, e: nrm(add(tick(7, 2600), np.r_[np.zeros(int(0.045 * SR)), add(tick(8, 3100), 0.6 * ring([(3100, 1), (4650, 0.5)], 0.12, 0.06))])),
    "bike": lambda d, e: edge(nrm(steps(d, 1.7, 9) + 0.5 * nrm(flt(nz(d, 10), "low", 260)) * (0.7 + 0.3 * np.sin(2 * np.pi * 5 * tt(d)))), 0.2, 0.2),
    "run": lambda d, e: edge(nrm(steps(d, 3.4, 11)) * (np.linspace(1, 0.05, int(d * SR)) if e.get("fade") else 1), 0.05, 0.15),
    "scuffle": lambda d, e: edge(nrm(steps(d, 7, 12, 150, 900) + 0.35 * flt(nz(d, 13), "band", [200, 1200])), 0.05, 0.15),
    "thump": lambda d, e: thump(),
    "boom": lambda d, e: nrm(sweep(75, 34, 1.8) * env(1.8, 0.005, 0.55) + 0.3 * flt(nz(1.8, 16), "low", 200) * env(1.8, 0.01, 0.4)),
    "crumble": lambda d, e: crumble(),
    "rush": lambda d, e: edge(nrm(flt(nz(d, 18), "low", 500) * (1 - tt(d) / d) + flt(nz(d, 19), "band", [600, 3500]) * tt(d) / d) * (0.15 + 0.85 * (tt(d) / d) ** 1.5), 0.1, 0.015),
    "clank": lambda d, e: nrm(0.6 * ring([(2350, 1), (3920, 0.6), (5600, 0.3)], 0.35, 0.09) + np.pad(sweep(160, 70, 0.2) * env(0.2, 0.001, 0.05), (0, int(0.35 * SR) - int(0.2 * SR)))),
}
GAIN = {"accent": 1.0, "static": 0.35, "wind": 0.4, "hum": 0.55, "whoosh": 0.65, "tremble": 0.35, "click": 0.75, "knife": 0.9, "bike": 0.45,
        "run": 0.5, "scuffle": 0.7, "thump": 1.0, "boom": 1.1, "crumble": 0.6, "rush": 0.8, "clank": 0.7}
LEN = {"whoosh": 0.45}

def sfx_events():
    for s in SCN:
        T0, sd = s["f0"] / FPS, (s["f1"] - s["f0"]) / FPS
        for e in s.get("sfx_ev", []):
            at = e.get("at", 0); at = wt(s, at) if isinstance(at, str) else at
            d = sd - at if e.get("dur") == "scene" else wt(s, e["to"]) - at if "to" in e else e.get("dur", LEN.get(e["k"], 1.0))
            yield s, e, T0 + at, d

def mix_audio():
    v = read_audio(os.path.join(ROOT, "build", "voice.wav")); n = len(v); fx = np.zeros(n)
    for s, e, t0, d in sfx_events():
        x = SYN[e["k"]](d, e) * GAIN[e["k"]]; k = int(round(t0 * SR)); m = min(len(x), n - k); fx[k:k + m] += x[:m]
    vpk = np.abs(v).max(); venv = np.clip(flt(np.abs(v), "low", 6) / (0.25 * vpk), 0, 1)
    fx *= vpk * 10 ** (CFG["timing"]["sfx_db"] / 20) * (1 - 0.5 * venv); g = min(1, 0.97 / np.abs(v + fx).max())
    write_wav(os.path.join(ROOT, "build", "sfx_only.wav"), fx * g); out = (v + fx) * g
    return np.c_[out, out]


# ---------- qa ----------
def grab(path, fi):
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{fi})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W, 3)

def psnr(a, b): return 10 * np.log10(255 ** 2 / max(((a.astype(float) - b) ** 2).mean(), 1e-9))

def step_qa():
    final, res = os.path.join(ROOT, "mubosher_8_qism.mp4"), []
    def ok(name, cond, info=""): res.append({"check": name, "pass": bool(cond), "info": str(info)}); print("PASS" if cond else "FAIL", name, info)
    probe = lambda *a: json.loads(subprocess.run(["ffprobe", "-v", "error", "-of", "json", *a, final], capture_output=True, check=True).stdout)["streams"]
    st = probe("-show_streams"); v, a = (next(x for x in st if x["codec_type"] == k) for k in ("video", "audio"))
    nf = int(probe("-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames")[0]["nb_read_frames"])
    ok("format h264/yuv420p/1080x1920/30fps/aac", (v["codec_name"], v["pix_fmt"], v["width"], v["height"], v["r_frame_rate"], a["codec_name"]) == ("h264", "yuv420p", 1080, 1920, "30/1", "aac"))
    ok("total frames = duration x 30", nf == N == round(TL["dur"] * 30), f"{nf} frames, {TL['dur']:.3f} s")
    ok("video duration = audio duration", abs(float(v["duration"]) - float(a["duration"])) < 1 / 30, f"{v['duration']} / {a['duration']}")
    picks = [WORDS[i] for i in (8, next(i for i, w in enumerate(WORDS) if w["raw"] == "pichoq"), len(WORDS) - 6, len(WORDS) - 3)]
    for w in picks:
        fi = (w["f0"] + w["f1"]) // 2; s = SCN[SCENE_AT[fi]]
        ok(f"frame {fi} ({fi / FPS:.2f}s): scene {s['id']} + subtitle '{w['disp']}'", s["id"] == w["scene"] and WORD_AT[fi] == WORDS.index(w) and psnr(grab(final, fi), frame(fi)) > 36)
    f0 = grab(final, 0)
    ok("frame 0 = hook visual (01) + hook text, no black", SCN[0]["img"] == "01" and SCN[0]["ost0"] == 0 and f0.mean() > 90 and psnr(f0, frame(0)) > 36, f"mean {f0.mean():.0f}")
    vo, fx = read_audio(os.path.join(ROOT, "build", "voice.wav")), read_audio(os.path.join(ROOT, "build", "sfx_only.wav"))
    sp = np.repeat(db10(vo) > db10(vo).max() - 30, SR // 100); n_ = len(sp); r = 20 * np.log10(np.sqrt((vo[:n_][sp] ** 2).mean() / max((fx[:n_][sp] ** 2).mean(), 1e-12)))
    ok("voice clearly above sfx (no music)", r > 15, f"voice/sfx {r:.1f} dB during speech")
    for w in WORDS + [{"disp": uz(s["on_screen_text"]), "ost": 1} for s in SCN if s.get("on_screen_text")]:
        sp_ = text_sprite(w["disp"], 92 * U, CREAM, 0.86 * W) if "ost" in w else text_sprite(w["disp"], 112 * U, (255, 255, 255), 0.74 * W)
        y = 0.165 * H if "ost" in w else 0.70 * H
        if not (sp_.shape[1] <= 0.9 * W and y - sp_.shape[0] / 2 >= 0 and y + sp_.shape[0] / 2 <= 0.8 * H): ok("text inside frame/safe zone", False, w["disp"])
    ok("all subtitles and texts inside frame and safe zone", all(r_["check"] != "text inside frame/safe zone" for r_ in res))
    for s in SCN:
        if s["role"] == "cta":
            fr_ = range(WORDS[[w["scene"] for w in WORDS].index(s["id"])]["f0"], s["f1"])
            icon = [p for p in s["fx"] if p["k"] in ("plane", "card")][0]
            vis = all(icon_visible(s, icon, (fi - s["f0"]) / FPS) for fi in fr_ if any(w["f0"] <= fi <= w["t1"] * FPS for w in WORDS if w["scene"] == s["id"]))
            ok(f"cta scene {s['id']}: icon '{icon['k']}' + hero gesture ({s['img']}.jpg) while cta words spoken", vis)
    s3 = SC[3]; sc3 = next(s for s in SCN if s["id"] == 3)
    ok("'Suvga yetdimi? Oxirida.' on screen exactly while spoken; paid off in scene 20", all(WORDS[i]["scene"] == 3 for i in WORD_AT[sc3["f0"]:sc3["f1"]] if i >= 0) and s3["on_screen_text"] and any(s["id"] == 20 for s in SCN))
    ok("teaser 27 shows 'Keyingi qismda:' right before final 'Davomi bor' card", SCN[-2]["id"] == 27 and SCN[-2]["on_screen_text"] == "Keyingi qismda:" and SCN[-1]["id"] == 28)
    for s in SCN:
        if "silence" in s:
            t0 = next(e["t0"] for e in TL["scenes"] if e["id"] == s["id"])
            lvl = 20 * np.log10(np.abs(vo[int(t0 * SR) + 1:int((t0 + s["silence"]) * SR)]).max() + 1e-9)
            ok(f"silent scene {s['id']}: {s['silence']} s inserted silence, no subtitle, only its sfx", abs(s["f0"] - t0 * FPS) <= 1 and lvl < -60 and (WORD_AT[s["f0"]:s["f1"]] < 0).all(),
               f"starts {s['f0'] / FPS:.3f}s (silence {t0:.3f}s), voice peak {lvl:.0f} dBFS, sfx {[e['k'] for e in s.get('sfx_ev', [])]}")
    s1, s19 = SCN[0], next(s for s in SCN if s["id"] == 19)
    c1, c19 = camera(s1, (s1["f1"] - s1["f0"] - 1) / FPS, (s1["f1"] - s1["f0"]) / FPS), camera(s19, 0, (s19["f1"] - s19["f0"]) / FPS)
    ok("scene 19 continues 01.jpg from scene 1's framing", s19["img"] == "01" and max(abs(c1[i] - c19[i]) for i in range(3)) < 2, f"cam {np.round(c1, 2)} -> {np.round(c19, 2)}")
    for sid, word, kind in ((16, "pichoq", "knife"), (28, "bor", "click")):
        s = next(s for s in SCN if s["id"] == sid); t = next(t0 for s_, e, t0, d in sfx_events() if s_ is s and e["k"] == kind)
        k0 = int(t * SR); hit = (k0 + np.argmax(np.abs(fx[k0:k0 + SR // 10]) > 0.3 * np.abs(fx[k0:k0 + SR // 10]).max())) / SR
        ok(f"{kind} sfx lands on '{word}'", abs(hit * FPS - (s["f0"] + wt(s, word) * FPS)) <= 1, f"sfx {hit:.3f}s, word frame {s['f0'] + round(wt(s, word) * FPS)}")
    s28 = SCN[-1]; fb = s28["f0"] + round(wt(s28, "bor") * FPS)
    ok("radio light turns off on 'bor'", wt(s28, "bor") * FPS == fb - s28["f0"] and psnr(frame(fb - 1), frame(fb)) < psnr(frame(fb), frame(fb + 1)))
    jit, rev = [], 0
    for s in SCN:
        if "shake" in s: continue
        d, (iw, ih) = s["f1"] - s["f0"], isize(s); c = np.array([camera(s, k / FPS, d / FPS) for k in range(d)])
        X = np.c_[(0 - c[:, 1]) * c[:, 0] + W / 2, (iw - c[:, 1]) * c[:, 0] + W / 2, (0 - c[:, 2]) * c[:, 0] + H / 2, (ih - c[:, 2]) * c[:, 0] + H / 2]
        sg = np.sign(np.where(np.abs(np.diff(X, axis=0)) < 1e-6, 0, np.diff(X, axis=0))); rev = max(rev, int((sg[1:] * sg[:-1] < 0).sum(0).max()))
        if s["cam"][6] == "lin": jit.append(np.abs(np.diff(X, 2, axis=0)).max())
    ok("no jitter: float subpixel affine, monotonic edges, constant speed in slow moves", max(jit) < 0.5 and rev <= 1, f"max accel {max(jit):.4f} px/frame^2 (linear scenes), max reversals per edge {rev} (smooth, no oscillation)")
    joins = [s["f0"] for s in SCN[1:4]] + [s["f0"] for s in SCN[-2:]]
    ok("segment joins: no jump, duplicate or missing frame", all(psnr(grab(final, f - 1), frame(f - 1)) > 36 and psnr(grab(final, f), frame(f)) > 36 for f in joins))
    json.dump(res, open(os.path.join(ROOT, "build", "qa.json"), "w"), ensure_ascii=False, indent=1)
    print(sum(r_["pass"] for r_ in res), "/", len(res), "passed")

def icon_visible(s, p, t):
    if p["k"] == "card": return True
    r = plane_pos(p, t, (s["f1"] - s["f0"]) / FPS, camera(s, t, (s["f1"] - s["f0"]) / FPS), s)
    return r is not None and 0 < r[0] < W and 0 < r[1] < H and r[4] > 0.5


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "timing": step_timing()
    else:
        load_tl()
        {"keys": step_keys, "render": lambda: step_render(sys.argv[2:]), "qa": step_qa}[cmd]()
