"""Final sound: voice with the sound_only silences inserted + soft synthesized sfx from episode.json cues,
ducked under speech -> build/mix.wav (exactly frames/fps long)."""
import os, sys, math, wave
import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ep5
from timing import load_pcm, SR

N = round(ep5.NF / ep5.FPS * SR)
RNG = np.random.default_rng(55)


def filt(x, lo=None, hi=None, order=2):
    if lo and hi: sos = signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif hi: sos = signal.butter(order, hi, "lowpass", fs=SR, output="sos")
    else: sos = signal.butter(order, lo, "highpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x)


def tt(d): return np.arange(int(d * SR)) / SR
def noise(d): return RNG.standard_normal(int(d * SR))
def fade(x, a=0.01, r=0.05):
    n = len(x); na, nr = min(int(a * SR), n // 2), min(int(r * SR), n // 2)
    e = np.ones(n); e[:na] = np.linspace(0, 1, na); e[n - nr:] = np.linspace(1, 0, nr) if nr else 1
    return x * e


def room(x, dec=0.25, mix=0.25):
    ir = noise(dec * 2) * np.exp(-tt(dec * 2) / dec * 3); ir = filt(ir, 200, 3000) / 30
    return x + mix * signal.fftconvolve(x, ir)[:len(x)]


def s_crackle(d):
    x = filt(noise(d), 500, 3200) * (0.4 + 0.6 * filt(np.abs(noise(d)), hi=8))
    pops = np.zeros(int(d * SR)); idx = RNG.integers(0, len(pops), int(d * 40)); pops[idx] = RNG.uniform(-3, 3, len(idx))
    return fade(x * 0.5 + filt(pops, 800, 4000), 0.01, 0.15)


def s_static(d): return fade(s_crackle(d) * (0.8 + 0.2 * np.sin(2 * math.pi * 6 * tt(d))), 0.03, 0.004)


def s_hum(d):
    t = tt(d); x = sum(a * np.sin(2 * math.pi * f * t + p) for f, a, p in ((100, 1, 0), (150, .35, 1), (200, .5, 2), (300, .2, .5), (400, .1, 1.5)))
    return fade(x * (1 + 0.15 * filt(noise(d), hi=3)), 0.08, 0.01)


def s_tick(): t = tt(0.05); return fade(filt(noise(0.05), 1200, 4500) * np.exp(-t / 0.006) + 0.4 * np.sin(2 * math.pi * 2100 * t) * np.exp(-t / 0.012), 0.0005, 0.01)


def s_click():
    t = tt(0.09)
    ch = filt(noise(0.09), 1500, 5000) * np.exp(-t / 0.008)
    iq = np.sin(2 * math.pi * 1750 * t) * np.exp(-t / 0.025) * np.clip(t / 0.004, 0, 1)
    return filt(fade(ch + 0.6 * iq, 0.0005, 0.02), hi=6000)


def s_register():
    t = tt(1.3)
    clunk = (np.sin(2 * math.pi * 110 * t) * np.exp(-t / 0.04) + 0.5 * filt(noise(1.3), 200, 1500) * np.exp(-t / 0.03))
    bell = sum(a * np.sin(2 * math.pi * f * t) * np.exp(-t / dcy) for f, a, dcy in ((1046, 1, .55), (2093, .35, .35), (3140, .12, .2)))
    bell = np.r_[np.zeros(int(0.06 * SR)), bell[:-int(0.06 * SR)]]
    return filt(fade(room(clunk + 0.7 * bell), 0.001, 0.3), hi=5000)


def s_brush(d):
    out = np.zeros(int(d * SR)); t0 = 0.0; k = 0
    while t0 < d - 0.3:
        ln = 0.35 + 0.2 * (k % 3) / 2; n = int(ln * SR); i = int(t0 * SR)
        st = filt(noise(ln), 700, 3800) * (0.5 + 0.5 * filt(np.abs(noise(ln)), hi=30) * 3)
        st *= np.sin(math.pi * np.linspace(0, 1, n)) ** 1.5
        out[i:i + n] += st[:len(out) - i]; t0 += ln + 0.12; k += 1
    return fade(out, 0.02, 0.1)


def s_flicker_clicks(d, t_abs):
    out = np.zeros(int(d * SR)); k0 = math.floor(t_abs * 14)
    for k in range(k0, k0 + int(d * 14) + 1):
        i = int((k / 14 - t_abs) * SR)
        if 0 <= i < len(out) and ep5.hnoise(77, k) > 0.3:
            c = s_tick() * (0.5 + 0.5 * ep5.hnoise(78, k)); out[i:i + len(c)] += c[:len(out) - i]
    return out + 0.15 * s_hum(d) * (filt(np.abs(noise(d)), hi=14) > 0.6)


def ss_env(t, d): u = np.clip(t / d, 0, 1); return np.sin(math.pi * u) ** 0.7 + 0.2


def s_creak(d):
    t = tt(d); rate = 30 + 18 * np.sin(2 * math.pi * 0.6 * t) + 60 * filt(noise(d), hi=4)
    ph = np.cumsum(rate / SR); pulses = (np.diff(np.floor(ph), prepend=0) > 0).astype(float) * (0.6 + 0.4 * RNG.random(len(t)))
    x = sum(filt(pulses, f * 0.8, f * 1.25) * a for f, a in ((110, 1), (230, 0.6), (420, 0.25)))
    return fade(room(x * ss_env(t, d)), 0.15, 0.25)


def s_growl(d):
    t = tt(d); am = 0.6 + 0.4 * np.sin(2 * math.pi * 28 * t + 2 * np.sin(2 * math.pi * 3 * t))
    tone = np.sin(2 * math.pi * (58 + 4 * np.sin(2 * math.pi * 5 * t)) * t) + 0.5 * np.sin(2 * math.pi * 116 * t)
    x = (filt(noise(d), 60, 320) * 2 + 0.6 * tone) * am
    return filt(fade(x * ss_env(t, d), 0.2, 0.3), hi=800)


def s_gate():
    t = tt(0.9)
    thump = np.sin(2 * math.pi * (70 + 40 * np.exp(-t / 0.03)) * t) * np.exp(-t / 0.12)
    wood = filt(noise(0.9), 200, 1400) * np.exp(-t / 0.05)
    rattle = sum(np.sin(2 * math.pi * f * t) * np.exp(-t / 0.25) * a for f, a in ((410, .3), (655, .2), (930, .12)))
    return filt(fade(room(thump + 0.8 * wood + 0.3 * rattle, 0.35, 0.4), 0.001, 0.3), hi=3000)


def s_thud():
    t = tt(0.6); f = 40 + 50 * np.exp(-t / 0.08)
    x = np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t / 0.18) + 0.25 * filt(noise(0.6), 800, 3000) * np.exp(-t / 0.004)
    return fade(x, 0.002, 0.15)


def s_radio_click():
    c, a, d = np.zeros(int(0.14 * SR)), s_click(), int(0.03 * SR)
    c[:len(a)] += a; c[d:d + len(a)] += 0.7 * a
    st = s_crackle(0.08); c[:len(st)] += 0.4 * st
    return c


GEN = {"crackle": s_crackle, "static": s_static, "hum": s_hum, "tick": s_tick, "click": s_click, "register": s_register,
       "brush": s_brush, "creak": s_creak, "growl": s_growl, "gate": s_gate, "thud": s_thud, "radio_click": s_radio_click}
HAS_END = {"crackle", "static", "hum", "brush", "creak", "growl", "flicker_clicks"}
BED = {"hum": -8, "static": -3}  # extra dB for steady beds


def cues():
    """one-shots as they are; continuous sounds merged across touching scenes, with their level envelopes"""
    spans, out = [], []
    for sc in ep5.EP["scenes"]:
        sid = sc["id"]
        for c in sc.get("sfx_cues", []):
            t0 = ep5.tval(sid, c[1])
            if c[0] not in HAS_END:
                out.append((sid, c[0], t0, GEN[c[0]]())); continue
            t1 = ep5.tval(sid, c[2]) + (1 / ep5.FPS if c[2] == "end" else 0)
            lv = (t0, c[3], c[4] if len(c) > 4 else c[3], ep5.tval(sid, c[5]) if len(c) > 5 else t0) if len(c) > 3 else (t0, 1, 1, t0)
            if spans and spans[-1][1] == c[0] and abs(spans[-1][3] - t0) < 1e-3:
                spans[-1][3] = t1; spans[-1][4].append(lv)
            else:
                spans.append([sid, c[0], t0, t1, [lv]])
        if ep5.has_alpha(sid) and any("seq" in f for f in sc["fx"]):
            out += [(sid, "click", t, s_click()) for t, _ in ep5.alphabet_events(sid)]
    for sid, kind, t0, t1, lvs in spans:
        snd = s_flicker_clicks(t1 - t0, t0) if kind == "flicker_clicks" else GEN[kind](t1 - t0)
        t = t0 + np.arange(len(snd)) / SR; e = np.ones(len(snd))
        for a, l0, l1, r in lvs:
            m = t >= a; e[m] = np.interp(t[m], [a, max(r, a + 1e-3)], [l0, l1])
        out.append((sid, kind, t0, snd * e))
    return out


GAIN_DB = 11  # the narration arrives at about -28 LUFS; bring the mix near -16 LUFS


def limit(x, ceil=0.89):
    """zero-lag peak limiter: 5 ms look-around peak envelope, smooth gain, hard guard"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    g = np.minimum(1, ceil / np.maximum(maximum_filter1d(np.abs(x), int(0.005 * SR)), 1e-9))
    g = signal.sosfiltfilt(signal.butter(1, 30, fs=SR, output="sos"), minimum_filter1d(g, int(0.02 * SR)))
    return np.clip(x * np.minimum(g, 1), -ceil, ceil)


def voice_track():
    v = load_pcm(os.path.join(ep5.ROOT, "assets", "voice.mp3")).astype(np.float64)
    parts, prev = [], 0
    for at, dur in ep5.TM["inserts"]:
        i = int(round(at * SR)); parts += [v[prev:i], np.zeros(int(round(dur * SR)))]; prev = i
    v = np.concatenate(parts + [v[prev:]])
    return np.pad(v, (0, max(0, N - len(v))))[:N]


def build():
    voice = voice_track()
    env = np.sqrt(signal.sosfilt(signal.butter(2, 8, fs=SR, output="sos"), voice ** 2).clip(0))
    active = env > 0.02 * env.max()
    v_rms = np.sqrt((voice[active] ** 2).mean())
    duck = signal.sosfilt(signal.butter(1, 3, fs=SR, output="sos"), active.astype(float))
    duck = 10 ** (-6 * np.clip(duck * 1.5, 0, 1) / 20)
    sfx = np.zeros(N)
    for sid, kind, t0, snd in cues():
        a = np.abs(snd); body = snd[a > 0.05 * a.max()]
        rel = -10 if ep5.SC[sid]["role"] == "sound_only" else -18
        g = v_rms * 10 ** ((rel + BED.get(kind, 0)) / 20) / (np.sqrt((body ** 2).mean()) + 1e-9)
        i = int(round(t0 * SR)); n = min(len(snd), N - i)
        sfx[i:i + n] += g * snd[:n]
    end_click = ep5.tval(29, "w:Davomi") + 0.15
    sfx[int(end_click * SR):] = 0  # after the closing radio click all sfx stop
    mix = limit((voice + sfx * duck) * 10 ** (GAIN_DB / 20))
    pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    path = os.path.join(ep5.BUILD, "mix.wav"); os.makedirs(ep5.BUILD, exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(np.repeat(pcm, 2).tobytes())
    np.save(os.path.join(ep5.BUILD, "stems.npy"), np.stack([voice, sfx * duck]).astype(np.float32))
    print("mix", path, N / SR, "s; voice rms", round(20 * math.log10(v_rms), 1), "dBFS")


if __name__ == "__main__":
    build()
