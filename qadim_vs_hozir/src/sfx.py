"""Soft SFX synthesized in numpy, placed from anim.json, ducked under the voice and mixed."""
import os, subprocess
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def rng(seed): return np.random.default_rng(seed)
def tt(d): return np.arange(int(d * SR)) / SR
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
def lp(x, f): return sosfilt(butter(2, f, "low", fs=SR, output="sos"), x)
def env(d, a, r): t = tt(d); return np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(t - a, 0) / r)
def bell(d, peak=0.4): t = tt(d) / d; return np.sin(np.pi * np.clip(t ** (np.log(0.5) / np.log(peak)), 0, 1)) ** 2
def ping(d, f, dec, a=0.002): t = tt(d); return np.sin(2 * np.pi * f * t) * env(d, a, dec)
def norm(x): return x / (np.abs(x).max() + 1e-9)

def thump(f=110, dec=0.04, d=0.15, seed=0):
    return ping(d, f, dec) + 0.4 * lp(rng(seed).normal(0, 1, int(d * SR)), 900) * env(d, 0.002, dec * 0.5)

def make(kind, dur=0.0):
    n = lambda d, s=1: rng(s).normal(0, 1, int(d * SR))
    if kind == "accent":
        t = tt(1.2); return norm((np.sin(2 * np.pi * 98 * t) + 0.5 * np.sin(2 * np.pi * 147 * t)) * env(1.2, 0.012, 0.35) + 0.3 * lp(n(1.2), 700) * bell(1.2, 0.15))
    if kind == "roar":
        t = tt(1.3); f = 82 + 10 * np.sin(2 * np.pi * 3 * t) - 14 * t; ph = 2 * np.pi * np.cumsum(f) / SR
        tone = sum(np.sin(k * ph) / k for k in range(1, 9)) * (1 + 0.45 * np.sin(2 * np.pi * 27 * t))
        return norm(lp(tone, 520) + 0.5 * bp(n(1.3, 2), 140, 650)) * env(1.3, 0.18, 0.45)
    if kind in ("whoosh", "swish", "planeswish", "timejump"):
        d, lo, hi, pk = {"whoosh": (0.5, 300, 1800, 0.45), "swish": (0.32, 900, 4500, 0.3), "planeswish": (0.7, 700, 3800, 0.4), "timejump": (0.9, 250, 2400, 0.7)}[kind]
        x = bp(n(d, 3), lo, hi) * bell(d, pk)
        if kind == "timejump": t = tt(d); x = norm(x) + 0.35 * np.sin(2 * np.pi * (520 * t + 300 * t * t)) * bell(d, 0.6)
        return norm(x)
    if kind == "pour":
        d = 1.9; am = np.clip(lp(n(d, 4), 14) * 12 + 0.6, 0, None)
        bub = sum(np.roll(ping(d, f, 0.025), int(s * SR)) for f, s in zip(rng(5).uniform(450, 900, 14), rng(6).uniform(0.1, 1.6, 14)))
        return norm(bp(n(d), 900, 3200) * am + 0.25 * bub) * bell(d, 0.3)
    if kind == "tap": return norm(ping(0.3, 1900, 0.045) + 0.5 * ping(0.3, 2950, 0.03) + 0.6 * thump(190, 0.03, 0.3))
    if kind == "thud": t = tt(0.7); return norm(np.sin(2 * np.pi * (58 * t - 9 * t * t)) * env(0.7, 0.004, 0.18) + 0.5 * lp(n(0.7, 7), 280) * env(0.7, 0.002, 0.05))
    if kind == "clatter":
        x = np.zeros(int(0.5 * SR))
        for s, a in ((0, 1), (0.09, 0.6), (0.21, 0.35)): x[int(s * SR):] += a * (ping(0.5, 2250, 0.035) + 0.6 * ping(0.5, 3150, 0.025))[: len(x) - int(s * SR)]
        return norm(x)
    if kind == "rustle":
        d = 0.9; am = np.clip(lp(n(d, 8), 30) * 25, 0, None) ** 1.5
        return norm(bp(n(d, 9), 1400, 6000) * am) * bell(d, 0.35)
    if kind == "drone":
        d = 2.6; t = tt(d); return norm(np.sin(2 * np.pi * 55 * t) + 0.7 * np.sin(2 * np.pi * 82.6 * t) + 0.4 * np.sin(2 * np.pi * 111.2 * t)) * bell(d, 0.55)
    if kind == "boom": t = tt(1.8); return norm(np.sin(2 * np.pi * (72 * t - 12 * t * t)) * env(1.8, 0.01, 0.55) + 0.4 * lp(n(1.8, 10), 180) * env(1.8, 0.005, 0.4))
    if kind == "slap": return norm(bp(n(0.35, 11), 600, 3600) * env(0.35, 0.001, 0.035) + 0.7 * thump(125, 0.05, 0.35, 12))
    if kind == "pop": t = tt(0.25); return norm(np.sin(2 * np.pi * np.cumsum(900 * np.exp(-t / 0.05) + 380) / SR) * env(0.25, 0.003, 0.06))
    if kind in ("steps", "tiptap"):
        step, x = (0.16, np.zeros(int(dur * SR))) if kind == "steps" else (0.24, np.zeros(int(dur * SR)))
        for k, s in enumerate(np.arange(0, dur - 0.15, step)):
            e = thump(105 if k % 2 else 125, 0.035, 0.15, k) if kind == "steps" else ping(0.15, 1250 if k % 2 else 1050, 0.022) + 0.3 * thump(400, 0.01, 0.15, k)
            x[int(s * SR): int(s * SR) + len(e)] += (0.8 + 0.2 * (k % 2)) * e[: len(x) - int(s * SR)]
        return norm(x)
    raise KeyError(kind)

LEVEL = -18
GAIN = {"accent": 0.8, "roar": 1.0, "pour": 0.6, "drone": 0.5, "rustle": 0.7, "tiptap": 0.6, "steps": 0.8, "boom": 1.0, "thud": 1.0, "slap": 0.9}

def mix(scenes, ts, dur, trim):
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{trim:.3f}", "-i", os.path.join(ROOT, "voice.mp3"), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                                       capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    N = int(round(dur * SR)); voice = np.zeros(N); voice[: min(N, len(pcm))] = pcm[:N]
    bus = np.zeros(N + SR * 3); vpk = np.abs(voice).max(); vrms = np.sqrt(np.mean(voice[np.abs(voice) > 0.01] ** 2))
    for sc in scenes:
        for ev in sc.get("sfx", []):
            kind, at = ev[0], sc["f0"] / 30 + ts(sc, ev[1]); x = make(kind, *ev[2:])
            x *= min(vrms * 10 ** (LEVEL / 20) * GAIN.get(kind, 0.85) / np.sqrt(np.mean(x[np.abs(x) > 0.05] ** 2)), vpk * 10 ** (-10 / 20))
            i = int(at * SR); bus[i: i + len(x)] += x
    bus = bus[:N]
    rms = np.sqrt(lp(voice ** 2, 8).clip(0)); sp = np.clip(rms / (0.25 * rms.max()), 0, 1)
    duck = 1 - 0.5 * lp(sp, 4).clip(0, 1)
    out = voice + bus * duck
    out *= min(1.0, 0.97 / np.abs(out).max())
    path = os.path.join(ROOT, "build", "mix.wav")
    wavfile.write(path, SR, (np.repeat(out[:, None], 2, 1) * 32767).astype(np.int16))
    np.save(os.path.join(ROOT, "build", "levels.npy"), np.stack([voice, bus * duck]).astype(np.float32))
    return path
