import json, numpy as np
from scipy import signal
from scipy.io import wavfile
from render import timeline, WORK, FPS

SR = 48000
R = np.random.RandomState(5)


def bp(x, lo, hi): return signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=SR, output="sos"), x)
def lp(x, fc): return signal.sosfilt(signal.butter(2, fc, "low", fs=SR, output="sos"), x)
def tt(d): return np.arange(int(d * SR)) / SR
def fade(x, a=0.2, b=0.3):
    n = len(x); e = np.ones(n); na, nb = int(a * SR), int(b * SR)
    e[:na] = np.linspace(0, 1, na) ** 2; e[n - nb:] = np.minimum(e[n - nb:], np.linspace(1, 0, nb) ** 2); return x * e
def thump(f0, f1, d, dec):
    t = tt(d); return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR) * np.exp(-t / dec) * np.minimum(1, t / 0.003)


def static(d=0.45):
    t = tt(d); x = bp(R.randn(len(t)), 500, 3200) * (1 + 1.5 * (R.rand(len(t)) > 0.995))
    return lp(x, 3500) * np.minimum(1, t / 0.006) * np.exp(-np.maximum(t - 0.25, 0) / 0.07)
def hiss(d): t = tt(d); return fade(bp(R.randn(len(t)), 3000, 8000) * (0.8 + 0.2 * np.sin(2 * np.pi * 3 * t)), 0.15, 0.3)
def lap(d):
    t = tt(d); e = sum(np.exp(-0.5 * ((t - c) / 0.18) ** 2) for c in np.arange(0.3, d, 0.75))
    return fade(bp(R.randn(len(t)), 150, 900) * e, 0.1, 0.3)
def plunge(d):
    t = tt(d); x = 1.4 * thump(140, 45, d, 0.18) + bp(R.randn(len(t)), 300, 1800) * np.exp(-t / 0.22) * 0.8
    for c in R.rand(14) * 0.9 + 0.15:
        k = (t >= c) & (t < c + 0.04); tb = t[k] - c
        x[k] += 0.35 * np.sin(2 * np.pi * (350 + 300 * R.rand()) * tb * (1 + 6 * tb)) * np.sin(np.pi * tb / 0.04)
    return fade(lp(x, 1200) + 0.25 * lp(R.randn(len(t)), 150) * np.minimum(1, t / 0.4), 0.002, 0.3)
def wind(d): t = tt(d); return fade(bp(R.randn(len(t)), 120, 500) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t)), 0.3, 0.4)
def drone(d):
    t = tt(d); return fade(sum(a * np.sin(2 * np.pi * f * t + p) for f, a, p in ((55, 1, 0), (82.6, 0.5, 1), (110.4, 0.35, 2))) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.3 * t)), 0.4, 0.4)
def growl(d=1.3):
    t = tt(d); x = lp(R.randn(len(t)), 220) * (0.6 + 0.4 * np.sin(2 * np.pi * 21 * t)) + 0.5 * np.sin(2 * np.pi * 62 * t + 3 * np.sin(2 * np.pi * 5 * t))
    return lp(x, 400) * np.minimum(1, t / 0.18) * np.exp(-np.maximum(t - 0.4, 0) / 0.3)
def clunk(d=0.7):
    t = tt(d); x = thump(95, 48, d, 0.12)
    x[int(0.09 * SR):] += 0.6 * thump(80, 45, d - 0.09, 0.1)
    x += bp(R.randn(len(t)), 1200, 3500) * np.exp(-t / 0.02) * 0.5 + sum(0.12 * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.15) for f in (420, 1130))
    return lp(x, 4000)
def tick(d):
    x = np.zeros(int(d * SR)); c = tt(0.03)
    k = bp(R.randn(len(c)), 2000, 5000) * np.exp(-c / 0.004) + 0.4 * np.sin(2 * np.pi * 1700 * c) * np.exp(-c / 0.006)
    for i, s in enumerate(np.arange(0.1, d - 0.05, 0.5)): x[int(s * SR):int(s * SR) + len(c)] += k * (1 if i % 2 == 0 else 0.7)
    return x
def engines(d):
    t = tt(d); f = 44 - 10 * t / d; ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 9)) + 0.6 * lp(R.randn(len(t)), 300)
    return fade(lp(x, 900) * (0.35 + np.exp(-0.5 * ((t - d * 0.45) / (d * 0.28)) ** 2)), 0.3, 0.4)
def lamp(d=0.45):
    t = tt(d); fl = (np.sin(2 * np.pi * 11 * (t - 0.3)) > 0) * (t < 0.3)
    x = lp(np.sign(np.sin(2 * np.pi * 100 * t)), 1500) * 0.25 * fl
    c = t - 0.3; x += (c >= 0) * bp(R.randn(len(t)), 1500, 5000) * np.exp(-np.maximum(c, 0) / 0.006)
    return x
def click(d=0.12):
    t = tt(d); x = bp(R.randn(len(t)), 1500, 5000) * np.exp(-t / 0.004) + 0.5 * np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.015)
    c = np.maximum(t - 0.035, 0); x += (t >= 0.035) * 0.6 * bp(R.randn(len(t)), 2000, 6000) * np.exp(-c / 0.004)
    return x

PRE = {"lamp": 0.3}
FIXED = {"static": 0.45, "growl": 1.3, "clunk": 0.7, "lamp": 0.45, "click": 0.12}


def main():
    tl = timeline(); n = tl["n"]; N = int(round(n / FPS * SR))
    v = np.fromfile(f"{WORK}/orig48.f32", np.float32).astype(np.float64)
    i = int(round(tl["ins_at"] * SR))
    v = np.concatenate([v[:i], np.zeros(int(round(tl["ins"] * SR))), v[i:]])
    v = np.pad(v, (0, max(0, N - len(v))))[:N]
    fr = np.sqrt(np.convolve(v ** 2, np.ones(1200) / 1200, "same"))
    vref = np.percentile(fr[fr > fr.max() * 0.05], 70)
    bus = np.zeros(N)
    for sc in tl["scenes"]:
        t0, t1 = sc["f0"] / FPS, sc["f1"] / FPS
        words = {w["text"]: w["start"] for w in tl["words"] if w["scene"] == sc["id"]}
        for e in sc.get("sfx", []):
            k = e["k"]; at = e.get("at", 0)
            st = (words[at] if isinstance(at, str) else t0 + at) - PRE.get(k, 0)
            x = globals()[k](FIXED.get(k, t1 - st))
            x = x / (np.sqrt(np.mean(x[np.abs(x) > 1e-4] ** 2)) + 1e-9) * vref * 10 ** (e["db"] / 20)
            a = int(round(st * SR)); bus[a:a + len(x)] += x[:N - a]
    env = signal.sosfilt(signal.butter(1, 6, fs=SR, output="sos"), np.abs(v)) * 1.6
    duck = 1 - 0.5 * np.clip(env / (np.percentile(env, 90) + 1e-9), 0, 1)
    mix = v + bus * duck
    mix *= min(1.0, 0.89 / np.abs(mix).max())
    wavfile.write(f"{WORK}/mix.wav", SR, (np.stack([mix, mix], 1) * 32767).astype(np.int16))
    sp = fr > fr.max() * 0.05
    bf = np.sqrt(np.convolve((bus * duck) ** 2, np.ones(1200) / 1200, "same"))
    print(f"len {N / SR:.4f}s  voice rms {20 * np.log10(vref):.1f} dB  sfx rms (all) {20 * np.log10(np.sqrt(np.mean((bus * duck) ** 2)) + 1e-12):.1f}  "
          f"sfx/voice during speech {20 * np.log10(np.sqrt(np.mean(bf[sp] ** 2)) / np.sqrt(np.mean(fr[sp] ** 2))):.1f} dB")


if __name__ == "__main__": main()
