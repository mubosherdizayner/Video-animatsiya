"""Synthesize the soft sound effects (no downloads) and write a 62.5 s stereo track.
usage: sfx.py OUT.wav"""
import sys, numpy as np
from scipy.signal import butter, sosfilt, lfilter
from scipy.io import wavfile

SR, DUR = 48000, 62.5
rng = np.random.default_rng(2004)
mix = np.zeros((int(SR * DUR), 2), np.float32)


def band(x, lo=None, hi=None, order=4):
    if lo and hi: sos = butter(order, [lo, hi], "bandpass", fs=SR, output="sos")
    elif lo: sos = butter(order, lo, "highpass", fs=SR, output="sos")
    else: sos = butter(order, hi, "lowpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def env(n, a, d, shape=1.0):
    t = np.arange(n) / SR
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-np.maximum(t - a, 0) / d) ** shape


def fade(x, fi, fo):
    n = len(x); e = np.ones(n)
    e[:int(fi * SR)] = np.linspace(0, 1, int(fi * SR)); e[n - int(fo * SR):] = np.linspace(1, 0, int(fo * SR))
    return x * e


def add(t, x, db, pan=0.0, peak=True):
    """Place mono x at t seconds, normalised to a peak (or RMS) level in dBFS."""
    x = np.asarray(x, np.float32)
    ref = np.abs(x).max() if peak else np.sqrt(np.mean(x ** 2))
    x = x / max(ref, 1e-9) * 10 ** (db / 20)
    i = int(round(t * SR)); j = min(i + len(x), len(mix))
    mix[i:j, 0] += x[:j - i] * np.sqrt(0.5 * (1 - pan)) * 1.414
    mix[i:j, 1] += x[:j - i] * np.sqrt(0.5 * (1 + pan)) * 1.414


def noise(sec): return rng.standard_normal(int(sec * SR))


def squeak(sec, f0):
    n = int(sec * SR); t = np.arange(n) / SR
    f = f0 * (1 + 0.12 * np.sin(2 * np.pi * 1.5 * t / sec)) * (1 + 0.02 * np.sin(2 * np.pi * 31 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)
    jitter = band(rng.standard_normal(n), hi=40, order=2); jitter = 0.6 + 0.4 * jitter / np.abs(jitter).max()
    e = np.minimum(t / 0.02, 1) * np.minimum((sec - t) / 0.05, 1)
    return band(tone * jitter * e, hi=2600)


def buzz(sec, hz=100, crackle=0.3):
    n = int(sec * SR); t = np.arange(n) / SR
    x = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, 9))
    x = x + crackle * band(noise(sec), 2000, 6000) * (rng.random(n) < 0.02)
    return band(x * env(n, 0.005, sec / 3), hi=4000)


def click(sec=0.06, f=1500, thump=0.6):
    n = int(sec * SR); t = np.arange(n) / SR
    x = band(noise(sec), 800, 5000) * np.exp(-t / 0.004) + np.sin(2 * np.pi * f * t) * np.exp(-t / 0.012) * 0.5
    return x + thump * np.sin(2 * np.pi * 85 * t) * np.exp(-t / 0.03)


def grains(sec, rate, lo, hi, dec=0.004):
    n = int(sec * SR); x = np.zeros(n)
    idx = rng.integers(0, n, int(rate * sec)); x[idx] = rng.uniform(0.2, 1, len(idx)) * rng.choice([-1, 1], len(idx))
    x = lfilter([1], [1, -np.exp(-1 / (dec * SR))], x)
    return band(x, lo, hi)


def laugh(t0, f0, syll, vowel=(900, 1450, 2800), rate=6.0):
    """Formant-synthesised 'ha-ha' (glottal pulses through vowel resonators), very soft."""
    sec = syll / rate + 0.25; n = int(sec * SR); t = np.arange(n) / SR
    k = np.floor(t * rate); u = t * rate - k
    on = (k < syll) & (u < 0.62)
    f = f0 * (1.15 - 0.25 * k / max(syll, 1)) * (1 + 0.05 * np.sin(2 * np.pi * 5 * t))
    ph = np.cumsum(f) / SR
    pulses = (np.diff(np.floor(ph), prepend=0) > 0).astype(float)
    a = np.where(on, np.sin(np.pi * np.clip(u / 0.62, 0, 1)) ** 0.7, 0)
    src = pulses * a + band(rng.standard_normal(n), 800, 4000) * a * np.where(u < 0.18, 0.5, 0.06)
    y = np.zeros(n)
    for fc, bw in zip(vowel, (110, 140, 220)):
        r = np.exp(-np.pi * bw / SR); th = 2 * np.pi * fc / SR
        y += lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], src)
    return band(y, 150, 5000)


def clap():
    n = int(0.08 * SR); t = np.arange(n) / SR
    return band(noise(0.08), 700, 2600) * np.exp(-t / 0.016) * np.minimum(t / 0.0015, 1)


def tick():
    n = int(0.06 * SR); t = np.arange(n) / SR
    x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in ((2300, 1, 0.012), (3500, 0.6, 0.008), (900, 0.7, 0.02)))
    return x + band(noise(0.06), 1500, 6000) * np.exp(-t / 0.002) * 0.6


# 1: finger squeaks on glass
for t, d, f in ((0.0, 0.2, 820), (0.4, 0.2, 760), (0.8, 0.2, 800), (1.2, 0.4, 700)):
    add(t, squeak(d, f), -24, 0.15)
# 2: bulb buzz + click on each flicker
for t in (3.60, 3.733):
    add(t, buzz(0.12, 100), -26, -0.2); add(t, click(0.05, 2200, 0.2), -28, -0.2)
# 3: low bazaar murmur
m = band(noise(2.5), 250, 1800, 2) * (0.5 + 0.5 * np.abs(band(noise(2.5), hi=6, order=2)) * 8)
add(5.0, fade(m, 0.25, 0.35), -38, 0.0, peak=False)
# 5: soft tinsel rustle
add(10.15, fade(band(grains(2.2, 900, 3000, 9000, 0.0015), hi=9000) * (0.4 + np.abs(band(noise(2.2), hi=3, order=2)) * 6), 0.3, 0.5), -32, 0.25)
# 7: snow crunch steps (adults + lighter kids)
for k, t in enumerate(np.arange(15.1, 17.4, 0.46)):
    add(t, grains(0.16, 2500, 400, 3500, 0.003) * env(int(0.16 * SR), 0.012, 0.05), -24 - (k % 2) * 2, -0.3 + 0.6 * (k % 2))
    add(t + 0.21, grains(0.11, 2500, 600, 4000, 0.002) * env(int(0.11 * SR), 0.008, 0.035), -30, 0.1)
# 9: kids' laughter, low
add(20.25, laugh(0, 330, 6), -27, -0.25); add(20.6, laugh(0, 380, 5, (1000, 1700, 3000)), -29, 0.3); add(21.7, laugh(0, 350, 4), -30, -0.1)
# 13: electric buzz on each window flicker
for t in (31.2, 31.333):
    add(t, buzz(0.11, 50, 0.6), -25, 0.1)
# 15: soft claps
for kid, (p, start) in enumerate(((-0.3, 35.12), (0.3, 35.25))):
    for t in np.arange(start, 36.9, 0.27 + 0.03 * kid):
        add(t + rng.uniform(-0.015, 0.015), clap(), -26 - rng.uniform(0, 3), p)
# 16: soft TV static hiss
add(37.5, fade(band(noise(2.5), 300, 7000) * (0.8 + 0.2 * band(noise(2.5), hi=8, order=2)), 0.15, 0.4), -40, 0.35, peak=False)
# 17: clock ticks
for t in (40.2, 41.2, 42.2):
    add(t, tick(), -25, 0.3)
# 19: power cut click (clear, in silence)
add(45.0, click(0.09, 1500, 0.8), -14, 0.0)
# 20: match strike + ignition
n = int(0.28 * SR)
scr = grains(0.28, 6000, 1200, 6500, 0.0012) * np.linspace(0.4, 1, n) ** 1.5
ign = band(noise(0.7), 150, 900, 2) * env(int(0.7 * SR), 0.06, 0.18)
add(47.60, scr, -16, 0.1); add(47.86, ign, -20, 0.1)
# 21: soft family laughter, low
for t, f, s, p, v in ((50.2, 135, 6, -0.3, (700, 1150, 2500)), (50.35, 220, 5, 0.2, (850, 1300, 2700)), (50.6, 330, 6, 0.4, (1000, 1650, 3000)), (51.4, 210, 4, -0.1, (850, 1300, 2700))):
    add(t, laugh(0, f, s, v, 5.2), -30, p)
# 22: distant fireworks
for t in (52.8, 53.6, 54.3):
    nb = int(0.9 * SR); tt = np.arange(nb) / SR
    boom = band(noise(0.9), hi=260) * np.exp(-tt / 0.22) + np.sin(2 * np.pi * 52 * tt) * np.exp(-tt / 0.25) * 0.5
    add(t, boom, -21, rng.uniform(-0.4, 0.4))
    add(t + 0.12, band(grains(0.9, 140, 800, 4000, 0.002), hi=3500) * np.exp(-np.arange(int(0.9 * SR)) / SR / 0.35), -30, rng.uniform(-0.5, 0.5))
# 23: camera shutter
add(56.20, click(0.04, 2600, 0.15), -18, 0.0); add(56.255, click(0.05, 1900, 0.25), -20, 0.0)

mix *= 10 ** (10 / 20)
peak = np.abs(mix).max()
if peak > 10 ** (-1.5 / 20): mix *= 10 ** (-1.5 / 20) / peak
wavfile.write(sys.argv[1], SR, mix.astype(np.float32))
print("sfx ok, peak dBFS %.1f" % (20 * np.log10(np.abs(mix).max())))
