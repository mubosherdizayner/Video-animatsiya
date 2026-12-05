# Synthesised SFX + walkie-talkie voice filter + ducked mix -> mix.wav (48 kHz stereo)
import sys, wave, numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
import video as V

SR = 48000
R = np.random.RandomState(7)
def T(k, u=0.0): return V.START[k] / V.FPS + (V.wt(k, u) if isinstance(u, str) else u)
def filt(x, kind, f, order=2): return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)
def n_(d): return int(d * SR)
def t_(d): return np.arange(n_(d)) / SR
def env(d, a, dec): t = t_(d); return np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(0, t - a) / dec)
def norm(x): return x / (np.abs(x).max() + 1e-9)
def sweep(f0, f1, d): t = t_(d); return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR)
def noise(d): return R.randn(n_(d))
def add(*xs):
    out = np.zeros(max(len(x) for x in xs))
    for x in xs: out[:len(x)] += x
    return out

def thud(f0, f1, d, click=.25): return norm(sweep(f0, f1, d) * env(d, .003, d / 4) + click * filt(noise(d), "lowpass", 900) * env(d, .001, .015))
def static(d, lvl=1.0):
    x = filt(noise(d), "bandpass", [700, 3800]); g = (R.rand(n_(d) // 480 + 1) > .45).repeat(480)[:n_(d)]
    crack = filt((R.rand(n_(d)) > .9985) * R.randn(n_(d)) * 6, "bandpass", [600, 3000])
    return norm(x * (.35 + .65 * filt(g.astype(float), "lowpass", 60)) + crack) * lvl
def growl(d, f=62):
    t = t_(d); am = .6 + .4 * np.sin(2 * np.pi * 27 * t + 3 * np.sin(2 * np.pi * 3 * t))
    x = filt(noise(d), "lowpass", 380, 4) * am * 3 + .6 * np.sin(2 * np.pi * (f + 6 * np.sin(2 * np.pi * 4 * t)) * t) * am
    return norm(x) * np.sin(np.pi * np.clip(t / d, 0, 1)) ** .8
def roar(d):
    t = t_(d); src = noise(d) * (.7 + .3 * np.sin(2 * np.pi * 31 * t))
    x = sum(g * filt(src, "bandpass", [f * .8, f * 1.25]) for f, g in ((260, 1), (650, .7), (1150, .35)))
    return norm(x + .5 * np.sin(2 * np.pi * (52 + 5 * np.sin(2 * np.pi * 5 * t)) * t))
def heartbeat(): return norm(np.concatenate([thud(70, 42, .14, .05), np.zeros(n_(.11)), .7 * thud(80, 46, .12, .05)]))
def crunch(d=.22):
    g = (R.rand(n_(d)) > .985) * R.randn(n_(d)); x = filt(g, "bandpass", [900, 4200]) + .3 * filt(noise(d), "bandpass", [400, 2000])
    return norm(x * env(d, .02, d / 3))
def cough():
    out = np.zeros(n_(.6))
    for k, (s, a) in enumerate(((0, 1), (.22, .7))):
        d = .17; b = filt(noise(d), "bandpass", [300, 2200]) * env(d, .008, .05) + .4 * np.sin(2 * np.pi * 170 * t_(d)) * env(d, .005, .04)
        out[n_(s):n_(s) + len(b)] += a * norm(b)
    return norm(out)
def breath(d=.75): t = t_(d); return norm(filt(noise(d), "bandpass", [500, 2600]) * np.sin(np.pi * t / d) ** 2)
def bells(d=1.6):
    out = np.zeros(n_(d)); t = t_(d)
    for f, s in ((1046.5, 0), (1318.5, .12), (1568, .24), (2093, .36)):
        x = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t / (.5 / m)) for m, a in ((1, 1), (2.76, .25), (5.4, .06)))
        out[n_(s):] += x[:len(out) - n_(s)] * np.minimum(1, t[:len(out) - n_(s)] / .004)
    for s in np.arange(0, .9, .075):
        j = filt(noise(.06), "bandpass", [2200, 3600]) * env(.06, .002, .015); out[n_(s):n_(s) + len(j)] += .25 * j
    return norm(out)
def drone(d):
    t = t_(d); x = np.sin(2 * np.pi * 55 * t) + .6 * np.sin(2 * np.pi * 82.7 * t) + .3 * np.sin(2 * np.pi * 110.4 * t) + .5 * filt(noise(d), "bandpass", [120, 400])
    return norm(x) * np.minimum(1, t / .6) * np.minimum(1, (d - t) / .8)
def wind(d):
    t = t_(d); x = noise(d); a = filt(x, "bandpass", [250, 700]) * (.6 + .4 * np.sin(2 * np.pi * .4 * t)) + .5 * filt(x, "bandpass", [700, 1400]) * (.5 + .5 * np.sin(2 * np.pi * .27 * t + 1))
    return norm(a) * np.minimum(1, t / .5) * np.minimum(1, (d - t) / .5)
def hum(k, d):
    t = t_(d); x = sum(a * np.sin(2 * np.pi * 100 * m * t) for m, a in ((1, 1), (2, .5), (3, .3), (4, .15))) + .15 * filt(noise(d), "bandpass", [80, 300])
    fx = V.FX[k]; f = V.flicker(k, **fx["flick"]) if "flick" in fx else (lambda u: 1.0)
    g = np.array([f(i / V.FPS) for i in range(int(d * V.FPS) + 2)]); g = np.interp(t, np.arange(len(g)) / V.FPS, g) ** 2
    return norm(x) * filt(g, "lowpass", 40)

def snap(): return norm(add(sweep(1400, 220, .045) * env(.045, .001, .02), .6 * thud(160, 90, .12, .4)))
def stone(): return norm(add(thud(140, 70, .18, .3), .5 * filt(noise(.05), "bandpass", [800, 2800]) * env(.05, .001, .012)))
def root(): return norm(add(.6 * filt(noise(.04), "bandpass", [900, 3500]) * env(.04, .001, .01), filt(noise(.3), "bandpass", [300, 520]) * env(.3, .002, .06), .5 * thud(110, 60, .2)))
def click(): return norm(add(filt(noise(.02), "bandpass", [1200, 3200]) * env(.02, .0005, .004), .7 * thud(220, 120, .03, .2)))
def door():
    rat = filt(noise(.7), "bandpass", [250, 1300]) * (.5 + .5 * np.sin(2 * np.pi * 17 * t_(.7))) * env(.7, .002, .15)
    return norm(thud(75, 38, .7, .5) + .5 * rat + .4 * filt(noise(.9), "lowpass", 200)[:n_(.7)] * env(.7, .01, .4))

def build():
    dur = V.NF / V.FPS; N = n_(dur); bus = np.zeros(N); loud = np.zeros(N)
    def put(t, x, db, buf=None):
        i = int(round(t * SR)); x = x[:max(0, N - i)]; (bus if buf is None else buf)[i:i + len(x)] += x * 10 ** (db / 20)
    put(0, static(.55), -19)
    for k in (1, 2): put(T(k), hum(k, V.dur(k)), -31)
    put(T(1, .35), growl(1.0), -21); put(T(2, .1), growl(1.3, 55), -17)
    put(T(3), door(), -15)
    for j in range(7): put(T(4) + .05 + j * .15, thud(120 - 6 * j, 60, .12, .5) + .3 * crunch(.12)[:n_(.12)], -21 + j * .6)
    t5 = t_(1.4); put(T(5), norm(np.sin(2 * np.pi * np.cumsum(50 + 30 * t5 / 1.4) / SR) + .3 * filt(noise(1.4), "bandpass", [100, 600])) * (t5 / 1.4) ** 1.5 * np.minimum(1, (1.4 - t5) / .1), -17)
    put(T(5), hum(5, V.dur(5)), -30)
    for h in V.FX[6]["shake"]["hits"]: put(T(6, h) - .02, thud(70, 38, .45, .6) + .35 * filt(noise(.45), "bandpass", [500, 2200]) * env(.45, .005, .07), -14)
    put(T(9, .03), thud(55, 30, .6, .3), -14); put(T(9, .55), growl(.9, 58), -19)
    put(T(10, "otdi"), snap(), -18); put(T(11), stone(), -16)
    hb_end = next(w for w in V.WORDS if w["scene"] == 14 and w["text"].startswith("Mubosher"))["end"]
    t = T(12)
    while t < hb_end - .2: put(t, heartbeat(), -16); t += .82
    rr = roar(3.4); fl = n_(V.dur(15) + V.FX[16]["peak"]); g = np.ones(len(rr))
    g[:n_(1.4)] = np.linspace(.05, .8, n_(1.4)) ** 1.6; g[n_(1.4):fl] = np.linspace(.8, 1, fl - n_(1.4)); g[fl:fl + n_(.04)] = np.linspace(1, 0, n_(.04)); g[fl + n_(.04):] = 0
    put(T(15), rr * g, -8, loud)
    rs = t_(1.45); put(T(15) - .05, norm(filt(noise(1.45), "bandpass", [150, 1800]) * (rs / 1.45) ** 2.5), -13, loud)
    put(T(16), thud(48, 26, 1.1, .6), -9, loud); put(T(16, V.FX[16]["peak"]) - .02, thud(60, 30, .3, .5), -10, loud)
    i0 = int((T(16, V.FX[16]["peak"]) + .25) * SR); loud[i0:i0 + n_(.05)] *= np.linspace(1, 0, n_(.05)); loud[i0 + n_(.05):int(T(17) * SR)] = 0
    put(T(19), drone(V.dur(19) + 1.0), -21)
    put(T(20, "topishdi"), root(), -17)
    put(T(22, .02), cough(), -21)
    oyi = next(w for w in V.WORDS if w["scene"] == 22 and "Oyi" in w["text"]); put(oyi["end"] + .02, breath(.6), -22)
    put(T(23), bells(), -19); put(T(24, .02), cough(), -20)
    put(T(25), thud(48, 30, 1.4, .8) + .4 * filt(noise(1.4), "lowpass", 160) * env(1.4, .01, .5), -13)
    for k, ts in ((26, (.3, .9, 1.5, 2.1)), (28, (.1, .55))):
        for s in ts: put(T(k, s), crunch(), -22)
    put(T(29), wind(V.dur(29) + .3), -22)
    put(T(30) - .05, static(V.dur(30) + .05, 1.0) * .5, -24); put(T(30) - .06, click(), -20)
    put(T(31, "Davomi"), click(), -16)
    L = 10 ** (-8.2 / 20); loud = L * np.tanh(loud / L)  # roar + booms never pass -8 dB
    return bus, loud

def main(voice_f32, out_wav):
    v = np.fromfile(voice_f32, np.float32).astype(np.float64); v *= .89 / np.abs(v).max()
    a, b = int(T(30) * SR), int(T(31) * SR)
    seg = v[a:b]; w = sosfiltfilt(butter(4, [320, 3200], "bandpass", fs=SR, output="sos"), seg); w = np.tanh(w * 3) / 3
    w *= np.sqrt((seg ** 2).mean() / ((w ** 2).mean() + 1e-12)) * 1.05; fd = np.minimum(1, np.minimum(np.arange(len(w)), len(w) - 1 - np.arange(len(w))) / n_(.01))
    v[a:b] = w * fd + seg * (1 - fd)
    bus, loud = build(); bus = bus[:len(v)]; loud = loud[:len(v)]
    e = filt(np.abs(v), "lowpass", 8); duck = 1 - .5 * np.clip(e / (e.max() * .08), 0, 1)
    mix = v + bus * duck + loud
    pk = np.abs(mix).max(); mix *= min(1, .97 / pk)
    st = (np.clip(np.stack([mix, mix], 1), -1, 1) * 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as f: f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(st.tobytes())
    vr = np.sqrt((v[np.abs(v) > .02] ** 2).mean()); sr = np.sqrt(((bus * duck)[np.abs(bus) > 1e-4] ** 2).mean())
    print(f"len {len(mix) / SR:.4f}s  peak {pk:.3f}  voice rms {20 * np.log10(vr):.1f} dB  sfx rms {20 * np.log10(sr):.1f} dB")

if __name__ == "__main__": main(*sys.argv[1:3])
