"""Synthesize the sound effects and the diegetic tape music, duck them under the voice and mix to build/mix.wav."""
import json, os, re, subprocess
import numpy as np
from scipy import signal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); B = f"{ROOT}/build"
SR = 48000
FX = json.load(open(f"{ROOT}/scenes.json")); T = json.load(open(f"{B}/timing.json"))
START = {int(k): v for k, v in T["scene_start"].items()}
F0 = {i: round(v * 30) / 30 for i, v in START.items()}            # scene starts on the video frame grid
RNG = np.random.default_rng(6)


def db(x): return 10 ** (x / 20)
def t_(n): return np.arange(n) / SR
def env(n, a, r): e = np.ones(n); k = int(a * SR); e[:k] = np.linspace(0, 1, k) if k else 1; e *= np.exp(-t_(n) / r) if r else 1; return e
def bp(x, lo, hi, o=2): return signal.sosfilt(signal.butter(o, [lo, hi], "bandpass", fs=SR, output="sos"), x)
def lp(x, f, o=2): return signal.sosfilt(signal.butter(o, f, "lowpass", fs=SR, output="sos"), x)
def hp(x, f, o=2): return signal.sosfilt(signal.butter(o, f, "highpass", fs=SR, output="sos"), x)
def norm(x, peak): return x / (np.abs(x).max() + 1e-9) * db(peak)
def noise(sec): return RNG.standard_normal(int(sec * SR))
def word(sid, w, end=False):
    x = next(x for x in T["words"] if x["scene"] == sid and re.sub(r"[^a-z]", "", x["raw"].lower()) == w)
    return x["e" if end else "s"]


def static(sec=0.6):                                            # walkie-talkie: band-limited hiss with crackle
    n = int(sec * SR); x = bp(noise(sec), 900, 3200, 3)
    crack = np.repeat(RNG.uniform(.35, 1, n // 480 + 1), 480)[:n]
    e = np.minimum(1, t_(n) / .004) * np.clip((sec - t_(n)) / .05, 0, 1)
    return norm(x * crack * e, -14)


def click():                                                    # push-to-talk release: short squelch, then a click
    sq = static(.22) * np.linspace(.4, 1, int(.22 * SR)); n = int(.012 * SR)
    c = bp(np.r_[1.0, np.zeros(n - 1)], 600, 2500) * np.exp(-t_(n) / .002)
    return np.r_[sq, norm(c, -10)]


def plink():                                                    # water drop: rising sine + soft bloop
    n = int(.35 * SR); t = t_(n)
    a = np.sin(2 * np.pi * np.cumsum(800 + 900 * np.minimum(t / .03, 1)) / SR) * np.exp(-t / .07)
    b = np.sin(2 * np.pi * np.cumsum(260 + 220 * np.minimum(t / .05, 1)) / SR) * np.exp(-t / .05)
    return norm((a + .7 * b) * np.minimum(1, t / .002), -12)


def creak():                                                    # window: slow stick-slip friction through wood resonances
    n = int(.75 * SR); t = t_(n); f = 55 + 25 * np.sin(2 * np.pi * 1.3 * t) + 15 * t
    pulses = (np.diff(np.floor(np.cumsum(f) / SR), prepend=0) > 0).astype(float) * RNG.uniform(.5, 1, n)
    x = bp(pulses, 350, 700, 2) + .6 * bp(pulses, 900, 1500, 2)
    return norm(lp(x, 1800) * np.clip(np.sin(np.pi * t / t[-1]), 0, 1) ** .7, -16)


def pop():                                                      # bottle cap: tick + small pop + fizz
    n = int(.5 * SR); t = t_(n)
    tick = bp(noise(.5), 2000, 5000) * np.exp(-t / .004)
    body = np.sin(2 * np.pi * 380 * t) * np.exp(-t / .025)
    fizz = hp(noise(.5), 3000) * np.exp(-t / .18) * .12 * np.minimum(1, t / .01)
    return norm(tick + .8 * body + fizz, -11)


def inhale():                                                   # short sharp breath in
    n = int(.32 * SR); t = t_(n)
    x = bp(noise(.32), 700, 3600, 2) * (t / t[-1]) ** 1.6 * np.clip((t[-1] - t) / .03, 0, 1)
    return norm(lp(x, 4000), -15)


def shutter():                                                  # mechanical camera: two soft clicks
    n = int(.12 * SR); t = t_(n); one = bp(noise(.12), 1500, 6000) * np.exp(-t / .003) + .6 * np.sin(2 * np.pi * 140 * t) * np.exp(-t / .012)
    x = np.zeros(int(.2 * SR)); x[:n] += one; x[int(.075 * SR):int(.075 * SR) + n] += .8 * one
    return norm(x, -12)


def hum(sec):                                                   # mains hum
    t = t_(int(sec * SR)); x = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((50, 1), (100, .6), (150, .3), (200, .15)))
    return norm(x * np.minimum(1, t / .05) * np.clip((sec - t) / .3, 0, 1), -21)


def buzz(sec, events):                                          # bulb buzz on each flicker
    t = t_(int(sec * SR)); x = np.zeros_like(t)
    for a, b in events:
        m = (t >= a) & (t < b + .06)
        x[m] += lp(signal.sawtooth(2 * np.pi * 100 * t[m]), 1600) * np.sin(np.pi * (t[m] - a) / (b + .06 - a))
    return norm(x, -17)


def growl(sec):                                                 # low, soft, never harsh
    t = t_(int(sec * SR)); fl = 1 + .35 * np.sin(2 * np.pi * 8.5 * t + 2 * np.sin(2 * np.pi * .7 * t))
    x = lp(noise(sec), 160, 4) * fl + .5 * np.sin(2 * np.pi * (52 + 3 * np.sin(2 * np.pi * 5 * t)) * t)
    return norm(lp(x, 380) * np.minimum(1, t / .5) * np.clip((sec - t) / .35, 0, 1), -12)


def slosh(sec=.7):                                              # soft water movement
    t = t_(int(sec * SR)); x = noise(sec); c = 500 + 300 * np.sin(2 * np.pi * 6 * t)
    y = np.zeros_like(x)
    for i in range(0, len(x), 960):
        y[i:i + 960] = bp(x[i:i + 960], c[i] * .6, c[i] * 1.6, 1)
    return norm(lp(y, 1200) * np.clip(np.sin(np.pi * t / sec), 0, 1) ** 1.5, -17)


def tape(sec, bpm):
    """1980s disco loop: synth bass in octaves, soft four-on-the-floor kick, offbeat hats, a quiet chord stab."""
    n = int(sec * SR); t = t_(n); beat = 60 / bpm; out = np.zeros(n)
    prog = [(45, [57, 60, 64]), (41, [57, 60, 65]), (43, [59, 62, 67]), (40, [55, 59, 64])]   # Am F G Em
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    k = int(.25 * SR); kt = t_(k); kick = np.sin(2 * np.pi * np.cumsum(50 + 70 * np.exp(-kt / .03)) / SR) * np.exp(-kt / .12)
    h = int(.05 * SR); hat = hp(noise(.05), 7000) * np.exp(-t_(h) / .012)
    e8 = int(beat / 2 * SR); bt = t_(e8)
    for i in range(int(sec / beat) + 1):
        s = int(i * beat * SR); bar = (i // 4) % 4; root, chord = prog[bar]
        if s + k < n: out[s:s + k] += .9 * kick
        o = s + int(beat / 2 * SR)
        if o + h < n: out[o:o + h] += .22 * hat
        for j in (0, 1):
            q = s + j * e8
            if q + e8 < n:
                f = hz(root + 12 * j); saw = signal.sawtooth(2 * np.pi * f * bt) * np.exp(-bt / .18)
                out[q:q + e8] += .45 * lp(saw, 700)
        if i % 2 == 1 and o + e8 < n:
            out[o:o + e8] += .08 * sum(signal.sawtooth(2 * np.pi * hz(m) * bt, .5) for m in chord) * np.exp(-bt / .1)
    wow = 1 + .002 * np.sin(2 * np.pi * .6 * t)                   # gentle tape wow
    out = np.interp(np.cumsum(wow) - wow[0], np.arange(n), out)
    return lp(np.tanh(1.4 * out), 6000)


def main():
    dur = T["duration"]; n = int(round(dur * SR))
    voice = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{B}/voice.wav", "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                                         capture_output=True, check=True).stdout, np.float32).astype(np.float64)[:n]
    voice = np.pad(voice, (0, n - len(voice)))
    e = np.sqrt(signal.sosfiltfilt(signal.butter(2, 8, fs=SR, output="sos"), voice ** 2).clip(0))  # speech envelope
    speech = (20 * np.log10(e + 1e-9) > 20 * np.log10(e.max()) - 30).astype(float)
    att, rel = np.exp(-1 / (.03 * SR)), np.exp(-1 / (.35 * SR)); g = np.zeros(n); y = 0.0
    for i, v in enumerate(speech[::48]):                           # smooth on a 1 ms grid
        y = att * y + (1 - att) * v if v > y else rel * y + (1 - rel) * v; g[i * 48:(i + 1) * 48] = y
    sfx, cues = np.zeros(n), []
    sid_of = lambda t: max(s for s in START if F0[s] <= t + 1e-6)
    def at(t, x): i = int(round(t * SR)); m = min(len(x), n - i); sfx[i:i + m] += x[:m]; cues.append(round(t, 3))
    gen = {"static": static, "plink": plink, "creak": creak, "pop": pop, "inhale": inhale, "shutter": shutter, "slosh": slosh}
    for k, sc in FX.items():
        if not k.isdigit(): continue
        sid = int(k); nxt = min([F0[s] for s in F0 if F0[s] > F0[sid]], default=dur)
        for name, when in sc.get("sfx", []):
            if isinstance(when, str):
                kind, w = when.split(":"); t = word(sid, w, kind == "word_end")
            else: t = F0[sid] + when
            if name == "click": x = click(); at(t - len(x) / SR, x); continue
            if name == "hum": at(t, hum(nxt - t + .4)); continue
            if name == "growl": at(t, growl(nxt - t + .2)); continue
            at(t, gen[name]())
        for f in sc.get("fx", []):
            if f["type"] == "bulbs" and f["mode"] == "flicker": at(F0[sid], buzz(nxt - F0[sid], f["events"]))
    m = FX["music"]; t0 = word(6, "ziyofatiga"); t1 = F0[m["muffle"]]; t2 = F0[m["cut"]]
    mus = tape(t2 - t0, m["bpm"]); tm = t_(len(mus)) + t0
    muff = lp(lp(mus, 450, 2), 450, 2) * db(4)
    w = np.clip((tm - t1) / .3, 0, 1)
    mus = (mus * (1 - w) + muff * w) * np.where(tm >= t1, db(-6), 1.0)
    mus *= np.minimum(1, (tm - t0) / .02) * np.clip((t2 - tm) / .008, 0, 1)
    rms = np.sqrt(np.mean(mus[: int((t1 - t0) * SR)] ** 2)); mus *= db(m["db"]) / rms
    music = np.zeros(n); i0 = int(round(t0 * SR)); music[i0:i0 + len(mus)] = mus[:n - i0]
    end_bor = word(25, "bor", True); sfx[int(round(end_bor * SR)):] = 0              # silence under 'obuna bo'ling'
    duck = 1 - .68 * g                                             # about -10 dB under speech
    bed = (sfx * db(-4) + music) * duck
    mix = voice + bed
    peak = np.abs(mix).max(); mix = mix / max(1, peak / db(-1))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", "pcm_s24le", f"{B}/mix.wav"],
                   input=mix.astype(np.float64).tobytes(), check=True)
    np.save(f"{B}/stems.npy", np.stack([voice, sfx * db(-4) * duck, music * duck]).astype(np.float32))
    json.dump({"sfx_cues": sorted(cues), "music": [t0, t1, t2], "click_end": end_bor}, open(f"{B}/audio_cues.json", "w"))
    print("cues", sorted(cues), "music", round(t0, 3), round(t1, 3), round(t2, 3), "click end", end_bor)


if __name__ == "__main__":
    main()
