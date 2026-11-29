# Audio: narration with the 3.6 s gap, synthesized lullaby through a walkie-talkie, synthesized sfx, mix.
import json, sys
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter

SR = 48000
rng = np.random.default_rng(4)

def db2a(d): return 10 ** (d / 20)
def sec(t): return int(round(t * SR))
def _sos(kind, f, order=4): return butter(order, f, btype=kind, fs=SR, output='sos')
def bp(x, lo, hi, order=4): return sosfilt(_sos('band', [lo, hi], order), x)
def lp(x, f, order=4): return sosfilt(_sos('low', f, order), x)
def hp(x, f, order=4): return sosfilt(_sos('high', f, order), x)
def rms(x): return float(np.sqrt(np.mean(x ** 2)) + 1e-12)
def unit(x): return x / rms(x)
def ramp_in(x, ms):
    n = min(len(x), int(ms * SR / 1000)); x[:n] *= 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n)); return x
def ramp_out(x, ms):
    n = min(len(x), int(ms * SR / 1000)); x[-n:] *= 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n)); return x
def slow_noise(n, f, seed):
    r = np.random.default_rng(seed); s = lp(r.standard_normal(n + SR), f, 2)[SR:]; return s / (np.abs(s).max() + 1e-9)

# ------------------------------------------------------------------ textures
def crackle_bed(dur, seed):
    """Walkie-talkie static: band-limited hiss with a soft granular crackle (no isolated pops)."""
    n = sec(dur); r = np.random.default_rng(seed)
    hiss = bp(r.standard_normal(n), 500, 3200) * (0.75 + 0.25 * slow_noise(n, 9, seed + 1))
    hiss = unit(hiss)
    grains = np.zeros(n)
    count = int(dur * 55)
    pos = r.integers(0, n - 300, count)
    for p in pos:
        L = int(r.uniform(0.6, 2.5) * SR / 1000)
        g = r.standard_normal(L) * np.exp(-np.linspace(0, 5, L)) * r.uniform(0.3, 1.0)
        grains[p:p + L] += g
    grains = bp(grains, 900, 3400, 2)
    grains = grains / (rms(grains) + 1e-9)
    grains = np.clip(grains, -3.5, 3.5)          # no grain stands out as a click
    y = 0.8 * hiss + 0.45 * grains
    y *= 1 + 0.25 * slow_noise(n, 4, seed + 2)   # swirl
    return unit(lp(y, 4200, 2))

def modal(modes, dur, noise_lp=2500, noise_amt=0.3, noise_dec=0.006, attack_ms=2.0, lowpass=4000, seed=0):
    n = sec(dur); t = np.arange(n) / SR; r = np.random.default_rng(seed); y = np.zeros(n)
    for f, d, a in modes:
        y += a * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28)) * np.exp(-t / d)
    nb = lp(r.standard_normal(n), noise_lp, 2) * np.exp(-t / noise_dec)
    y += noise_amt * nb / (np.abs(nb).max() + 1e-9) * np.abs(y).max()
    y = lp(y, lowpass, 2)
    ramp_in(y, attack_ms); ramp_out(y, 20)
    return y / (np.abs(y).max() + 1e-9)

def board_knock(seed):
    s = np.random.default_rng(seed).uniform(0.93, 1.07)
    return modal([(190 * s, .06, 1), (410 * s, .04, .6), (730 * s, .025, .35), (1180 * s, .015, .2)], 0.28, seed=seed, attack_ms=2.5)
def floor_thud(seed=11):
    return modal([(82, .13, 1), (138, .085, .6), (255, .05, .3), (520, .02, .1)], 0.45, noise_lp=600, noise_amt=0.5,
                 noise_dec=0.012, attack_ms=4, lowpass=1500, seed=seed)
def small_tick(seed):
    s = np.random.default_rng(seed).uniform(0.85, 1.2)
    return modal([(900 * s, .012, 1), (1500 * s, .008, .5), (2300 * s, .005, .25)], 0.08, attack_ms=1.8, lowpass=3000, seed=seed)
def wood_tok(seed=21):
    return modal([(520, .03, 1), (1150, .018, .45), (1900, .01, .2)], 0.16, attack_ms=2.2, lowpass=3500, seed=seed)
def glass_tick(seed=31):
    y = modal([(2100, .05, 1), (3350, .035, .45), (4700, .02, .15)], 0.2, noise_amt=0.1, attack_ms=2.5, lowpass=6000, seed=seed)
    t = np.arange(len(y)) / SR
    y += 0.25 * np.sin(2 * np.pi * 300 * t) * np.exp(-t / 0.01)
    return ramp_in(y, 2.5) / np.abs(y).max()

def crunch(seed=41, dur=0.24):
    n = sec(dur); r = np.random.default_rng(seed); y = np.zeros(n)
    for p in r.integers(0, n - 200, 120):
        L = int(r.uniform(0.4, 1.8) * SR / 1000)
        y[p:p + L] += r.standard_normal(L) * np.exp(-np.linspace(0, 4, L)) * r.uniform(0.2, 1)
    y = bp(y, 700, 4000, 2) * np.exp(-np.arange(n) / SR / 0.11)
    t = np.arange(n) / SR; y += 0.4 * np.abs(y).max() * np.sin(2 * np.pi * 150 * t) * np.exp(-t / 0.03)
    return ramp_in(ramp_out(y, 30), 3) / np.abs(y).max()
def chew(seed):
    n = sec(0.16); r = np.random.default_rng(seed)
    y = bp(r.standard_normal(n), 250, 1400, 2) * np.sin(np.linspace(0, np.pi, n)) ** 2
    g = np.zeros(n)
    for p in r.integers(0, n - 100, 12):
        L = int(0.001 * SR); g[p:p + L] += r.standard_normal(L) * 0.5
    y = y / np.abs(y).max() + lp(g, 1800, 2)
    return y / np.abs(y).max()

def resonant_sweep(noise, f0, f1, q, curve=1.0):
    """noise through a 2-pole resonator whose centre glides f0 -> f1"""
    n = len(noise); y = np.zeros(n); y1 = y2 = 0.0
    fc = f0 * (f1 / f0) ** (np.linspace(0, 1, n) ** curve)
    for i in range(n):
        w = 2 * np.pi * fc[i] / SR; rr = np.exp(-w / (2 * q))
        a1 = -2 * rr * np.cos(w); a2 = rr * rr
        v = (1 - rr) * noise[i] - a1 * y1 - a2 * y2
        y[i] = v; y2 = y1; y1 = v
    return y
def paper_whoosh(seed=51, dur=0.5):
    r = np.random.default_rng(seed); n = sec(dur)
    y = resonant_sweep(r.standard_normal(n), 450, 2200, 1.6, 0.8)
    env = np.interp(np.arange(n), [0, sec(0.18), sec(0.26), n - 1], [0, 1, 0.8, 0]) ** 1.5
    y = hp(y, 250, 2) * env
    return y / np.abs(y).max()
def globe_spin(seed=61, dur=1.15):
    r = np.random.default_rng(seed); n = sec(dur); t = np.arange(n) / SR
    rate = np.linspace(7, 2.5, n); ph = np.cumsum(2 * np.pi * rate / SR)
    y = bp(r.standard_normal(n), 400, 1600, 2) * (0.55 + 0.45 * np.sin(ph))
    env = np.minimum(1, t / 0.08) * np.exp(-t / 0.55)
    return ramp_out(y * env, 60) / np.abs(y * env).max()
def wind(dur, seed=71):
    r = np.random.default_rng(seed); n = sec(dur)
    base = lp(r.standard_normal(n), 1100, 2)
    whistle = resonant_sweep(r.standard_normal(n), 380, 820, 7, 1.0)
    whistle = whistle * (0.5 + 0.5 * slow_noise(n, 0.6, seed + 3))
    y = unit(base) * (0.7 + 0.3 * slow_noise(n, 0.4, seed + 4)) + 0.35 * unit(whistle)
    return unit(hp(y, 120, 2))
def low_hum(dur, seed=81):
    n = sec(dur); t = np.arange(n) / SR; r = np.random.default_rng(seed)
    y = np.zeros(n)
    for f, a in [(55, 1), (55.45, .8), (110, .7), (110.8, .5), (165, .4), (220.4, .28), (330, .12)]:
        y += a * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28))
    y *= 1 + 0.15 * np.sin(2 * np.pi * 0.3 * t)
    y += 0.25 * unit(lp(r.standard_normal(n), 180, 2)) * rms(y)
    return unit(y)
def room_tone(dur, seed=91):
    r = np.random.default_rng(seed); n = sec(dur)
    return unit(hp(lp(np.cumsum(r.standard_normal(n)) * 0.02 + r.standard_normal(n) * 0.2, 400, 2), 40, 2))
def radio_click(seed=101):
    """«chiq»: press-to-talk click + a 35 ms squelch tail. The only click in the video."""
    r = np.random.default_rng(seed); n = sec(0.06); t = np.arange(n) / SR
    imp = np.zeros(n); imp[0:int(0.0004 * SR)] = 1.0
    click = bp(imp, 1400, 4500, 2); click = click / np.abs(click).max() * np.exp(-t / 0.004)
    sq = bp(r.standard_normal(n), 600, 3000, 2) * np.exp(-t / 0.012) * np.minimum(1, t / 0.002)
    thump = np.sin(2 * np.pi * 210 * t) * np.exp(-t / 0.008)
    y = click + 0.45 * sq / np.abs(sq).max() + 0.3 * thump
    y = lp(y, 5000, 2); ramp_out(y, 10)
    return y / np.abs(y).max()

# ------------------------------------------------------------------ lullaby (synthesized child humming)
BEAT = 0.62
MELODY = [  # (midi, beats); None = breath. Original wordless minor-key lullaby.
    (69, 1), (74, 1), (72, .5), (69, .5), (70, 1.5), (69, 1.5), (None, .45),
    (67, 1), (69, .5), (67, .5), (65, 1), (64, 1), (65, .5), (64, .5), (62, 2.3),
]
def hum(seed=7):
    r = np.random.default_rng(seed)
    tot = sum(b for _, b in MELODY) * BEAT + 0.3
    n = sec(tot); t = np.arange(n) / SR
    midi = np.zeros(n); gate = np.zeros(n); onset_age = np.zeros(n)
    pos = 0; last = 69; phrase_starts = []
    for k, (m, b) in enumerate(MELODY):
        L = sec(b * BEAT)
        if m is None:
            midi[pos:pos + L] = last; gate[pos:pos + L] = 0
        else:
            if k == 0 or MELODY[k - 1][0] is None: phrase_starts.append(pos)
            midi[pos:pos + L] = m; gate[pos:pos + L] = 1; last = m
            onset_age[pos:pos + L] = np.arange(L) / SR
        pos += L
    midi[pos:] = last
    # legato glide (one-pole, tau 45 ms) + scoop into each phrase
    a = np.exp(-1 / (0.045 * SR)); sm = lfilter([1 - a], [1, -a], midi - midi[0]) + midi[0]
    for p in phrase_starts:
        L = sec(0.09); sm[p:p + L] -= 0.6 * (1 - np.linspace(0, 1, L)) ** 2
    vib_depth = 0.22 * np.clip((onset_age - 0.25) / 0.3, 0, 1)
    vib = vib_depth * np.sin(2 * np.pi * (5.3 + 0.2 * slow_noise(n, 0.5, seed)) * t)
    drift = 0.06 * slow_noise(n, 0.7, seed + 1) + 0.015 * slow_noise(n, 25, seed + 2)
    f0 = 440 * 2 ** ((sm + vib + drift - 69) / 12)
    ph = np.cumsum(2 * np.pi * f0 / SR)
    def H(f):  # closed-mouth nasal murmur
        base = 1 / np.sqrt(1 + (f / 700) ** 4)
        res = 0.16 * np.exp(-((f - 2300) / 350) ** 2) + 0.09 * np.exp(-((f - 3100) / 420) ** 2)
        anti = 1 - 0.6 * np.exp(-((f - 1100) / 260) ** 2)
        return (base + res) * anti
    y = np.zeros(n)
    for k in range(1, 18):
        y += k ** -1.1 * H(k * f0) * np.sin(k * ph)
    # amplitude: soft attack, slight dip at note changes, release into breaths, phrase arc
    g = lfilter([1 - np.exp(-1 / (0.07 * SR))], [1, -np.exp(-1 / (0.07 * SR))], gate)
    dip = 1 - 0.25 * np.exp(-onset_age / 0.05) * gate
    arc = np.ones(n)
    for p in phrase_starts:
        L = min(n - p, sec(4.4)); x = np.linspace(0, 1, L); arc[p:p + L] = 0.8 + 0.35 * np.sin(np.pi * x ** 0.8)
    shimmer = 1 + 0.04 * slow_noise(n, 18, seed + 3)
    env = g * dip * arc * shimmer
    breath = bp(r.standard_normal(n), 1500, 4200, 2); breath = 0.035 * breath / rms(breath) * rms(y)
    out = (y + breath) * env
    ramp_out(out, 200)
    return out / np.abs(out).max()

def walkie(x, seed=8):
    """Band-pass ~300-3000 Hz, light drive, flutter and a little crackle."""
    y = bp(x, 300, 3000, 4)
    y = y / np.abs(y).max()
    y = np.tanh(1.8 * y) / np.tanh(1.8)
    y *= 1 + 0.07 * slow_noise(len(y), 11, seed)
    c = crackle_bed(len(y) / SR, seed + 50)
    y = unit(y) + db2a(-17) * c
    return bp(y, 290, 3200, 2)

# ------------------------------------------------------------------ automation helpers
def env_points(n, pts):
    """pts: [(t, dB or None)] -> linear gain array, interpolated in dB, None = silence"""
    ts = np.array([p[0] for p in pts]); ds = np.array([-90 if p[1] is None else p[1] for p in pts], float)
    g = db2a(np.interp(np.arange(n) / SR, ts, ds)); g[g < db2a(-85)] = 0; return g

def main(tl_json, narr_wav, out_wav, out_env):
    tl = json.load(open(tl_json)); ev = tl['events']; sc = {s['id']: s for s in tl['scenes']}
    x, sr = sf.read(narr_wav); assert sr == SR
    cut = sec(ev['cut']); gap = sec(3.6)
    head = x[:cut].copy(); head[-sec(0.008):] *= np.linspace(1, 0, sec(0.008))   # no step at the cut
    voice = np.concatenate([head, np.zeros(gap), x[cut:]])
    N = len(voice); T = N / SR
    # voice reference level & ducking
    h = sec(0.01); m = N // h
    vdb = 20 * np.log10(np.sqrt((voice[:m * h].reshape(m, h) ** 2).mean(1)) + 1e-9)
    active = (vdb > vdb.max() - 32).astype(float)
    act = np.repeat(active, h); act = np.concatenate([act, np.zeros(N - len(act))])
    Vref = rms(voice[act.astype(bool)])
    att, rel = np.exp(-1 / (0.02 * SR)), np.exp(-1 / (0.3 * SR))
    sm = np.zeros(N); v = 0.0
    for i in range(0, N, 48):   # 1 ms control rate
        tgt = act[i]; c = att if tgt > v else rel
        v = tgt + (v - tgt) * c ** 48; sm[i:i + 48] = v
    duck = 1 - (1 - db2a(-6)) * sm
    L = lambda d: Vref * db2a(d)

    sfx = np.zeros(N)
    def put(sig, t, level_db, start_at_peak=False):
        w = sec(0.05); pk = max(rms(sig[k:k + w]) for k in range(0, max(1, len(sig) - w), sec(0.01)))
        g = L(level_db) / (pk + 1e-12)            # level = loudest 50 ms of the event
        i = sec(t)
        if start_at_peak: i -= int(np.argmax(np.abs(sig)))
        i = max(i, 0); e = min(N, i + len(sig)); sfx[i:e] += sig[:e - i] * g
        return i

    # 1a hook: board knocking on the low table
    knocks = [0.10, 0.46, 0.80, 1.18, 1.58]
    for k, t in enumerate(knocks): put(board_knock(200 + k), t, -13 + (0, -2, 1, -3, -1)[k])
    put(floor_thud(), 3.22, -11)                                   # 1b board hits the floor
    for k, t in enumerate(np.cumsum([3.63, .07, .11, .06, .14, .09, .16])):
        put(small_tick(300 + k), t, -18 - 1.2 * k)                 # 1c figures clatter (muffled)
    put(crunch(), sc['2b']['start'] + 0.05, -13)                   # 2b waffle crunch
    for k, t in enumerate([10.32, 10.78, 11.24, 11.72]): put(chew(400 + k), t, -19)   # 2d chewing
    put(glass_tick(), ev['sardorga'], -17)                         # 3b finger on glass
    put(wood_tok(), ev['qoydi_5c'], -13)                           # 5c figure placed
    put(globe_spin(), sc['6b']['start'] + 0.05, -18)               # 6b globe
    put(paper_whoosh(), ev['jonating'], -14)                       # 11c plane flies off
    click_bus = np.zeros(N); ci = sec(ev['davomi']); ck = radio_click()
    click_bus[ci:ci + len(ck)] = ck[:N - ci] * L(-9) / rms(ck)   # 11d «chiq» at onset of «Davomi», not ducked

    # beds
    beds = np.zeros(N)
    hum5 = low_hum(sc['6a']['end'] - sc['5a']['start'] + 0.5)
    i = sec(sc['5a']['start']); beds[i:i + len(hum5)] += hum5[:N - i] * env_points(len(hum5), [
        (0, None), (0.45, -22), (sc['5d']['start'] - sc['5a']['start'], -22), (sc['5d']['start'] - sc['5a']['start'] + 0.8, -19),
        (sc['6a']['start'] - sc['5a']['start'], -20), (sc['6a']['start'] - sc['5a']['start'] + 1.6, None), (99, None)]) * Vref
    wd = wind(sc['11b']['end'] - sc['11b']['start'] + 0.9)
    i = sec(sc['11b']['start']); beds[i:i + len(wd)] += wd * env_points(len(wd), [(0, None), (0.5, -24), (1.7, -24), (len(wd) / SR, None)]) * Vref
    rt = room_tone(T - sc['11a']['start'])
    i = sec(sc['11a']['start']); beds[i:] += rt[:N - i] * env_points(len(rt), [(0, None), (0.4, -40), (99, -40)]) * Vref

    # radio crackle: opening, 7a-10; stops abruptly at the end of «Sardor» (2 ms anti-pop ramp only)
    cr = crackle_bed(T, 5) * Vref
    stop = ev['sardor_shout_end']
    g = env_points(N, [(0, -15), (0.9, -16), (1.9, None), (sc['7a']['start'], None), (sc['7a']['start'] + 0.4, -34),
                       (sc['7b']['start'], -27), (ev['cut'] - 0.05, -13), (ev['cut'], -12), (ev['cut'] + 0.6, -19),
                       (sc['9a']['start'], -20), (sc['9a']['start'] + 0.3, -24), (sc['10']['start'], -23),
                       (ev['sardor_shout_start'], -20), (stop, -20), (stop + 1e-4, None), (T, None)])
    g[:sec(0.003)] *= np.linspace(0, 1, sec(0.003))          # starts at 0.0 s
    s0 = sec(stop); g[s0 - sec(0.002):s0] *= np.linspace(1, 0, sec(0.002)); g[s0:] = 0
    crackle = cr * g

    # lullaby: starts at the gap, full in 8a-8b, -24 dB under the voice in 9a, gone by the end of 9b
    raw = hum()
    lul = walkie(raw)
    i = sec(ev['cut']); lul = lul[:N - i]
    t9a, t9b, t10 = sc['9a']['start'], sc['9b']['start'], sc['9b']['end']
    lg = env_points(len(lul), [(0, -20), (0.12, -4), (t9a - ev['cut'] - 0.25, -4), (t9a - ev['cut'], -28),
                               (t9b - ev['cut'], -28), (t10 - ev['cut'] - 0.35, -42), (t10 - ev['cut'] - 0.05, None), (99, None)])
    lull = np.zeros(N); lull[i:i + len(lul)] = lul * lg * Vref
    # lullaby envelope for the radio-light pulse (per video frame)
    fps = 30; nf = int(round(T * fps)); hh = SR // fps
    rawp = np.zeros(N); rawp[i:i + len(raw)] = raw[:N - i]
    lenv = np.array([rms(rawp[k * hh:(k + 1) * hh]) for k in range(nf)])
    lenv = lenv / (lenv.max() + 1e-9)

    mix = voice + (sfx + crackle) * duck + beds * duck + lull + click_bus
    st = np.stack([mix, mix], 1)
    sf.write(out_wav, st.astype(np.float32), SR, subtype='FLOAT')
    stems = {"voice": voice, "sfx": sfx * duck, "click": click_bus, "crackle": crackle * duck, "beds": beds, "lullaby": lull}
    for k, s in stems.items(): sf.write(out_wav.replace('.wav', f'_{k}.wav'), s.astype(np.float32), SR, subtype='FLOAT')
    crk = np.array([rms(crackle[k * hh:(k + 1) * hh]) for k in range(nf)]); crk = crk / (crk.max() + 1e-9)
    json.dump({"lullaby_env": [round(float(v), 4) for v in lenv], "crackle_env": [round(float(v), 4) for v in crk],
               "knocks": knocks, "Vref": Vref, "samples": N}, open(out_env, 'w'))
    print("duration", T, "Vref dB", 20 * np.log10(Vref), "peak", np.abs(mix).max())

if __name__ == "__main__": main(*sys.argv[1:5])
