"""All sound effects synthesized in code (no downloads) + mix with the processed voice."""
import json, sys, os, subprocess
import numpy as np
from scipy import signal
SR = 48000
rng = np.random.default_rng(7)
bdir = sys.argv[1]
tl = json.load(open(os.path.join(bdir, "timeline.json")))
DUR = tl["duration"]; N = int(round(DUR * SR))
def db(x): return 10 ** (x / 20)
# gentle voice compression (keeps the narration dense and clearly on top)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", os.path.join(bdir, "voice_proc.f32"),
                "-af", "acompressor=threshold=-24dB:ratio=3:attack=4:release=120:makeup=2", "-f", "f32le", os.path.join(bdir, "voice_comp.f32")], check=True)
voice = np.fromfile(os.path.join(bdir, "voice_comp.f32"), dtype=np.float32)[:N].astype(np.float64)
voice = voice / np.abs(voice).max() * db(-3)
voice = np.pad(voice, (0, N - len(voice)))
sc = {s["id"]: s for s in tl["scenes"]}; ev = tl["events"]

def db(x): return 10 ** (x / 20)
def bp(x, lo, hi, order=4): return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x)
def lp(x, f, order=4): return signal.sosfilt(signal.butter(order, f, "lowpass", fs=SR, output="sos"), x)
def hp(x, f, order=4): return signal.sosfilt(signal.butter(order, f, "highpass", fs=SR, output="sos"), x)
def noise(n): return rng.standard_normal(n).astype(np.float64)
def env_ad(n, a, d, shape=4.0):
    t = np.arange(n) / SR; e = np.minimum(t / max(a, 1e-4), 1.0) * np.exp(-np.maximum(t - a, 0) * shape / max(d, 1e-4)); return e
def norm_peak(x, p=1.0): m = np.abs(x).max(); return x * (p / m) if m > 0 else x
def reverb(x, t60=0.8, mix=0.35, seed=3):
    r = np.random.default_rng(seed); n = int(t60 * SR); ir = r.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir = lp(ir, 5000, 2); wet = signal.fftconvolve(x, ir)[:len(x)]; wet = wet / (np.abs(wet).max() + 1e-9) * np.abs(x).max()
    return (1 - mix) * x + mix * wet

L = np.zeros(N); R = np.zeros(N)          # spot effects (stereo)
BED = np.zeros(N)                          # continuous beds (mono, widened later)
def place(sig, t, gain_db, pan=0.0):
    i = int(round(t * SR)); sig = np.asarray(sig) * db(gain_db)
    if i >= N: return
    sig = sig[:N - i]; gl = np.sqrt(0.5 * (1 - pan)); gr = np.sqrt(0.5 * (1 + pan))
    L[i:i + len(sig)] += sig * gl * 1.414; R[i:i + len(sig)] += sig * gr * 1.414

# ---------- rain loop (scenes 1-9, fades out during scene 9) ----------
t0, t1 = 0.0, sc[9]["end"]; n = int(t1 * SR)
def rain_layer(n, seed):
    r = np.random.default_rng(seed); x = r.standard_normal(n)
    x = hp(lp(x, 6500, 2), 350, 2)
    # sparse droplet ticks
    d = np.zeros(n); k = r.integers(0, n, int(n / SR * 90)); d[k] = r.uniform(0.3, 1.0, len(k))
    d = bp(d, 1800, 6000, 2) * 6
    x = x + d
    am = 1 + 0.12 * signal.sosfilt(signal.butter(2, 1.5, "lowpass", fs=SR, output="sos"), r.standard_normal(n)) * 20
    return x * np.clip(am, 0.6, 1.4)
rl, rr = rain_layer(n, 11), rain_layer(n, 12)
rain_env = np.ones(n)
fs0 = int(sc[9]["start"] * SR); rain_env[fs0:] = np.cos(np.linspace(0, np.pi / 2, n - fs0)) ** 1.5
rain_env[:int(0.02 * SR)] = np.linspace(0.6, 1, int(0.02 * SR))      # present from frame 0
rl *= rain_env; rr *= rain_env
rain_gain = db(-37) / (np.sqrt(np.mean(rl[:int(5 * SR)] ** 2)) + 1e-9)
RAIN_L = np.zeros(N); RAIN_R = np.zeros(N); RAIN_L[:n] = rl * rain_gain; RAIN_R[:n] = rr * rain_gain

# ---------- bulb hum (scenes 10-16 and 22-23, stops at Davomi) ----------
def hum(n):
    t = np.arange(n) / SR
    x = (np.sin(2 * np.pi * 100 * t) + 0.45 * np.sin(2 * np.pi * 200 * t + 1) + 0.2 * np.sin(2 * np.pi * 300 * t + 2) + 0.08 * np.sin(2 * np.pi * 50 * t))
    buzz = bp(noise(n), 900, 2400, 2) * 0.05 * (0.5 + 0.5 * np.sin(2 * np.pi * 100 * t) ** 8)
    return x + buzz
HUM = np.zeros(N)
for a_, b_ in [(sc[10]["start"], sc[17]["start"]), (sc[22]["start"], ev["davomi"])]:
    i0, i1 = int(a_ * SR), int(b_ * SR); h = hum(i1 - i0)
    f = int(0.25 * SR); h[:f] *= np.linspace(0, 1, f); h[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))
    HUM[i0:i1] = h
HUM *= db(-47) / np.sqrt(np.mean(HUM[HUM != 0] ** 2))

# ---------- spot effects ----------
# walkie-talkie crackle at 0.0
n = int(0.42 * SR); x = bp(noise(n), 700, 3200, 4)
gr = (rng.random(n // 240 + 1) < 0.45).repeat(240)[:n] * rng.uniform(0.4, 1, n // 240 + 1).repeat(240)[:n]
x = x * (0.35 + 0.65 * gr) * env_ad(n, 0.006, 0.42, 3.0)
place(lp(norm_peak(x), 3500, 2), 0.0, -24, -0.1)
# bicycle chain / freewheel ticking (scene 1)
tick = bp(noise(int(0.012 * SR)), 2500, 7000, 2) * env_ad(int(0.012 * SR), 0.0005, 0.012, 6)
t = 0.05
while t < sc[1]["end"] - 0.1:
    place(tick, t, -36 + rng.uniform(-3, 2), rng.uniform(-0.4, 0.4)); t += 1 / 9.5 + rng.uniform(-0.012, 0.012)
# distant dog bark (scene 4): two soft barks
def bark(seed):
    r = np.random.default_rng(seed); n = int(0.2 * SR); tt = np.arange(n) / SR
    f0 = 480 * np.exp(-tt * 3.2) + 260; ph = 2 * np.pi * np.cumsum(f0) / SR
    src = sum(np.sin(k * ph) / k ** 0.8 for k in range(1, 14)) + 0.4 * r.standard_normal(n)
    y = bp(src, 500, 1100, 2) + 0.6 * bp(src, 1300, 2200, 2)
    return y * env_ad(n, 0.012, 0.19, 5)
b = np.concatenate([bark(1), np.zeros(int(0.13 * SR)), bark(2) * 0.8])
b = reverb(lp(b, 1700, 4), 0.9, 0.55)
place(b, next(w["t_end"] for w in tl["words"] if w["text"] == "bo'lmadi."), -29, -0.55)
# deep soft thunder rumble at scene 5 start (no crack)
n = int(3.0 * SR); x = np.cumsum(noise(n)); x = hp(x - np.mean(x), 25, 2); x = lp(x, 160, 4)
tt = np.arange(n) / SR
e = (np.minimum(tt / 0.25, 1) * np.exp(-tt / 0.9)) * (1 + 0.5 * np.sin(2 * np.pi * 0.9 * tt) ** 2)
place(norm_peak(x * e), sc[5]["start"], -13, 0.0)
# bicycle falling on wet ground at scene 6 start
def clank(f, n, d):
    tt = np.arange(n) / SR; return sum(np.sin(2 * np.pi * f * m * tt + rng.uniform(0, 6)) * np.exp(-tt * (6 + 4 * m) / d) / m for m in (1, 1.47, 2.09, 2.76))
n = int(0.7 * SR); fall = np.zeros(n)
for k, (dt, f, a) in enumerate([(0.0, 820, 1.0), (0.085, 1130, 0.7), (0.19, 960, 0.45)]):
    i = int(dt * SR); c = clank(f, n - i, 1.2) * a; fall[i:] += c
splash = bp(noise(n), 300, 2600, 2) * env_ad(n, 0.004, 0.32, 5) * 1.6
thud = np.sin(2 * np.pi * 70 * np.arange(n) / SR) * env_ad(n, 0.002, 0.12, 6) * 1.5
fall = lp(norm_peak(fall * 0.5 + splash + thud), 5000, 2)
place(fall, sc[6]["start"] + 0.02, -19, 0.25)
# door creak at scene 10 start
n = int(0.95 * SR); tt = np.arange(n) / SR
rate = 40 + 45 * np.sin(np.pi * tt / tt[-1]) + 8 * np.sin(2 * np.pi * 3 * tt)
ph = np.cumsum(rate) / SR; pulses = (np.diff(np.floor(ph), prepend=0) > 0).astype(float) * rng.uniform(0.5, 1, n)
cr = bp(pulses, 500, 800, 2) * 2 + bp(pulses, 1100, 1500, 2)
cr = cr * np.sin(np.pi * tt / tt[-1]) ** 0.7
place(reverb(lp(norm_peak(cr), 3000, 2), 0.6, 0.3), sc[10]["start"] + 0.02, -24, -0.3)
# plate clink exactly at the cut to k13b
n = int(0.5 * SR); tt = np.arange(n) / SR
cl = sum(a * np.sin(2 * np.pi * f * tt) * np.exp(-tt * d) for f, a, d in [(2350, 1, 9), (3410, 0.6, 12), (4980, 0.35, 16), (1490, 0.4, 10)])
cl *= np.minimum(tt / 0.0015, 1)
place(lp(norm_peak(cl), 6000, 2), ev["cut_k13b"], -23, 0.15)
# soft bulb crackle exactly at «Yo'q.
n = int(0.5 * SR); ck = np.zeros(n)
for dt in (0.0, 0.07, 0.11, 0.2, 0.31):
    i = int(dt * SR); m = int(0.018 * SR); ck[i:i + m] += bp(noise(m), 1200, 4500, 2) * env_ad(m, 0.0008, 0.018, 5) * rng.uniform(0.5, 1)
ck += bp(noise(n), 90, 300, 2) * 0.25 * env_ad(n, 0.01, 0.4, 4)
place(lp(norm_peak(ck), 4500, 2), ev["cut_k15b"], -25, 0.0)
# soft whoosh as the paper plane flies
n = int(0.75 * SR); tt = np.arange(n) / SR; x = noise(n); y = np.zeros(n)
hop = 960
for i in range(0, n, hop):
    fc = 500 + 2600 * (i / n) ** 1.3
    seg = x[max(0, i - 2000):i + hop]; z = bp(seg, fc * 0.7, fc * 1.4, 2)[-min(hop, n - i):]; y[i:i + len(z)] = z
y *= np.sin(np.pi * tt / tt[-1]) ** 2
place(lp(norm_peak(y), 5000, 2), ev["jonating"] + 0.06, -24, 0.5)
# old rotary phone bell (softened) from scene 17 start, two rings, stops before scene 18
def bell(n):
    tt = np.arange(n) / SR; out = np.zeros(n); per = int(SR / 22)
    for k, i in enumerate(range(0, n, per)):
        f = 1180 if k % 2 == 0 else 1245; m = n - i; ts = np.arange(min(m, int(0.25 * SR))) / SR
        s = sum(a * np.sin(2 * np.pi * f * p * ts) for p, a in [(1, 1), (2.32, 0.35), (3.9, 0.12)]) * np.exp(-ts * 18)
        out[i:i + len(s)] += s
    return out
ring_times = [(sc[17]["start"], 0.95), (sc[17]["start"] + 1.75, 0.95)]
for t_, d_ in ring_times:
    if t_ + d_ > sc[18]["start"]: d_ = sc[18]["start"] - t_ - 0.02
    n = int(d_ * SR); x = bell(n); f = int(0.015 * SR); x[:f] *= np.linspace(0, 1, f); x[-f:] *= np.linspace(1, 0, f)
    place(lp(reverb(norm_peak(x), 0.5, 0.25), 2800, 4), t_, -27, -0.2)
# heavy breathing through the receiver (telephone band) scenes 18-19
t_a, t_b = sc[18]["start"], sc[20]["start"]; n = int((t_b - t_a) * SR); tt = np.arange(n) / SR
cyc = 2.4; phs = (tt % cyc) / cyc
envb = np.where(phs < 0.42, np.clip(np.sin(np.pi * phs / 0.42), 0, 1) ** 1.5 * 0.75, np.clip(np.sin(np.pi * (phs - 0.42) / 0.58), 0, 1) ** 1.2)
br = bp(noise(n), 300, 3400, 4) * envb
br = np.tanh(br * 2.2) / 2.2
br += bp(noise(n), 300, 3400, 2) * 0.03
br[:int(0.03 * SR)] *= np.linspace(0, 1, int(0.03 * SR)); br[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))
place(norm_peak(br), t_a, -33, 0.0)
# soft electric crackle at scene 20 start + receiver drop thud 0.4 s later
n = int(0.7 * SR); tt = np.arange(n) / SR; ec = np.zeros(n)
for dt in np.sort(rng.uniform(0, 0.5, 26)):
    i = int(dt * SR); m = int(rng.uniform(0.004, 0.02) * SR); ec[i:i + m] += bp(noise(m), 1500, 5000, 2) * env_ad(m, 0.0005, m / SR, 5) * rng.uniform(0.3, 1)
ec += np.sign(np.sin(2 * np.pi * 100 * tt)) * 0.12 * np.exp(-tt * 7)
ec = lp(norm_peak(ec), 4200, 4)
place(ec, sc[20]["start"], -23, -0.35)
n = int(0.5 * SR); tt = np.arange(n) / SR
th = np.sin(2 * np.pi * (95 * np.exp(-tt * 4) + 45) * tt) * np.exp(-tt * 14) + 0.5 * bp(noise(n), 600, 1600, 2) * np.exp(-tt * 40)
th += 0.25 * bp(noise(n), 2000, 5000, 2) * np.exp(-tt * 9) * (rng.random(n) < 0.02)
place(lp(norm_peak(th), 3500, 2), sc[20]["start"] + 0.4, -17, -0.3)
# walkie-talkie click (chiq) exactly on Davomi
n = int(0.16 * SR); tt = np.arange(n) / SR; wk = np.zeros(n)
for dt, a in [(0.0, 1.0), (0.018, 0.6)]:
    i = int(dt * SR); m = int(0.006 * SR); wk[i:i + m] += bp(noise(m), 1500, 6000, 2) * np.exp(-np.arange(m) / SR * 600) * a
wk += bp(noise(n), 800, 3000, 2) * 0.15 * np.exp(-tt * 30)
place(lp(norm_peak(wk), 6000, 2), ev["davomi"], -18, -0.2)

# ---------- ducking under speech ----------
v_env = np.sqrt(signal.sosfilt(signal.butter(2, 8, "lowpass", fs=SR, output="sos"), voice.astype(np.float64) ** 2).clip(0))
active = (v_env > db(-38)).astype(float)
# attack 30 ms / release 300 ms smoothing of the gain
g = np.empty(N); cur = 0.0; aa = np.exp(-1 / (0.03 * SR)); ar = np.exp(-1 / (0.30 * SR))
for i in range(0, N, 48):
    tgt = active[i]; c = aa if tgt > cur else ar
    cur = tgt + (cur - tgt) * c ** 48; g[i:i + 48] = cur
duck = 1 - 0.5 * g      # about -6 dB under speech
spot_duck = 1 - 0.3 * g
mixL = voice + (RAIN_L + HUM * 0.7) * duck + L * spot_duck
mixR = voice + (RAIN_R + HUM * 0.7) * duck + R * spot_duck
st = np.stack([mixL, mixR], 1)
pk = np.abs(st).max(); st = st / pk * db(-1.0)
st.astype(np.float32).tofile(os.path.join(bdir, "mix.f32"))
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", os.path.join(bdir, "mix.f32"), "-c:a", "pcm_s24le", os.path.join(bdir, "mix.wav")], check=True)
# stems for QA
sfx_only = np.stack([(RAIN_L + HUM * 0.7) * duck + L * spot_duck, (RAIN_R + HUM * 0.7) * duck + R * spot_duck], 1) / pk * db(-1.0)
vo_only = np.stack([voice, voice], 1) / pk * db(-1.0)
for nm, arr in [("stem_sfx", sfx_only), ("stem_voice", vo_only)]:
    arr.astype(np.float32).tofile(os.path.join(bdir, nm + ".f32"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", os.path.join(bdir, nm + ".f32"), "-c:a", "pcm_s16le", os.path.join(bdir, nm + ".wav")], check=True)
print("mix written", st.shape, "peak norm from", pk)
