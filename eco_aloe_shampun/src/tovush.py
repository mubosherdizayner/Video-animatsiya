"""Eco Aloe reklamasi: butun tovush kodda (numpy, scipy), 48 kHz stereo. Tashqi fayl yo'q.
Effektlar vaqti royxat.json dan keladi; musiqa notalari shu yerda, kadr raqami bilan yozilgan."""
import numpy as np
from scipy.signal import lfilter, butter, sosfiltfilt, fftconvolve, resample_poly
from scipy.ndimage import minimum_filter1d, uniform_filter1d

SR, FPS = 48000, 24
R = np.random.default_rng(22)
pi2 = 2 * np.pi
vaqt = lambda s: np.arange(int(round(s * SR))) / SR
shov = lambda n: R.standard_normal(int(n))
norm = lambda y: y / (np.abs(y).max() + 1e-12)
db = lambda d: 10 ** (d / 20)

def filtr(x, past=None, yuqori=None, o=2):
    """past..yuqori Hz oralig'ini qoldiradi (nol fazali)."""
    if past and yuqori: s = butter(o, [past, yuqori], "bp", fs=SR, output="sos")
    elif past: s = butter(o, past, "hp", fs=SR, output="sos")
    else: s = butter(o, yuqori, "lp", fs=SR, output="sos")
    return sosfiltfilt(s, x, axis=0, padlen=min(3 * SR // 100, len(x) - 1))

def chet(y, bosh=.002, oxir=.01):
    """Chiqillashsiz boshlanish va tugash."""
    a, b = min(max(int(bosh * SR), 1), len(y) // 2), min(max(int(oxir * SR), 1), len(y) // 2)
    e = np.ones(len(y)); e[:a] *= np.sin(np.linspace(0, np.pi / 2, a)) ** 2; e[-b:] *= np.cos(np.linspace(0, np.pi / 2, b)) ** 2
    return y * (e if y.ndim == 1 else e[:, None])

def faza(f): return pi2 * np.cumsum(f) / SR
def pushti(n):
    F = np.fft.rfft(shov(n)); k = np.arange(len(F)); k[0] = 1; return norm(np.fft.irfft(F / np.sqrt(k), int(n)))

def yurar_filtr(x, markaz, kenglik):
    """Vaqt bilan yuradigan polosa filtri: markaz(t) Hz, kenglik oktavada (STFT niqobi)."""
    w, h = 1024, 256; n = len(x); X = np.pad(x, (w, 2 * w)); win = np.hanning(w + 1)[:-1]; N = (len(X) - w) // h + 1
    fr = np.lib.stride_tricks.sliding_window_view(X, w)[::h][:N] * win; S = np.fft.rfft(fr)
    f = np.maximum(np.fft.rfftfreq(w, 1 / SR), 20); c = np.interp((np.arange(N) * h - w / 2) / SR, np.arange(len(markaz)) / SR, markaz)
    S *= np.exp(-.5 * ((np.log2(f)[None] - np.log2(c)[:, None]) / (kenglik / 2.355)) ** 2)
    y = np.zeros(len(X)); q = np.fft.irfft(S, w) * win
    for i in range(N): y[i * h:i * h + w] += q[i]
    return y[w:w + n] / 1.5

# ---------------------------------------------------------------- cholg'ular
def pitsikato(f, s=.28, yorqin=.5):
    """Karplus-Strong tor + yog'och korpus rezonansi; 4 kHz dan past."""
    n = int((s + .12) * SR); D = SR / f - 1; N = int(D); fr = D - N; b = .22 - .16 * yorqin
    halqa = 10 ** (-3 / (f * (s * 1.9 + 35 / f))) * np.convolve([b, 1 - 2 * b, b], [1 - fr, fr])
    a = np.zeros(N + 4); a[0] = 1; a[N:N + 4] -= halqa
    q = np.zeros(n); u = filtr(shov(N + 64), None, 1200 + 2600 * yorqin)[32:32 + N]; q[:N] = u - u.mean()
    p = max(int(.17 * N), 1); q[p:] -= .8 * q[:-p].copy(); y = lfilter([1], a, q)
    k = sum(g * filtr(y, c / 1.18, c * 1.18, 1) for c, g in ((190, .7), (310, .9), (480, .8), (860, .45)))
    y = filtr(.55 * y + k, max(f * .6, 50), 3900); t = np.arange(n) / SR
    return chet(norm(y) * np.where(t < s, 1, np.exp(-(t - s) * 45)), .0015, .03)

def qongiroqcha(f, s=1.1):
    """f + 0,35*4f (tez so'nadi) + 0,1*6,2f; ikki ovozli yengil kenglik."""
    t = vaqt(s * 1.1); out = []
    for d in (.9994, 1.0006):
        y = np.sin(pi2 * f * d * t) * np.exp(-5.2 * t / s) + .35 * np.sin(pi2 * 4 * f * d * t) * np.exp(-5.2 * t / (.16 * s)) + .10 * np.sin(pi2 * 6.2 * f * d * t) * np.exp(-5.2 * t / (.06 * s))
        out.append(chet(y, .0025, .05))
    y = np.stack(out, 1); m = int(.004 * SR); y[:m] += .05 * filtr(shov(SR // 20), 1500, 4500)[:m, None] * np.hanning(m)[:, None]; return norm(y)

def torlar(fs, s, kirish=.16):
    """Iliq yumshoq akkord (tor guruhi): arrasimon garmonikalar, 1,7 kHz dan past."""
    t = vaqt(s); y = np.zeros((len(t), 2))
    for f in fs:
        for ch, ds in ((0, (.9975, 1.0012)), (1, (.9988, 1.0025))):
            for d in ds:
                v = faza(f * d * (1 + .0022 * np.sin(pi2 * 5.1 * t + R.uniform(0, 6)))); y[:, ch] += sum(np.sin(h * v + R.uniform(0, 6)) / h ** 1.35 for h in range(1, 8) if h * f < 3500) / len(fs)
    y = filtr(y, 90, 1700); e = np.minimum(t / kirish, 1) ** 1.5 * np.exp(-1.1 * np.maximum(t - .5, 0)); return norm(chet(y * e[:, None], .01, .25))

def dum(kuch=1., f0=105, f1=78, s=.22):
    """Doira «dum»: 105->78 Hz, boshida 8 ms shovqin; yengil teri obertonlari telefonda ham eshitilsin."""
    t = vaqt(s + .10); f = f1 + (f0 - f1) * np.exp(-t / (.28 * s)); v = faza(f); e = np.exp(-t * 4.6 / s)
    y = np.sin(v) * e + .42 * np.sin(1.59 * v + .4) * e ** 1.7 + .30 * np.sin(2.30 * v + 1) * e ** 2.3 + .13 * np.sin(3.6 * v) * e ** 3.2
    n = int(.008 * SR); q = filtr(shov(n * 8), 250, 2600)[:n] * np.hanning(2 * n)[n:]; y[:n] += .55 * kuch * norm(q); return norm(np.tanh(1.5 * chet(y, .0012, .06)))

def tak(kuch=1.):
    """Doira «tak»: 1,8-3,5 kHz shovqin 60 ms + 420 Hz 40 ms + juda past halqa jarangi."""
    t = vaqt(.16); y = .9 * norm(filtr(shov(len(t)), 1800, 3500)) * np.exp(-t * 5.2 / .060) + .75 * np.sin(pi2 * 420 * t * (1 - .15 * t)) * np.exp(-t * 4.6 / .040)
    y += .10 * kuch * norm(filtr(shov(len(t)), 5200, 9000)) * np.exp(-t * 4.6 / .11); return norm(chet(y, .0008, .03))

# ---------------------------------------------------------------- effektlar (nomi royxat.json da)
def shuv(s=.32, f=(300, 1800, 500), kenglik=1.5, tepa=.5):
    n = int(s * SR); u = np.linspace(0, 1, n); c = np.exp(np.interp(u, [0, tepa, 1], np.log(f)))
    e = np.interp(u, [0, tepa, 1], [0, 1, 0]); e = np.sin(e * np.pi / 2) ** 2.2; return norm(yurar_filtr(pushti(n), c, kenglik) * e)
def donalar(s, soni, past, yuqori, shakl):
    """Qor donalari: 3-8 ms li mayda shovqinlar."""
    y = np.zeros(int((s + .02) * SR)); b = filtr(shov(SR), past, yuqori)
    for x in R.random(soni):
        m = int(R.uniform(.003, .008) * SR); i = int(x * s * SR); j = R.integers(0, SR - m); y[i:i + m] += b[j:j + m] * np.hanning(m) * shakl(x) * R.uniform(.35, 1)
    return y
def qadam(s=.13, soni=44, ogir=.18):
    """Qor qadami: tovon, keyin uchi; 3-8 ms li donalar, 0,8-4 kHz."""
    y = np.zeros(int((s + .06) * SR)); b = filtr(shov(SR), 800, 4200)
    for x in np.r_[R.beta(1.5, 5, int(soni * .4)), .42 + .58 * R.beta(1.6, 2.6, int(soni * .6))]:
        m = int(R.uniform(.003, .008) * SR); i = int(x * s * SR); j = R.integers(0, SR - m); y[i:i + m] += b[j:j + m] * np.hanning(m) * R.uniform(.25, 1) ** 1.8 * (1 if x < .3 else .5)
    y = norm(y); t = np.arange(len(y)) / SR; y += ogir * np.sin(pi2 * 112 * t * (1 - 1.2 * t)) * np.exp(-t * 36) + .8 * ogir * norm(filtr(shov(len(y)), 160, 650)) * np.exp(-t * 32)
    return norm(chet(y, .001, .02))
def zarba():
    """Qorga yumshoq katta zarba: 90->45 Hz + 700 Hz dan past shovqin + telefonda eshitiladigan qisqa «dup» + juda past shitirlash."""
    t = vaqt(.8); y = np.tanh(1.8 * np.sin(faza(45 + 45 * np.exp(-t / .05))) * np.exp(-t * 4.6 / .18) * 1.1)
    y += 1.1 * norm(filtr(shov(len(t)), 60, 700)) * np.exp(-t * 4.6 / .26) + 1.5 * norm(filtr(shov(len(t)), 320, 720)) * np.exp(-t * 4.6 / .20) + .8 * np.sin(faza(150 + 170 * np.exp(-t / .018))) * np.exp(-t * 26)
    y += .32 * norm(filtr(shov(len(t)), 800, 2400)) * np.exp(-t * 4.6 / .13)                  # qor «paff»i
    q = .15 * norm(donalar(.60, 260, 2000, 6000, lambda x: (1 - x) ** 1.4)); y[:len(q)] += q; return norm(np.tanh(1.3 * chet(y, .001, .1)))
def shitir(s=.9, soni=170): return norm(donalar(s, soni, 1800, 5200, lambda x: (1 - x) ** 1.1 * min(1, x * 12 + .2)))
def ting(f=1320, sonish=(.9, .5, .25), kuch=(1, .40, .16)):
    t = vaqt(sonish[0] * 1.15); y = sum(k * np.sin(pi2 * f * r * t) * np.exp(-5.6 * t / d) for r, d, k in zip((1, 2.76, 5.4), sonish, kuch))
    y2 = sum(k * np.sin(pi2 * f * r * 1.0013 * t + .7) * np.exp(-5.6 * t / d) for r, d, k in zip((1, 2.76, 5.4), sonish, kuch)); return norm(np.stack([chet(y, .003, .08), chet(y2, .003, .08)], 1))
def klik(f=(1000, 3000)):
    y = np.zeros(int(.07 * SR)); m = int(.005 * SR)
    for i, g in ((0, .72), (int(.025 * SR), 1)):
        y[i:i + m] += g * norm(filtr(shov(m * 8), *f)[m:2 * m]) * np.hanning(2 * m)[m // 3:m // 3 + m]
        t = np.arange(len(y) - i) / SR; y[i:] += .30 * g * np.sin(pi2 * (1650 if i else 1320) * t) * np.exp(-t * 260)
    return norm(y)
def jarang(): 
    y = np.zeros((int(.62 * SR), 2))
    for i, f, g in ((0, 1568, .8), (.055, 2093, 1), (.11, 2637, .55)): b = qongiroqcha(f, .34); a = int(i * SR); y[a:a + len(b)] += g * b[:len(y) - a]
    return norm(y)
def boing():
    t = vaqt(.42); f = 220 + 60 * np.cos(faza(np.interp(t, [0, .35], [12, 6]))) * np.exp(-t * 2.2); v = faza(f); e = np.minimum(t / .006, 1) * np.exp(-t * 5.2 / .35)
    return norm(chet(np.sin(v) * e + .32 * np.sin(2 * v) * e ** 1.3 + .20 * np.sin(3 * v) * e ** 1.6 + .08 * np.sin(5 * v) * e ** 2.2, .004, .05))
def pop():
    """Kulgili «pop»: qisqa past turtki + yuqoriga sakragan pufak."""
    t = vaqt(.26); y = .9 * np.tanh(1.6 * np.sin(faza(62 + 95 * np.exp(-t / .03))) * np.exp(-t * 4.6 / .14)); u = np.minimum(t / .055, 1)
    y += 1.0 * np.sin(faza(260 * 3.6 ** u)) * np.exp(-np.maximum(t - .012, 0) * 42) + .42 * norm(filtr(shov(len(t)), 700, 2600)) * np.exp(-t * 95); return norm(chet(y, .0008, .05))
def hushtak(f0, f1, s, egri=1., titroq=.018, nafas=.23):
    """Sirg'aluvchi hushtak; f0 dan f1 ga."""
    t = vaqt(s); u = (t / s) ** egri; f = f0 * (f1 / f0) ** u * (1 + titroq * np.sin(pi2 * 7.5 * t) * u); v = faza(f); e = np.minimum(t / .03, 1) * np.minimum((s - t) / .05, 1) * (.65 + .35 * np.sin(np.pi * t / s))
    return norm((np.sin(v) + .06 * np.sin(2 * v)) * e + nafas * norm(yurar_filtr(shov(len(t)), f, .5)) * e)
def kulgili(s=.5, f0=640, f1=285):
    """Ko'z ag'darish: «vua» deb pastga sirg'aluvchi nota."""
    t = vaqt(s); u = t / s; f = f0 * (f1 / f0) ** (u ** 1.15) * (1 + .022 * np.sin(pi2 * 6.5 * t) * np.minimum(u * 2, 1)); v = faza(f); y = sum(np.sin(h * v) / h ** .9 for h in range(1, 9))
    y = .55 * filtr(y, None, 1900) + 1.1 * yurar_filtr(y, np.interp(u, [0, .25, 1], [650, 1500, 480]), .9); return norm(filtr(y * np.minimum(t / .025, 1) * np.minimum((1 - u) / .25, 1), 150, 2800))
def turtki(f=190):
    t = vaqt(.11); y = np.sin(faza(f + 60 * np.exp(-t / .012))) * np.exp(-t * 52) + .95 * norm(filtr(shov(len(t)), 350, 1500)) * np.exp(-t * 95); return norm(chet(y, .001, .02))
def tik():
    t = vaqt(.09); return norm(chet(np.sin(pi2 * 1180 * t) * np.exp(-t * 85) + .6 * np.sin(pi2 * 1890 * t) * np.exp(-t * 120) + .35 * norm(filtr(shov(len(t)), 900, 2800)) * np.exp(-t * 300), .0006, .02))
def shabada(s=.5): return shuv(s, (700, 2100, 900), 1.7, .42)
def qarsak(f=(740, 3900), s=.128, past=.7, n=2, ora=.0039):
    """Ikki kaft: 4 ms oraliqda ikki urilish + kaft ichidagi qisqa havo."""
    t = vaqt(.18); y = np.zeros(len(t)); b = norm(filtr(shov(len(t)), *f, 1)) + past * norm(filtr(shov(len(t)), 300, 900, 1))
    for i in range(n): k = int(i * ora * SR); u = t[:len(t) - k]; y[k:] += (1 if i == n - 1 else .5) * b[:len(u)] * np.exp(-u * (5 / s if i == n - 1 else 900))
    return norm(chet(y, .0004, .02))
def barmoq():
    t = vaqt(.13); y = norm(filtr(shov(len(t)), 1500, 3000)) * np.exp(-t * 95) + .8 * np.sin(pi2 * 1720 * t) * np.exp(-t * 110) + .4 * np.sin(pi2 * 2350 * t) * np.exp(-t * 150); return norm(chet(y, .0004, .02))
def qaynash(s, bosh=.08):
    """Choynak: 1-3 kHz qaynash (pufaklar) + 900->1400 Hz yumshoq hushtak, kuchayib boradi."""
    t = vaqt(s); u = t / s; e = bosh + (1 - bosh) * u ** 1.7; q = norm(filtr(shov(len(t)), 1000, 3000)); m = np.zeros(len(t)); i = 0
    while i < len(t): d = int(SR * R.uniform(.018, .06) * (1.25 - .7 * i / len(t))); w = min(int(.022 * SR), len(t) - i); m[i:i + w] += np.hanning(w) * R.uniform(.4, 1); i += d
    puf = np.zeros(len(t)); i = 0
    while i < len(t) - 2400:
        k = vaqt(.035); f = R.uniform(320, 760); puf[i:i + len(k)] += np.sin(faza(f * (1 + 9 * k))) * np.hanning(len(k)) * R.uniform(.3, 1); i += int(SR * R.uniform(.02, .075) * (1.2 - .6 * i / len(t)))
    f = 900 * (1400 / 900) ** (u ** 1.2) * (1 + .006 * np.sin(pi2 * 9 * t)); h = np.sin(faza(f)) + .12 * np.sin(2 * faza(f)); return norm((.45 * q * (.35 + .65 * np.minimum(m, 1)) + .42 * puf + .40 * h * np.clip((u - .15) / .6, 0, 1) ** 1.6) * e)
def tremolo(s):
    """Doira tremolosi: barmoqlar tezlashib, kuchayib boradi."""
    y = np.zeros(int((s + .3) * SR)); t = 0.; k = 0
    while t < s - .01: u = t / s; b = (dum(.5) * .8 if k % 4 == 0 else tak(.4) * (.75 if k % 2 else .55)) * (.12 + .88 * u ** 1.6) * R.uniform(.85, 1); i = int(t * SR); y[i:i + len(b)] += b[:len(y) - i]; t += 1 / (11 + 8 * u); k += 1
    return norm(y)
def bosh_aylanish(s):
    t = vaqt(s); y = np.sin(faza(520 + 70 * np.sin(pi2 * 5 * t))) + .10 * np.sin(2 * faza(520 + 70 * np.sin(pi2 * 5 * t))); y += .5 * np.sin(faza(262 + 26 * np.sin(pi2 * 2.5 * t))); p = .5 + .32 * np.sin(pi2 * 1.25 * t)
    return norm(chet(np.stack([y * np.cos(p * np.pi / 2), y * np.sin(p * np.pi / 2)], 1), .12, .22))
def shamol(s):
    n = int(s * SR); u = np.interp(np.arange(n), np.linspace(0, n, max(int(s / .7), 3)), R.uniform(.35, 1, max(int(s / .7), 3))); c = 260 + 340 * uniform_filter1d(u, SR // 3)
    return norm(np.stack([yurar_filtr(pushti(n), c, 1.6), yurar_filtr(pushti(n), c * 1.12, 1.6)], 1) * (uniform_filter1d(u, SR // 4) ** 1.4)[:, None])

EFFEKT = {k: v for k, v in globals().items() if k in "shuv qadam zarba shitir ting klik jarang boing pop hushtak kulgili turtki tik shabada qarsak barmoq qaynash tremolo bosh_aylanish dum tak".split()}

# ================================================================ KUY (original; 120 BPM = 12 kadr/zarb; Do major - Lya minor - Do major)
_T = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
def hz(n):
    """'G#3' -> chastota."""
    return 440 * 2 ** ((_T[n[0]] + (1 if "#" in n else -1 if "b" in n else 0) + 12 * (int(n[-1]) + 1) - 69) / 12)

def skripka(notalar, s):
    """Yakka skripka: [(boshlanish s, nota)], notalar orasida sirg'alish va vibrato bilan."""
    t = vaqt(s); f = np.full(len(t), hz(notalar[0][1]))
    for b, n in notalar[1:]: f = np.where(t >= b - .03, hz(n), f)
    f = np.exp(uniform_filter1d(np.log(f), int(.075 * SR))) * (1 + .0055 * np.sin(pi2 * 5.6 * t) * np.clip(t / .25, 0, 1)); v = faza(f)
    y = sum(np.sin(h * v + h) / h ** 1.05 for h in range(1, 10)); y = filtr(y, 220, 2600) + .5 * filtr(y, 900, 1500); e = np.clip(t / .07, 0, 1) * np.clip((s - t) / .10, 0, 1)
    for b, _ in notalar[1:]: e *= 1 - .35 * np.exp(-((t - b) / .03) ** 2)
    return norm(y * e)
def kik():
    t = vaqt(.24); y = np.tanh(2.0 * np.sin(faza(50 + 70 * np.exp(-t / .035))) * np.exp(-t * 4.6 / .20)); y += .22 * norm(filtr(shov(len(t)), 900, 3000)) * np.exp(-t * 400); return norm(chet(y, .0008, .04))
def xet(): t = vaqt(.05); return norm(filtr(shov(len(t)), 5500, 10500) * np.exp(-t * 95))
def bas(f, s=.2):
    t = vaqt(s); y = np.tanh(1.6 * (np.sin(pi2 * f * t) + .45 * np.sin(pi2 * 2 * f * t) + .22 * np.sin(pi2 * 3 * f * t))); return norm(chet(y * np.exp(-t * 5), .003, .03))
def sint(f, s=.22):
    """Naushnikdagi quvnoq sintezator notasi."""
    t = vaqt(s); y = sum((np.sin(pi2 * h * f * 1.003 * t) + np.sin(pi2 * h * f * .997 * t + 1)) / h * np.exp(-t * (5 + 3 * h)) for h in (1, 2, 3, 5) if h * f < 5000); return norm(chet(y, .002, .04))

class Yol:
    """Bitta tovush yo'li: istalgan kadrga istalgan cho'qqida (dBFS) tovush qo'yadi."""
    def __init__(s, kadr): s.y = np.zeros((int(kadr * SR / FPS) + 3 * SR, 2))
    def qoy(s, y, kadr, d, pan=0.):
        p = np.linspace(pan[0], pan[1], len(y)) if isinstance(pan, (list, tuple)) else np.full(len(y), float(pan))
        q = np.stack([np.cos((p + 1) * np.pi / 4), np.sin((p + 1) * np.pi / 4)], 1) * np.sqrt(2)
        y = (y[:, None] if y.ndim == 1 else y) * q * db(d); i = int(round(kadr * SR / FPS)); a = max(-i, 0); j = i + a; e = min(len(s.y) - j, len(y) - a)
        if e > 0: s.y[j:j + e] += y[a:a + e]
    def toxta(s, kadr, ms=14):
        """Shu kadrda birdan jimlik (faqat shu paytgacha qo'yilganlarga)."""
        i = int(kadr * SR / FPS); n = int(ms / 1000 * SR); s.y[i:i + n] *= np.cos(np.linspace(0, np.pi / 2, n))[:, None] ** 2; s.y[i + n:] = 0
_ir = None
def reverb(y, nam=.13, s=.8):
    """Yengil umumiy xona: 0,8 s."""
    global _ir
    if _ir is None:
        t = vaqt(s * 1.2); q = R.standard_normal((len(t), 2)) * np.exp(-6.9 * t / s)[:, None]; q = filtr(q, 260, 4200); q[:int(.004 * SR)] = 0; _ir = np.r_[np.zeros((int(.011 * SR), 2)), q / np.sqrt((q ** 2).sum(0))]
    return y + nam * np.stack([fftconvolve(y[:, c], _ir[:, c])[:len(y)] for c in (0, 1)], 1)

def bit(davr):
    """Naushnikdagi bit: 120 BPM, kik, qarsak, xet, yengil bas va 4 notali kuy (1 davr = 2 zarb = 24 kadr)."""
    Y = Yol(24 * davr)
    for d in range(davr):
        o = 24 * d
        for k in (0, 12): Y.qoy(kik(), o + k, -3)
        Y.qoy(qarsak((1000, 2500), .085, .3, 3, .005), o + 12, -9)
        for k in (6, 18): Y.qoy(xet(), o + k, -17, .2)
        for k in (3, 9, 15, 21): Y.qoy(xet(), o + k, -26, -.2)
        for k, n in ((0, "C3"), (9, "C3"), (12, "A2"), (18, "G3")): Y.qoy(bas(hz(n)), o + k, -9)
        for k, n in ((0, "E5"), (6, "G5"), (12, "A5"), (18, "C6")): Y.qoy(sint(hz(n)), o + k, -8, -.12); Y.qoy(sint(hz(n) / 2), o + k, -14, .15)
    return Y.y[:int(24 * davr * SR / FPS)]

def musiqa(f, B, N):
    """f(sahna, klip kadri) -> video kadri, B[sahna] -> sahna boshi. Musiqa cho'qqisi effektdan 10-12 dB past."""
    M = Yol(N); P = lambda n, k, d, s=.28, y=.5, pan=0.: M.qoy(pitsikato(hz(n), s, y), k, d, pan); Q = lambda n, k, d, s=1.1, pan=.0: M.qoy(qongiroqcha(hz(n), s), k, d, pan)
    # --- 1: mayin qo'ng'iroqcha (C-G), ko'z ochilganda birdan to'xtaydi
    for k, n, d in ((0, "E5", -19), (6, "G5", -21), (12, "C6", -18), (18, "G5", -24), (24, "B5", -19), (30, "G5", -24), (36, "D6", -18)): Q(n, k, d, pan=(-.25, .25)[k // 6 % 2])
    for k, a in ((0, ("C3", "G3", "E4")), (24, ("G3", "B3", "D4"))): M.qoy(torlar([hz(x) for x in a], 1.25, .10), k, -27); P(a[0], k, -21, .3, .35)
    M.y = reverb(M.y, .15); M.toxta(f(1, 41)); A = M.y.copy(); M.y[:] = 0
    P("G#3", f(1, 42), -14, .34, .75)
    # --- 2: pisib yuruvchi pitsikato bas (Lya minor), 3-sahna boshiga zarb bilan yetib boradi
    P("A2", B[2], -17, .3, .6); g = lambda z: B[3] - 12 * z
    for z, n in ((6, "C3"), (5, "E3"), (4.5, "Eb3"), (4, "D3"), (3, "C3"), (2.5, "B2"), (2, "A2"), (1, "E3"), (.5, "G#3")): P(n, g(z), -18, .24, .55)
    for z, a in ((4.5, ("A3", "C4")), (3.5, ("A3", "C4")), (2.5, ("G#3", "D4")), (.5, ("B3", "E4"))):
        for n in a: P(n, g(z), -26, .16, .7, .3)
    # --- 3: sekin tango (3+1+2+2), yakka skripka
    t0 = B[3]
    for k, n in ((0, "A2"), (18, "E3"), (24, "E3"), (36, "B2"), (48, "A2")): P(n, t0 + k, -17, .3, .5)
    for k, a in ((0, ("A3", "C4", "E4")), (12, ("A3", "C4", "E4")), (24, ("G#3", "B3", "D4")), (36, ("G#3", "B3", "D4")), (48, ("A3", "C4", "E4"))):
        for n in a: P(n, t0 + k, -25, .14, .8, .25)
        M.qoy(torlar([hz(x) for x in a], .24, .02), t0 + k, -27)
    M.qoy(skripka([(0, "E5"), (.75, "F5"), (1.0, "E5"), (1.25, "D5"), (1.5, "B4"), (2.0, "C5")], 57 / 24), t0, -22, -.15)
    # --- 6: doira usuli dum-tak-tak + Lya minorda pastga yuruvchi bas; 7: to'liq kuch, "pop" oldidan nafas
    t6 = B[6]
    for c, (b, a) in enumerate((("A2", "E3"), ("G3", "D3"), ("F3", "C3"), ("E3", "G#3"))):
        o = t6 + 24 * c
        for k, y, d in ((0, dum, -14), (12, tak, -17), (18, tak, -15)):
            if o + k < B[7]: M.qoy(y(), o + k, d, (-.05, .15)[y is tak])
        for k, n, d in ((0, b, -17), (12, a, -20), (18, b, -20)):
            if o + k < B[7]: P(n, o + k, d, .22, .5)
    pk = f(7, 16)
    for k, y, d in ((-16, tak, -13), (-12, dum, -12), (-9, tak, -15), (-6, tak, -13), (-3, dum, -13), (-1.5, tak, -15)): M.qoy(y(), pk + k, d, (-.05, .15)[y is tak])
    P("A2", pk - 12, -17, .3, .7); P("E3", pk - 6, -18, .2, .7)
    r = B[8] - f(7, 21); M.qoy(tremolo(r / FPS), f(7, 21), -14); M.toxta(B[8], 8)
    # --- 9: yiqilish oldidan doira tremolosi, zarbada hammasi to'xtaydi
    z = f(9, 77); M.qoy(tremolo((z - B[9] - 6) / FPS), B[9] + 2, -17); M.toxta(z - 3, 10)      # zarbadan oldin 3 kadr jimlik
    i = int(z * SR / FPS); M.y[i:i + 400] *= np.linspace(1, 0, 400)[:, None]; M.y[i + 400:] = 0
    # --- 11: 1-sahna kuyi qaytadi; naushnik olingach to'liq ochiladi; boshini qo'yganda iliq akkord (Fa major)
    ak = f(11, 94); s = ak - 72; nk = f(11, 64)
    for k, n, d in ((0, "E5", -22), (6, "G5", -24), (12, "C6", -21), (18, "G5", -27), (24, "B5", -21), (30, "G5", -26), (36, "D6", -20), (42, "B5", -25), (48, "C6", -19), (54, "A5", -21), (60, "E6", -18), (66, "C6", -23), (72, "A5", -18), (78, "C6", -21), (84, "F5", -22)): Q(n, s + k, d, pan=(-.25, .25)[k // 6 % 2])
    M.qoy(torlar([hz(x) for x in ("A2", "E3", "C4", "E4")], 1.35, .25), nk, -24); P("A2", s + 48, -20, .3, .4); P("E3", s + 60, -22, .3, .4)
    M.qoy(torlar([hz(x) for x in ("F3", "C4", "F4", "A4", "E5")], 1.9, .09), ak, -16); P("F3", ak, -17, .34, .4); Q("F5", ak, -21, 1.5)
    # --- 12: brend "ting"idan keyin uch notali savol
    q = f(12, 47)
    for k, n, d in ((4, "E4", -15), (8, "F4", -15), (12, "B4", -13)): P(n, q + k, d, .24, .75, .1)
    # --- 13: kuy yakuni C-Am-F-G-C, doira yengil; oxirida dum-tak
    o = f(13, 15); fin = N - 12
    Q("G5", o - 6, -22)
    for k, n, d in ((0, "E5", -18), (6, "G5", -20), (12, "C6", -17), (18, "G5", -23), (24, "C6", -18), (36, "A5", -19), (42, "C6", -18), (48, "B5", -18), (54, "D6", -17)): Q(n, o + k, d, pan=(-.25, .25)[k // 6 % 2])
    for k, a in ((0, ("C3", "G3", "E4")), (24, ("A2", "E3", "C4")), (36, ("F3", "A3", "C4")), (48, ("G3", "B3", "D4"))): M.qoy(torlar([hz(x) for x in a], 1.15 if k == 0 else .62, .08), o + k, -23); P(a[0], o + k, -18, .28, .45); P(a[1], o + k + 6, -23, .2, .45)
    for k, y, d in ((0, dum, -20), (12, tak, -24), (18, tak, -22), (24, dum, -20), (36, dum, -20), (42, tak, -22), (48, dum, -19), (54, tak, -21), (57, tak, -20)): M.qoy(y(), o + k, d)
    M.qoy(torlar([hz(x) for x in ("C3", "G3", "C4", "E4", "G4")], 1.2, .03), fin, -15); P("C3", fin, -15, .4, .5)
    for n, d in (("C5", -19), ("E5", -20), ("G5", -20), ("C6", -16)): Q(n, fin, d, 1.5)
    M.qoy(dum(), N - 6, -12); M.qoy(tak(), N - 3, -13, .1)
    return A + reverb(M.y, .13)

# ================================================================ YIG'ISH
def lufs(y):
    """BS.1770 integral balandlik."""
    from scipy.signal import bilinear
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]; b2, a2 = [1, -2, 1], [1, -1.99004745483398, .99007225036621]
    z = lfilter(b2, a2, lfilter(b1, a1, y, axis=0), axis=0) ** 2; w, h = int(.4 * SR), int(.1 * SR); c = np.r_[np.zeros((1, 2)), np.cumsum(z, 0)]; e = np.array([(c[i + w] - c[i]).sum() / w for i in range(0, len(z) - w, h)])
    L = -.691 + 10 * np.log10(e + 1e-12); g = e[L > -70]; g = e[L > -.691 + 10 * np.log10(g.mean()) - 10]; return -.691 + 10 * np.log10(g.mean()), L

def limiter(y, tepa=-1.6, yum=-4.5):
    """Zarbalarni yumshoq yig'ish (4x, yum dBFS dan yuqorisi) + oldindan ko'ruvchi true-peak limiter."""
    u = resample_poly(y, 4, 1, axis=0); a, th, c = np.abs(u), db(yum), db(1.5); u = np.where(a > th, np.sign(u) * (th + (c - th) * np.tanh((a - th) / (c - th))), u); y = resample_poly(u, 1, 4, axis=0)[:len(y)]
    b = 16; n = len(y) // b; p = np.abs(resample_poly(y, 4, 1, axis=0)).max(1)[:n * b * 4].reshape(n, -1).max(1); o = 1 - minimum_filter1d(np.minimum(1, db(tepa) / np.maximum(p, 1e-9)), 25); r = np.exp(-b / (.09 * SR)); v = 0.
    for i, x in enumerate(o.tolist()): v = x if x > v else v * r; o[i] = v
    g = 1 - uniform_filter1d(o, 12); return y * np.interp(np.arange(len(y)), np.arange(n) * b + b / 2, g)[:, None], 20 * np.log10(g.min())

def yig(ro, f, B, N, klip_ovoz, hisobot=print):
    """Hamma yo'llarni yig'adi -> (mix, alohida yo'llar)."""
    n = int(round(N * SR / FPS)); S = Yol(N); hod = []
    for nom, sah, kd, d, pan, par in ro["tovush"]:
        y = EFFEKT[nom](**par); k = f(sah, kd)
        if nom in ("shuv", "shabada"): k -= par.get("tepa", .5 if nom == "shuv" else .42) * len(y) / SR * FPS     # «shuv»ning cho'qqisi harakat kadriga tushadi
        if nom == "qadam": k -= .6                       # g'ichirlash cho'qqisi oyoq tekkan kadrga tushadi
        S.qoy(y, k, d, pan); hod.append((nom, sah, kd, f(sah, kd), d))
    # 4: qaynash + doira tremolosi birga kuchayadi, birdan kesiladi
    a, b = f(4, 6), f(4, 46); K = Yol(N); K.qoy(qaynash((b - a) / FPS + .1), a, -11); K.qoy(tremolo((b - a) / FPS), a, -11); K.y = reverb(K.y, .11); K.toxta(b, 10)
    S.y = reverb(S.y, .11) + K.y
    M = musiqa(f, B, N); v = np.ones(len(M)); chk = list(B.values()) + [N + 72]
    for q, sah in enumerate(B): v[int(chk[q] * SR / FPS):int(chk[q + 1] * SR / FPS)] = db(ro["musiqa_dB"].get(str(sah), 0))     # sahna bo'yicha musiqa darajasi
    M *= uniform_filter1d(v, 720)[:, None]
    # naushnikdagi bit: 8-sahnada to'liq; 6-sahnadan 11-sahnagacha quloqdan juda past «sizib chiqadi»
    H = Yol(N); full = bit(1); o = B[8]; H.qoy(full, o, -11); H.toxta(B[9], 10)
    leak = filtr(filtr(bit(14), 1100, 4200), 1100, None); L = Yol(N); L.qoy(norm(leak), o - 24 * 5, -31, .3); q = np.ones(len(L.y))
    for a, b in ((0, f(6, 23)), (B[7], B[11]), (f(11, 64), N + 72)): q[int(a * SR / FPS):int(b * SR / FPS)] = 0
    L.y *= uniform_filter1d(q, 480)[:, None]
    # 8-sahnada tashqi doira 400 Hz dan pastda, bo'g'iq
    D = Yol(24)
    for k, y, d in ((0, dum, -4), (6, tak, -8), (9, tak, -8), (12, dum, -4), (18, tak, -8), (21, tak, -8)): D.qoy(y(), k, d)
    D = filtr(D.y, None, 400, 4); G = Yol(N); G.qoy(D[:SR], o, -13); H.y += G.y
    # effekt paytida musiqa pasayadi: oddiy effektda 2 dB, eng katta zarbada 5 dB
    du = np.zeros(len(M))
    for nom, _, _, k, d in hod:
        if d >= -11: i = int(k * SR / FPS); m = int(.30 * SR); du[i:i + m] = np.maximum(du[i:i + m], (5 if nom in ("zarba", "pop") else 2) * np.exp(-np.arange(m) / (.12 * SR))[:len(du[i:i + m])])
    M *= db(-uniform_filter1d(du, 480))[:, None]
    # shamol to'shagi: 5-sahnadagi jimlikda balandroq, naushnik ichida yo'q
    W = shamol(N / FPS + 3)[:len(M)]; w = np.full(len(W), db(-31)); w[int(f(4, 46) * SR / FPS):int(f(5, 28) * SR / FPS)] = db(-25); w[int(B[8] * SR / FPS):int(B[9] * SR / FPS)] = 0; w[int(f(9, 80) * SR / FPS):int(B[10] * SR / FPS)] = db(-28); W = W * uniform_filter1d(w, 2400)[:, None]
    V = klip_ovoz * db(ro["klip_tovushi"]["dB"]); V = np.r_[V, np.zeros((len(M) - len(V), 2))]
    i, j = int(B[8] * SR / FPS), int(B[9] * SR / FPS); V[i:j] = filtr(V[i:j], None, 400)
    # klipning o'z taqillashlari mening effektim bilan qo'shaloq eshitilmasin: cho'qqilari -36 dB dan oshmaydi
    ch = -minimum_filter1d(-np.abs(V).max(1), 720); V *= uniform_filter1d(minimum_filter1d(np.minimum(1, db(-36) / (ch + 1e-9)), 960), 480)[:, None]
    yol = dict(effekt=S.y, musiqa=M, naushnik=H.y, sizish=L.y, shamol=W, klip=V); X = sum(yol.values())[:n]; X = filtr(X, 32, None)
    e = np.ones(n); m = int(.035 * SR); e[-m:] = np.cos(np.linspace(0, np.pi / 2, m)); e[:48] = np.linspace(0, 1, 48); X *= e[:, None]
    g = 0.
    for _ in range(4):
        Y, red = limiter(X * db(g)); L0 = lufs(Y)[0]; g += -14 - L0
    hisobot(f"master +{g:.1f} dB, limiter eng ko'pi {red:.1f} dB, {L0:.2f} LUFS"); return Y, {k: v[:n] for k, v in yol.items()}, hod, g
