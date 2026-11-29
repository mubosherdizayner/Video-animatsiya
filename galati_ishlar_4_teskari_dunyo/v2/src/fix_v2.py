# «Teskari dunyo» v2: effects on the v1 source frames, then cut (no frame or voice regeneration).
import os, sys, json, math, subprocess
import numpy as np, cv2, soundfile as sf
from scipy.signal import butter, sosfilt
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import render as V1                      # v1 text style (same font, colour and shadow as source frame 1710)

W, H, FPS, SR = 1080, 1920, 30, 48000
SPF = SR // FPS                          # 1600 samples per frame
A_END, B_START, B_END = 177, 304, 1692   # src[0,177) + freeze176 x3 + src[304,1692)
PAD = 3
SHIFT = (B_START - (A_END + PAD)) / FPS  # 4.1333 s

def db2a(d): return 10 ** (d / 20)
def ease_in_quad(x): return x * x
def ease_out_cubic(x): return 1 - (1 - x) ** 3

# ------------------------------------------------------------------ video fx (source frame numbers)
def _raw_shake(f):
    ph = np.random.default_rng(7).uniform(0, 2 * np.pi, 6); t = f / FPS
    sx = sum(math.sin(2 * math.pi * fr * t + ph[i]) for i, fr in enumerate((7, 11, 13)))
    sy = sum(math.sin(2 * math.pi * fr * t + ph[3 + i]) for i, fr in enumerate((7, 11, 13)))
    return sx, sy
_NX = max(abs(_raw_shake(f)[0]) for f in range(30, 58)); _NY = max(abs(_raw_shake(f)[1]) for f in range(30, 58))
def shake_xy(f):
    """sum of sines 7/11/13 Hz, seed 7; amplitude envelope 0 -> 6 px over frames 30..57 (offset never exceeds it)"""
    if f < 30: return 0.0, 0.0
    amp = 6.0 * (f - 30) / 27; sx, sy = _raw_shake(f)
    return amp * sx / _NX, amp * sy / _NY

def zoom_matrix(z, ax, ay, dx=0.0, dy=0.0):
    return np.array([[z, 0, ax - z * ax + dx], [0, z, ay - z * ay + dy]], np.float64)

def fix1_matrix(f):
    z = 1.0 + 0.04 * ease_in_quad(f / 57)
    dx, dy = shake_xy(f)
    return zoom_matrix(z, 540, 330, dx, dy)

def fix3_matrix(f):
    z = 1.0 + 0.05 * ease_out_cubic((f - 823) / 40)
    return zoom_matrix(z, 540, 960)

def warp(img, M):
    if np.allclose(M, [[1, 0, 0], [0, 1, 0]]): return img
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)

def _lut(pts):
    xs, ys = zip(*pts); c = PchipInterpolator(xs, ys)
    return np.clip(c(np.arange(256)), 0, 255).astype(np.float32)
LUT_R = _lut([(0, 0), (128, 104), (255, 255)])
LUT_G = _lut([(0, 0), (128, 118), (255, 255)])
LUT_B = _lut([(0, 14), (128, 146), (255, 255)])

def grade_cold(img):
    r, g, b = LUT_R[img[..., 0]], LUT_G[img[..., 1]], LUT_B[img[..., 2]]
    out = np.stack([r, g, b], -1)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    out = y[..., None] + 0.75 * (out - y[..., None])
    return out   # float 0..255; white (255,255,255) stays 255

TEXT = {}
def overlay(f):
    if 1515 <= f <= 1573: key, f0 = "Davomi bor", 1515
    elif 1574 <= f <= 1691: key, f0 = "Obuna boʻling", 1574
    else: return None
    if key not in TEXT: TEXT[key] = V1.text_sprite(key, 96, V1.CREAM, maxw=880)
    return TEXT[key], min(1.0, (f - f0 + 1) / 6)

def process(f, img):
    """img uint8 RGB source frame f -> processed uint8"""
    if f <= 57:
        img = warp(img, fix1_matrix(f))
        if f in (10, 11, 33, 47, 48): img = np.clip(img.astype(np.float32) * 0.78 + 0.5, 0, 255).astype(np.uint8)
    if 823 <= f <= 863:
        z = warp(img, fix3_matrix(f))
        k = min(1.0, (f - 822) / 7)                      # ramp in over 823..829, hard cut at 864
        out = z.astype(np.float32) * (1 - k) + grade_cold(z) * k
        if f in (826, 831, 832): out *= 0.70
        img = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    ov = overlay(f)
    if ov:
        spr, alpha = ov
        fl = img.astype(np.float32) / 255
        V1.blit(fl, spr, W / 2, V1.TOP_Y, alpha=alpha)
        img = np.clip(fl * 255 + 0.5, 0, 255).astype(np.uint8)
    return img

def render_video(src, out):
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                            '-profile:v', 'high', '-r', str(FPS), '-fps_mode', 'cfr', out], stdin=subprocess.PIPE)
    n_out = 0; fsz = W * H * 3
    for f in range(B_END):
        buf = dec.stdout.read(fsz)
        if len(buf) < fsz: raise SystemExit(f'source ended at frame {f}')
        if f < A_END or f >= B_START:
            img = process(f, np.frombuffer(buf, np.uint8).reshape(H, W, 3))
            b = img.tobytes(); enc.stdin.write(b); n_out += 1
            if f == A_END - 1:
                for _ in range(PAD): enc.stdin.write(b); n_out += 1      # freeze frame 176 x3
    dec.kill(); enc.stdin.close(); enc.wait()
    print('video frames written', n_out)

# ------------------------------------------------------------------ audio
def lp(x, fc, order=4): return sosfilt(butter(order, fc, 'low', fs=SR, output='sos'), x)
def hp(x, fc, order=2): return sosfilt(butter(order, fc, 'high', fs=SR, output='sos'), x)

def sweep_hit(f0, f1, tau, length, peak_db):
    n = int(length * SR); t = np.arange(n) / SR
    fr = f0 * (f1 / f0) ** (t / length); ph = 2 * np.pi * np.cumsum(fr) / SR
    y = np.sin(ph) * np.exp(-t / tau)
    y *= np.minimum(1, t / 0.003)                         # 3 ms attack, no step
    y[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    return y / np.abs(y).max() * db2a(peak_db)

def impact_click(peak_db=-20):
    n = int(0.012 * SR); t = np.arange(n) / SR
    y = np.random.default_rng(7).standard_normal(n) * np.exp(-t / 0.0025)
    y = lp(y, 1500); y[:15] *= np.linspace(0, 1, 15); y[-48:] *= np.linspace(1, 0, 48)
    return y / np.abs(y).max() * db2a(peak_db)

def rumble():
    n = int(1.933 * SR); t = np.arange(n) / SR; r = np.random.default_rng(7)
    brown = hp(np.cumsum(r.standard_normal(n + SR)), 20)[SR:]
    brown = lp(brown, 110); brown /= np.sqrt(np.mean(brown ** 2))
    sine = np.sin(2 * np.pi * 41 * t) * np.sqrt(2)          # unit RMS
    y = (brown + sine) / np.sqrt(2)
    y *= db2a(np.linspace(-42, -24, n))                    # RMS level ramp -42 -> -24 dBFS
    y[:int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))
    y[-int(0.030 * SR):] *= np.linspace(1, 0, int(0.030 * SR))   # 30 ms fade-out
    return y

def build_audio(src_mp4, out_wav, report):
    raw = os.path.join(os.path.dirname(out_wav), 'src_audio.wav')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src_mp4, '-vn', '-ac', '2', '-ar', str(SR), '-c:a', 'pcm_f32le', raw], check=True)
    x, sr = sf.read(raw); assert sr == SR
    x = x[:1758 * SPF]
    voice = x.mean(1)                                       # source mix = voice proxy for the level rule
    events = {"rumble": (0.0, rumble()), "impact": (1.92, sweep_hit(72, 36, 0.22, 0.7, -9)),
              "impact_click": (1.92, impact_click(-20)), "boom": (27.44, sweep_hit(55, 28, 0.55, 1.3, -8))}
    # SFX rule (audio_master): voiced = inside the narration's words (v1 timeline). In every voiced 300 ms window the
    # SFX speech-band energy (>= 120 Hz) stays >= 12 dB below the voice, and under speech the SFX are sub-bass only.
    words = json.load(open(os.path.join(HERE, '..', '..', 'src', 'timeline.json')))['words']
    vmask = np.zeros(len(voice), bool)
    for w in words: vmask[int(w['start'] * SR):int(w['end'] * SR)] = True
    def rms(a): return np.sqrt(np.mean(a ** 2)) + 1e-12
    def hpf(a): return sosfilt(butter(4, 120, 'high', fs=SR, output='sos'), a)
    trims = {}
    for k, (t0, y) in events.items():
        i0 = int(round(t0 * SR)); w = int(0.3 * SR); band = hpf(np.concatenate([y, np.zeros(w)]))[:len(y)]
        worst_band = worst_full = 99.0; sub_share = []
        for s0 in range(0, len(y), int(0.05 * SR)):
            m = vmask[i0 + s0:i0 + s0 + w][:len(y[s0:s0 + w])]
            if m.sum() < 0.05 * SR: continue
            v = rms(voice[i0 + s0:i0 + s0 + w][:len(m)][m]); fb = rms(y[s0:s0 + w][m]); bb = rms(band[s0:s0 + w][m])
            worst_band = min(worst_band, 20 * np.log10(v / bb)); worst_full = min(worst_full, 20 * np.log10(v / fb))
            sub_share.append(1 - (bb / fb) ** 2)
        trim = min(0.0, worst_band - 12.0) if worst_band < 99 else 0.0
        trims[k] = {"voiced": bool(worst_band < 99), "speech_band_margin_db": round(float(worst_band), 1) if worst_band < 99 else None,
                    "full_band_margin_db": round(float(worst_full), 1) if worst_full < 99 else None,
                    "sub_bass_share_under_speech": round(float(min(sub_share)), 3) if sub_share else None,
                    "trim_db": round(float(trim), 1)}
    mix = x.copy()
    for k, (t0, y) in events.items():
        i0 = int(round(t0 * SR)); g = db2a(trims[k]['trim_db'])
        mix[i0:i0 + len(y)] += (y * g)[:, None]
    # cut: A + room tone pad + B, 8 ms crossfades at both joins, 50 ms fade-out at the end
    xf = int(0.008 * SR)
    A = mix[:A_END * SPF].copy(); B = mix[B_START * SPF:B_END * SPF].copy()
    A[-xf:] *= np.linspace(1, 0, xf)[:, None]; B[:xf] *= np.linspace(0, 1, xf)[:, None]
    out = np.concatenate([A, np.zeros((PAD * SPF, 2)), B])
    # room tone: quiet part of source 5.80-5.90 s (5.86-5.90; 5.80-5.83 is the decaying vowel of «Yetti»), crossfade-looped
    rt_src = mix[int(5.86 * SR):int(5.90 * SR)]; need = PAD * SPF + 2 * xf; L = len(rt_src); ov = int(0.008 * SR)
    rt = np.zeros((need + L, 2)); pos = 0; win = np.ones(L); win[:ov] = np.linspace(0, 1, ov); win[-ov:] = np.linspace(1, 0, ov)
    while pos < need: rt[pos:pos + L] += rt_src * win[:, None]; pos += L - ov
    rt = rt[:need]; rt[:xf] *= np.linspace(0, 1, xf)[:, None]; rt[-xf:] *= np.linspace(1, 0, xf)[:, None]
    j0 = A_END * SPF - xf; out[j0:j0 + need] += rt
    out[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))[:, None]
    assert len(out) == (A_END + PAD + B_END - B_START) * SPF
    pre = out_wav.replace('.wav', '_prenorm.wav'); sf.write(pre, out.astype(np.float32), SR, subtype='FLOAT')
    # loudnorm, 2 passes (TP target -2.0 leaves 0.5 dB for AAC overshoot; delivered TP must be <= -1.5 dBTP)
    p1 = subprocess.run(['ffmpeg', '-hide_banner', '-i', pre, '-af', 'loudnorm=I=-14:TP=-2.0:LRA=7:print_format=json', '-f', 'null', '-'],
                        capture_output=True, text=True).stderr
    j = json.loads(p1[p1.rindex('{'):p1.rindex('}') + 1])
    af = (f"loudnorm=I=-14:TP=-2.0:LRA=7:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true:print_format=json")
    p2 = subprocess.run(['ffmpeg', '-hide_banner', '-y', '-i', pre, '-af', af, '-ar', str(SR), '-c:a', 'pcm_f32le', out_wav],
                        capture_output=True, text=True).stderr
    j2 = json.loads(p2[p2.rindex('{'):p2.rindex('}') + 1])
    y, _ = sf.read(out_wav)
    if len(y) != len(out):            # loudnorm may resample internally; keep the exact length
        y = y[:len(out)] if len(y) > len(out) else np.concatenate([y, np.zeros((len(out) - len(y), 2))])
        sf.write(out_wav, y.astype(np.float32), SR, subtype='FLOAT')
    json.dump({"sfx_trims": trims, "loudnorm_pass1": j, "loudnorm_pass2": j2}, open(report, 'w'), indent=1)
    print('trims', trims); print('loudnorm', j2.get('normalization_type'), j2.get('output_i'), j2.get('output_tp'))

if __name__ == '__main__':
    src, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    build_audio(src, os.path.join(outdir, 'audio_v2.wav'), os.path.join(outdir, 'audio_report.json'))
    render_video(src, os.path.join(outdir, 'video_v2.mp4'))
    final = os.path.join(outdir, '..', 'galati_ishlar_teskari_dunyo_v2.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.join(outdir, 'video_v2.mp4'), '-i', os.path.join(outdir, 'audio_v2.wav'),
                    '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ar', str(SR), '-ac', '2',
                    '-movflags', '+faststart', final], check=True)
    print('wrote', os.path.abspath(final))
