# «Teskari dunyo» v3 = v2 effects on the v1 source, with
#  - the cut moved to the end of the full sentence «...Yetti umrida birinchi marta vafli yedi.» (only «Doniyor hayron qoldi:» is removed)
#  - «doʻstingizga» shown 3 frames later (on its spoken onset): «yoqtiradigan» held 3 more frames
import os, sys, json, subprocess
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fix_v2 as F

W, H, FPS, SR, SPF = F.W, F.H, F.FPS, F.SR, F.SPF
A_END, B_START, B_END = 250, 304, 1692        # src[0,250) + src[304,1692)
SHIFT_FR = B_START - A_END                     # 54 frames = 1.8 s
# subtitle band patch: dst source frame <- band of this source frame
SUB_PATCH = {1647: 1646, 1648: 1646, 1649: 1646, 1650: 1647, 1651: 1648}
BAND = (100, 1300, 980, 1490)                  # x0, y0, x1, y1 (union of both words + shadow)
def band_mask(feather=18):
    m = np.zeros((H, W), np.float32); x0, y0, x1, y1 = BAND
    m[y0:y1, x0:x1] = 1
    import cv2
    return cv2.GaussianBlur(m, (0, 0), feather / 2.5)[..., None]
MASK = band_mask()

def render_video(src, out):
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                            '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                            '-profile:v', 'high', '-r', str(FPS), '-fps_mode', 'cfr', out], stdin=subprocess.PIPE)
    keep_raw = set(SUB_PATCH.values()); raw = {}; n_out = 0; fsz = W * H * 3
    for f in range(B_END):
        buf = dec.stdout.read(fsz)
        if len(buf) < fsz: raise SystemExit(f'source ended at frame {f}')
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        if f in keep_raw: raw[f] = img.copy()
        if f in SUB_PATCH:
            s = raw[SUB_PATCH[f]].astype(np.float32)
            img = np.clip(img.astype(np.float32) * (1 - MASK) + s * MASK + 0.5, 0, 255).astype(np.uint8)
        if f < A_END or f >= B_START:
            enc.stdin.write(F.process(f, img).tobytes()); n_out += 1
    dec.kill(); enc.stdin.close(); enc.wait()
    print('video frames written', n_out)

def build_audio(src_mp4, out_wav, report):
    raw = os.path.join(os.path.dirname(out_wav), 'src_audio.wav')
    if not os.path.exists(raw):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', src_mp4, '-vn', '-ac', '2', '-ar', str(SR), '-c:a', 'pcm_f32le', raw], check=True)
    x, sr = sf.read(raw); x = x[:1758 * SPF]
    events = {"rumble": (0.0, F.rumble()), "impact": (1.92, F.sweep_hit(72, 36, 0.22, 0.7, -9)),
              "impact_click": (1.92, F.impact_click(-20)), "boom": (27.44, F.sweep_hit(55, 28, 0.55, 1.3, -8))}
    mix = x.copy()
    for k, (t0, y) in events.items():
        i0 = int(round(t0 * SR)); mix[i0:i0 + len(y)] += y[:, None]
    # one join, true 8 ms crossfade centred on the cut (both sides are pause: «yedi.» ended 7.90 s, «Uchtasini» starts 10.15 s)
    h = int(0.004 * SR); a, b = A_END * SPF, B_START * SPF
    fo = np.linspace(1, 0, 2 * h)[:, None]
    cross = mix[a - h:a + h] * fo + mix[b - h:b + h] * (1 - fo)
    out = np.concatenate([mix[:a - h], cross, mix[b + h:B_END * SPF]])
    out[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))[:, None]
    assert len(out) == (A_END + B_END - B_START) * SPF
    pre = out_wav.replace('.wav', '_prenorm.wav'); sf.write(pre, out.astype(np.float32), SR, subtype='FLOAT')
    p1 = subprocess.run(['ffmpeg', '-hide_banner', '-i', pre, '-af', 'loudnorm=I=-14:TP=-2.0:LRA=7:print_format=json', '-f', 'null', '-'],
                        capture_output=True, text=True).stderr
    j = json.loads(p1[p1.rindex('{'):p1.rindex('}') + 1])
    af = (f"loudnorm=I=-14:TP=-2.0:LRA=7:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true:print_format=json")
    p2 = subprocess.run(['ffmpeg', '-hide_banner', '-y', '-i', pre, '-af', af, '-ar', str(SR), '-c:a', 'pcm_f32le', out_wav],
                        capture_output=True, text=True).stderr
    j2 = json.loads(p2[p2.rindex('{'):p2.rindex('}') + 1])
    y, _ = sf.read(out_wav)
    if len(y) != len(out):
        y = y[:len(out)] if len(y) > len(out) else np.concatenate([y, np.zeros((len(out) - len(y), 2))])
        sf.write(out_wav, y.astype(np.float32), SR, subtype='FLOAT')
    json.dump({"loudnorm_pass1": j, "loudnorm_pass2": j2}, open(report, 'w'), indent=1)
    print('loudnorm', j2.get('normalization_type'), j2.get('output_i'), j2.get('output_tp'))

if __name__ == '__main__':
    src, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    build_audio(src, os.path.join(outdir, 'audio_v3.wav'), os.path.join(outdir, 'audio_report_v3.json'))
    render_video(src, os.path.join(outdir, 'video_v3.mp4'))
    final = os.path.join(outdir, '..', 'galati_ishlar_teskari_dunyo_v3.mp4')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', os.path.join(outdir, 'video_v3.mp4'), '-i', os.path.join(outdir, 'audio_v3.wav'),
                    '-map', '0:v', '-map', '1:a', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ar', str(SR), '-ac', '2',
                    '-movflags', '+faststart', final], check=True)
    print('wrote', os.path.abspath(final))
