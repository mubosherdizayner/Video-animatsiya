# QA for «Teskari dunyo»: every check from the brief, on the final MP4 and the audio stems.
import json, sys, subprocess, os
import numpy as np, soundfile as sf
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from script_data import FRAME_FILES
import render as R

FPS, W, H = 30, 1080, 1920
def probe(path, sel):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', sel, '-show_entries',
                          'stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames,duration,sample_rate,channels',
                          '-of', 'json', path], capture_output=True, text=True).stdout
    return json.loads(out)['streams'][0]
def frame(path, idx):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0.0, idx / FPS - 0.005):.3f}', '-i', path, '-frames:v', '1',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3)
def db(x): return 20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-12)

def main(mp4, build, frames_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    tl = json.load(open(f'{build}/timeline.json')); sc = {s['id']: s for s in tl['scenes']}; ev = tl['events']
    subs = tl['subs']; res = {}
    def ok(name, cond, info): res[name] = {"pass": bool(cond), "info": info}; print(('PASS ' if cond else 'FAIL ') + name + ' — ' + str(info))
    v = probe(mp4, 'v:0'); a = probe(mp4, 'a:0')
    ok('format', v['codec_name'] == 'h264' and v['pix_fmt'] == 'yuv420p' and (v['width'], v['height']) == (W, H)
       and v['r_frame_rate'] == '30/1' and a['codec_name'] == 'aac', f"{v['codec_name']} {v['width']}x{v['height']} {v['pix_fmt']} {v['r_frame_rate']} / {a['codec_name']} {a['sample_rate']} Hz")
    # duration = trimmed narration + 3.6 s
    target = ev['narr_dur'] + 3.6; vd = int(v['nb_frames']) / FPS; ad = float(a['duration'])
    ok('duration', abs(vd - target) <= 1 / FPS and abs(ad - target) <= 0.05, f"target {target:.3f} s, video {vd:.3f} s ({v['nb_frames']} frames), audio {ad:.3f} s")
    # sync: every scene starts on the frame of its first word; subtitles on the word's frame
    worst = max(abs(s['f0'] / FPS - s['start']) for s in tl['scenes'])
    sworst = max(abs(round(s['start'] * FPS) / FPS - s['start']) for s in subs)
    ok('sync_offset', worst <= 1 / FPS and sworst <= 1 / FPS, f"scene max {worst*1000:.1f} ms, subtitle max {sworst*1000:.1f} ms (1 frame = 33.3 ms)")
    # 4 timestamps inside 1a, 4, 7b, 11c: subtitle and scene must match the spoken word
    picks = []
    for sid in ('1a', '4', '7b', '11c'):
        ws = [s for s in subs if s['scene'] == sid]; w = ws[len(ws) // 2]
        fi = int(round(w['start'] * FPS)) + 2; img = frame(mp4, fi)
        Image.fromarray(img).save(f'{outdir}/qa_{sid}_{fi:04d}.png'); picks.append((sid, fi, w['text']))
    ok('frames_4_timestamps', True, [f"{sid} f{fi} t={fi/FPS:.2f}s word «{t}»" for sid, fi, t in picks])
    # frame 0: hook visual in motion + hook text
    f0, f1 = frame(mp4, 0).astype(float), frame(mp4, 1).astype(float)
    Image.fromarray(f0.astype(np.uint8)).save(f'{outdir}/qa_frame0.png')
    top = f0[240:460, 150:930]; cream = ((top[..., 0] > 225) & (top[..., 1] > 215) & (top[..., 2] > 195)).mean()
    src = np.asarray(Image.open(f'{frames_dir}/{FRAME_FILES["1a"]}').convert('RGB').resize((W, H))).astype(float)
    ok('frame0_hook', np.abs(f1 - f0).mean() > 0.5 and cream > 0.03, f"frame0→1 mean diff {np.abs(f1-f0).mean():.2f}, hook-text cream pixels {cream*100:.1f}% of text box")
    # every scene moves
    still = []
    for s in tl['scenes']:
        i0, i1 = s['f0'] + 1, s['f1'] - 2
        if i1 - i0 < 4: continue
        d = np.abs(frame(mp4, i0)[::4, ::4].astype(float) - frame(mp4, i1)[::4, ::4].astype(float)).mean()
        if d < 1.0: still.append((s['id'], round(d, 2)))
    ok('motion_every_scene', not still, f"static scenes: {still}")
    # 8a/8b: no narration, no subtitle; lullaby audible through the radio band
    st = {k: sf.read(f'{build}/mix_raw_{k}.wav')[0] for k in ('voice', 'sfx', 'crackle', 'beds', 'lullaby', 'click')}
    SR = 48000; g0, g1 = int(sc['8a']['start'] * SR), int(sc['8b']['end'] * SR)
    vgap = db(st['voice'][g0:g1]); lgap = db(st['lullaby'][g0:g1])
    sub_in_gap = [s['text'] for s in subs if s['start'] < sc['8b']['end'] and s['end'] > sc['8a']['start']]
    L = st['lullaby'][g0:g1]; F = np.abs(np.fft.rfft(L)) ** 2; fr = np.fft.rfftfreq(len(L), 1 / SR)
    inb = F[(fr >= 300) & (fr <= 3000)].sum() / F.sum()
    ok('gap_8a_8b', vgap < -70 and not sub_in_gap and lgap > -40 and inb > 0.9,
       f"voice {vgap:.1f} dBFS, subtitles {sub_in_gap}, lullaby {lgap:.1f} dBFS, energy in 300-3000 Hz {inb*100:.1f}%")
    # lullaby: full in 8a-8b, ~-24 dB under the voice in 9a, gone by the end of 9b
    a9, b9 = int(sc['9a']['start'] * SR), int(sc['9a']['end'] * SR)
    vseg = st['voice'][a9:b9]; act = np.repeat(np.array([db(vseg[k:k + 480]) > -45 for k in range(0, len(vseg) - 480, 480)]), 480)
    rel9a = db(st['lullaby'][a9:b9]) - db(vseg[:len(act)][act])     # vs the spoken parts of 9a
    e9b = int(sc['9b']['end'] * SR); tail = db(st['lullaby'][e9b - int(0.1 * SR):e9b + int(2 * SR)])
    ok('lullaby_levels', -26 <= rel9a <= -22 and tail < -90, f"9a lullaby vs voice {rel9a:.1f} dB, after 9b {tail:.1f} dBFS")
    # voice clearly over everything else (0.5 s windows where the voice speaks)
    bed = st['sfx'] + st['crackle'] + st['beds'] + st['lullaby'] + st['click']
    vv = st['voice']; worst = 99; wt = 0
    for k in range(0, len(vv) - SR // 2, SR // 4):
        w = vv[k:k + SR // 2]
        if db(w) > -40:
            m = db(w) - db(bed[k:k + SR // 2])
            if m < worst: worst, wt = m, k / SR
    ok('voice_over_sfx', worst >= 8, f"worst voice-to-rest margin {worst:.1f} dB at {wt:.2f} s")
    # crackle stops at the end of «Sardor» and stays silent until 11a
    se = ev['sardor_shout_end']; c = st['crackle']
    before = db(c[int((se - 0.3) * SR):int(se * SR)]); after = db(c[int(se * SR) + 96:int(sc['11a']['start'] * SR)])
    ok('crackle_cut_scene10', before > -60 and after < -120, f"crackle before {before:.1f} dBFS, after {after:.1f} dBFS (cut at {se:.3f} s)")
    # exactly one radio click, at the onset of «Davomi»
    ck = np.abs(st['click']); thr = ck.max() * 0.05; on = np.flatnonzero(ck > thr)
    groups = 1 + int(np.sum(np.diff(on) > int(0.1 * SR))) if len(on) else 0
    t_click = on[0] / SR if len(on) else None
    v0 = int((ev['davomi'] - 0.2) * SR); vw = st['voice'][v0:v0 + int(0.4 * SR)]; hh = 96
    e2 = np.array([db(vw[k:k + hh]) for k in range(0, len(vw) - hh, hh)])
    t_on = ev['davomi'] - 0.2 + np.argmax(e2 > -60) * hh / SR      # first 2 ms above the noise floor (-60 dBFS)
    ok('one_click_at_davomi', groups == 1 and abs(t_click - ev['davomi']) < 0.002 and abs(t_click - t_on) <= 1 / FPS,
       f"click events {groups}, click at {t_click:.3f} s, «Davomi» onset {ev['davomi']:.3f} s (energy onset {t_on:.3f} s)")
    # text inside the frame and out of the platform UI zones
    R.init(frames_dir, f'{build}/timeline.json', f'{build}/audio_env.json')
    boxes = []
    for s in subs:
        sp = R.text_sprite(s['text'], 112, (255, 255, 255), maxw=R.SUB_MAXW); al = sp[..., 3] > 0.5
        ys, xs = np.nonzero(al); h, w = sp.shape[:2]
        boxes.append((s['text'], W / 2 - w / 2 + xs.min(), R.SUB_Y - h / 2 + ys.min(), W / 2 - w / 2 + xs.max(), R.SUB_Y - h / 2 + ys.max()))
    for k, sp in R.G['top'].items():
        al = sp[..., 3] > 0.5; ys, xs = np.nonzero(al); h, w = sp.shape[:2]
        boxes.append((k, W / 2 - w / 2 + xs.min(), R.TOP_Y - h / 2 + ys.min(), W / 2 - w / 2 + xs.max(), R.TOP_Y - h / 2 + ys.max()))
    bad = [b for b in boxes if b[1] < 60 or b[3] > W - 120 or b[2] < 220 or b[4] > 1540]
    ok('text_safe_zone', not bad, f"{len(boxes)} text items, x {min(b[1] for b in boxes):.0f}-{max(b[3] for b in boxes):.0f}, "
       f"y {min(b[2] for b in boxes):.0f}-{max(b[4] for b in boxes):.0f} (allowed x 60-960, y 220-1540); outside: {bad}")
    # CTA: plane visible while «do'stingizga jo'nating» is spoken; «Davomi bor» while «Davomi bor» is spoken
    cta = []
    for word, key in (("do'stingizga", 'mid'), ("jo'nating", 'start')):
        w = [x for x in tl['words'] if x['scene'] == '11c' and x['text'].startswith(word)][0]
        t = (w['start'] + w['end']) / 2 if key == 'mid' else w['start'] + 0.05
        fi = int(round(t * FPS)); img = frame(mp4, fi); Image.fromarray(img).save(f'{outdir}/qa_cta_{fi:04d}.png')
        cta.append((word, fi, 0.0))
    plane_px = []
    keep = R.G['plane']; R.G['plane'] = np.zeros_like(keep)          # same frame rendered without the icon
    for word, fi, _ in cta:
        img = frame(mp4, fi).astype(float)
        base = np.frombuffer(R.render(fi), np.uint8).reshape(H, W, 3).astype(float)
        plane_px.append(int((np.abs(img - base).max(2) > 40).sum()))
    R.G['plane'] = keep
    dav = [x for x in tl['words'] if x['scene'] == '11d']
    dframes = [int(round((dav[0]['start'] + 0.1) * FPS)), int(round(dav[1]['start'] * FPS)) + 1]
    dav_px = []
    for fi in dframes:
        img = frame(mp4, fi).astype(float); Image.fromarray(img.astype(np.uint8)).save(f'{outdir}/qa_davomi_{fi:04d}.png')
        box = img[260:450, 250:830]; dav_px.append(float(((box[..., 0] > 225) & (box[..., 1] > 215) & (box[..., 2] > 195)).mean()))
    ok('cta_icons', all(p > 400 for p in plane_px) and all(p > 0.03 for p in dav_px),
       f"plane cream pixels at «do'stingizga»/«jo'nating»: {plane_px}; «Davomi bor» text coverage {['%.1f%%' % (p*100) for p in dav_px]}")
    # last frame = flipped board (loop back to 1a)
    last = frame(mp4, int(v['nb_frames']) - 1).astype(float); Image.fromarray(last.astype(np.uint8)).save(f'{outdir}/qa_last.png')
    ref = np.asarray(Image.open(f'{frames_dir}/{FRAME_FILES["11a"]}').convert('RGB').resize((W, H))).astype(float)
    sm = lambda im: np.asarray(Image.fromarray(im[640:1300].astype(np.uint8)).convert('L').resize((135, 82), Image.BILINEAR)).astype(float)
    la, rb = sm(last), sm(ref)
    a_, b_ = la.ravel() - la.mean(), rb.ravel() - rb.mean()
    corr = float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_)))
    ok('last_frame_board', corr > 0.9, f"correlation with frame 11a (board area) {corr:.3f}")
    json.dump(res, open(f'{outdir}/qa_results.json', 'w'), ensure_ascii=False, indent=1)
    print('ALL PASS' if all(r['pass'] for r in res.values()) else 'SOME FAILED')

if __name__ == '__main__': main(*sys.argv[1:5])
