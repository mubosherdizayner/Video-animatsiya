# Checks for «Teskari dunyo» v3 (full-sentence cut at src 250, subtitle hold for «doʻstingizga»).
import os, sys, json, subprocess, math
import numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'src'))
import fix_v2 as F, render as V1

W, H, FPS, SR = 1080, 1920, 30, 48000
def src_of(n):            # new frame -> source frame
    return n if n < 250 else n + 54

class Frames:
    """streams the video once; keeps thumbnails, subtitle-band masks and a few full frames"""
    def __init__(self, mp4, thumbs, bands, full, lowcheck):
        p = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', mp4, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
        self.thumb, self.band, self.full, self.low = {}, {}, {}, {}; n = 0; sz = W * H * 3
        while True:
            b = p.stdout.read(sz)
            if len(b) < sz: break
            f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            if n in thumbs: self.thumb[n] = Image.fromarray(f).resize((180, 320), Image.BILINEAR)
            if n in bands: self.band[n] = f[1320:1480, 100:980].min(2) > 238
            if n in full: self.full[n] = f.copy()
            if n in lowcheck: self.low[n] = int((f[1500:].min(2) > 245).sum())
            n += 1
        p.wait(); self.n = n

def main(mp4, outdir):
    os.makedirs(outdir, exist_ok=True); res = {}
    def ok(k, c, info): res[k] = {"pass": bool(c), "info": info}; print(('PASS ' if c else 'FAIL ') + k + ' — ' + str(info))
    pr = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,sample_rate,channels',
                                    '-show_entries', 'format=duration', '-of', 'json', mp4], capture_output=True, text=True).stdout)
    v = [s for s in pr['streams'] if s['codec_type'] == 'video'][0]; a = [s for s in pr['streams'] if s['codec_type'] == 'audio'][0]
    dur = float(pr['format']['duration'])
    ok('ffprobe', v['width'] == W and v['height'] == H and v['r_frame_rate'] == '30/1' and v['avg_frame_rate'] == '30/1'
       and abs(dur - 54.6) <= 0.04 and int(v['nb_frames']) == 1638 and a['codec_name'] == 'aac' and int(a['sample_rate']) == SR and int(a['channels']) == 2,
       f"{v['width']}x{v['height']} {v['avg_frame_rate']} {v['nb_frames']} frames, duration {dur:.3f} s (video {float(v['duration']):.3f}, audio {float(a['duration']):.3f}), {a['codec_name']} {a['sample_rate']} Hz {a['channels']} ch")
    N = int(v['nb_frames'])
    def sheet_idx(t0, t1, step=None):
        n0, n1 = int(round(t0 * FPS)), min(N - 1, int(round(t1 * FPS)))
        idx = list(range(n0, n1 + 1, step or max(1, (n1 - n0) // 23)))
        if idx[-1] != n1: idx.append(n1)
        return idx
    SHEETS = (('hook', 0, 2.2, 3), ('join', 7.6, 8.9, 1), ('teskari', 25.4, 27.0, 2), ('ending', 48.2, 54.6, None), ('subfix', 53.0, 53.4, 1))
    thumbs = set(i for _, a_, b_, st in SHEETS for i in sheet_idx(a_, b_, st))
    bands = set(range(int(7.0 * FPS) - 1, int(9.6 * FPS) + 1)) | set(range(int(52.4 * FPS) - 1, N))
    zoom_n = set(range(0, 58)) | set(range(823 - 54, 864 - 54))
    fr = Frames(mp4, thumbs, bands, {1560 - 54, 1650 - 54, 1592, 1593, 1595}, zoom_n)
    def sheet(name, t0, t1, cols=6, step=None):
        idx = sheet_idx(t0, t1, step)
        w, h = 180, 320; rows = (len(idx) + cols - 1) // cols
        im = Image.new('RGB', (cols * w, rows * (h + 16)), 'white'); d = ImageDraw.Draw(im)
        for i, n in enumerate(idx):
            im.paste(fr.thumb[n], ((i % cols) * w, (i // cols) * (h + 16)))
            s = src_of(n); d.text(((i % cols) * w + 2, (i // cols) * (h + 16) + h + 2), f"{n/FPS:.2f}s n{n} s{s}", fill='black')
        im.save(f'{outdir}/sheet_{name}.jpg', quality=85); return idx
    for nm, t0, t1, st in SHEETS:
        sheet(nm, t0, t1, step=st)
    ok('contact_sheets', True, 'sheet_hook / sheet_join / sheet_teskari / sheet_ending / sheet_subfix written')
    # audio
    y = subprocess.run(['ffmpeg', '-v', 'error', '-i', mp4, '-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True).stdout
    y = np.frombuffer(y, np.float32).astype(np.float64)
    # 10 ms RMS envelope, 5 ms hop, time = window centre
    win, hop = int(0.010 * SR), int(0.005 * SR); nE = (len(y) - win) // hop
    idx = np.arange(nE)[:, None] * hop + np.arange(win)[None, :]
    e = 20 * np.log10(np.sqrt((y[idx] ** 2).mean(1)) + 1e-9); tc = lambda k: k * 0.005 + 0.005
    def onsets(t0, t1):
        """voice onsets: rises out of a pause, and syllable/word dips inside running speech"""
        out = []
        for k in range(max(12, int(t0 * 200)), min(nE - 12, int(t1 * 200))):
            rise = e[k] > -35 and e[k] - e[k - 10:k].min() >= 9 and (e[k - 1] <= -35 or e[k - 1] - e[k - 11:k - 1].min() < 9)
            dip = (e[k] == e[k - 6:k + 7].min() and e[k - 12:k].max() - e[k] >= 4 and e[k + 1:k + 13].max() - e[k] >= 4 and e[k] > -40)
            if dip:   # onset = first window after the dip that rises 3 dB
                j = k + 1
                while j < k + 12 and e[j] - e[k] < 3: j += 1
                t = tc(j)
            else: t = tc(k)
            if (rise or dip) and (not out or t - out[-1] > 0.05): out.append(round(t, 4))
        return out
    # subtitle change frames (word appears) from the subtitle band
    def sub_events(n0, n1):
        ev = []; prev = None
        for n in range(n0, n1):
            m = fr.band[n]
            if prev is not None and m.sum() > 300 and (m ^ prev).sum() > 0.3 * max(m.sum(), 1):
                if not ev or n - ev[-1] > 3: ev.append(n)          # pop-in lasts 3 frames: one event per word
            prev = m
        return ev
    sync, wide = [], []
    for name, (t0, t1), jt in (('join_1', (7.0, 9.6), 250 / FPS), ('join_end', (52.4, 54.59), 1638 / FPS)):
        evs = sub_events(int(t0 * FPS), int(t1 * FPS)); ons = onsets(t0 - 0.2, t1)
        before = [n for n in evs if n / FPS < jt]; after = [n for n in evs if n / FPS >= jt]
        for n in before[-2:] + after[:2]:
            t = n / FPS; near = min(ons, key=lambda o: abs(o - t))
            row = (name, n, round(t, 4), near, round(abs(near - t), 4))
            wide.append(row)
            if n in before[-1:] + after[:1]: sync.append(row)       # the words on each side of the cut
    worst = max(r[4] for r in sync)
    ok('sync_joins', worst <= 0.10, [f"{r[0]} subtitle n{r[1]} {r[2]}s ↔ voice onset {r[3]}s (Δ {r[4]})" for r in sync])
    res['sync_joins']['wider_context'] = [f"{r[0]} n{r[1]} {r[2]}s ↔ {r[3]}s (Δ {r[4]})" for r in wide]
    print('     wider context:', res['sync_joins']['wider_context'])
    # joins: no cut-off syllable, click or double word
    def rmsdb(a): return 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)
    j1 = j2 = 250 / FPS
    tail = rmsdb(y[int((j1 - 0.03) * SR):int(j1 * SR)]); pad = rmsdb(y[int((j1 - 0.004) * SR):int((j1 + 0.004) * SR)])
    headB = rmsdb(y[int(j2 * SR):int((j2 + 0.012) * SR)]); end = rmsdb(y[-int(0.3 * SR):])
    hpy = np.diff(y)
    def click_ratio(t):
        i = int(t * SR); loc = np.abs(hpy[i - 240:i + 240]).max(); bg = np.abs(hpy[i - 4800:i - 960]).max() + 1e-9
        return loc / bg
    cr = [round(click_ratio(t), 2) for t in (j1, j2)]
    last_a = next(n for n in range(249, 200, -1) if fr.band[n].sum() > 300)
    m_before = fr.band[last_a]
    first_b = next(n for n in range(250, 270) if fr.band[n].sum() > 300)
    m_after = fr.band[first_b]
    xor = (m_before ^ m_after).sum() / max(1, m_before.sum() + m_after.sum())
    ok('joins_clean', tail < -38 and pad < -40 and headB < -40 and end < -35 and max(cr) < 3 and xor > 0.5,
       f"A tail (after «yedi.») {tail:.1f} dBFS, crossfade {pad:.1f}, B head (before «Uchtasini») {headB:.1f}, last 0.3 s {end:.1f}; "
       f"click ratio at joins {cr}; subtitle before/after join differ {xor*100:.0f}% (n{last_a} vs n{first_b})")
    # loudness
    l = subprocess.run(['ffmpeg', '-hide_banner', '-i', mp4, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    summ = l[l.rindex('Summary:'):]
    I = float(summ.split('I:')[1].split('LUFS')[0]); TP = float(summ.split('Peak:')[1].split('dBFS')[0])
    ok('loudness', abs(I + 14) <= 0.5 and TP <= -1.5, f"I {I} LUFS, TP {TP} dBTP")
    # safe zone: exact glyph boxes of burned-in text after the zoom/shake, plus overlays
    tl = json.load(open(os.path.join(HERE, '..', '..', 'src', 'timeline.json')))
    font = lambda s: ImageFont.truetype(V1.FONT, s)
    def glyph_box(text, size, maxw):
        while max(font(size).getlength(t) for t in text.split('\n')) > maxw and size > 40: size -= 4
        f_ = font(size); asc, desc = f_.getmetrics(); lh = int((asc + desc) * 1.08); lines = text.split('\n')
        tw = int(max(f_.getlength(t) for t in lines)); pad = 40; Wd, Hd = tw + 2 * pad, lh * len(lines) + 2 * pad
        m = Image.new('L', (Wd, Hd), 0); d = ImageDraw.Draw(m)
        for i, t in enumerate(lines): d.text(((Wd - f_.getlength(t)) / 2, pad + i * lh), t, font=f_, fill=255)
        ys, xs = np.nonzero(np.asarray(m) > 127)
        return xs.min() - Wd / 2, ys.min() - Hd / 2, xs.max() - Wd / 2, ys.max() - Hd / 2
    worst_top, worst_bot, bad = 1e9, -1e9, []
    zoomed = [(n, F.fix1_matrix(n)) for n in range(0, 58)] + [(f - 54, F.fix3_matrix(f)) for f in range(823, 864)]
    for n, M in zoomed:
        s = src_of(n); boxes = []
        for w in tl['subs']:
            a0, a1 = int(round(w['start'] * FPS)), int(round(w['end'] * FPS))
            if a0 <= s < max(a1, a0 + 1): bx = glyph_box(w['text'], 112, V1.SUB_MAXW); boxes.append((bx, V1.SUB_Y))
        if s < 134: boxes.append((glyph_box("Sardor qayerda?\nJavob taxtada", 86, 880), V1.TOP_Y))
        for (x0, y0, x1, y1), cy in boxes:
            pts = np.array([[540 + x0, cy + y0, 1], [540 + x1, cy + y0, 1], [540 + x0, cy + y1, 1], [540 + x1, cy + y1, 1]]) @ M.T
            top, bot = pts[:, 1].min(), pts[:, 1].max(); worst_top = min(worst_top, top); worst_bot = max(worst_bot, bot)
            if top < 220 or bot > 1500 or pts[:, 0].min() < 0 or pts[:, 0].max() > W: bad.append((n, round(top), round(bot)))
        white_low = fr.low[n]
        if white_low > 30: bad.append((n, 'white pixels below y=1500', white_low))
    ov_box = glyph_box("Davomi bor", 96, 880); ov_box2 = glyph_box("Obuna boʻling", 96, 880)
    ov_top = V1.TOP_Y + min(ov_box[1], ov_box2[1]); ov_bot = V1.TOP_Y + max(ov_box[3], ov_box2[3])
    ok('safe_zone', not bad and ov_top >= 220 and ov_bot <= 1500,
       f"zoomed shots: text y {worst_top:.0f}-{worst_bot:.0f} (allowed 220-1500); overlays y {ov_top:.0f}-{ov_bot:.0f}; problems {bad[:5]}")
    # overlay matches the reference «Davomi bor» of source frame 1710 (region y 250-450)
    ref = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{1710/FPS - 0.005:.3f}', '-i', os.path.join(HERE, '..', '..', 'galati_ishlar_4_teskari_dunyo.mp4'),
                          '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    ref = np.frombuffer(ref, np.uint8).reshape(H, W, 3)
    def cream_box(img):
        r = img[290:450].astype(int); m = (r[..., 0] > 225) & (r[..., 1] > 215) & (r[..., 2] > 190) & (r[..., 0] - r[..., 2] < 40) & (r[..., 0] - r[..., 2] > 8)
        ys, xs = np.nonzero(m); return (int(xs.min()), int(ys.min()) + 290, int(xs.max()), int(ys.max()) + 290), int(m.sum())
    a1, a2 = fr.full[1560 - 54], fr.full[1650 - 54]
    rb, rc = cream_box(ref); nb, nc = cream_box(a1); ob, oc = cream_box(a2)
    Image.fromarray(np.concatenate([ref[230:470], a1[230:470], a2[230:470]], 0)).save(f'{outdir}/overlay_vs_ref.png')
    same = all(abs(a_ - b_) <= 2 for a_, b_ in zip(rb, nb)) and abs(rc - nc) / rc < 0.05
    ok('overlay_matches_reference', same, f"ref frame 1710 box {rb} ({rc} px) | v2 «Davomi bor» box {nb} ({nc} px) | «Obuna boʻling» box {ob}")
    # subtitle fix: «yoqtiradigan» held on new 1593-1595 (src 1647-1649), «doʻstingizga» appears on n1596 = its spoken onset
    held = [float(((fr.band[n] ^ fr.band[1592]).sum()) / max(1, fr.band[1592].sum())) for n in (1593, 1594, 1595)]
    appear = float((fr.band[1596] ^ fr.band[1595]).sum() / max(1, fr.band[1595].sum()))
    outside = float(np.abs(fr.full[1593].astype(int) - fr.full[1592].astype(int))[:1280].mean())
    on_dost = onsets(53.0, 53.4); t_sub = 1596 / FPS; near = min(on_dost, key=lambda o: abs(o - t_sub))
    ok('subtitle_fix', max(held) < 0.15 and appear > 0.5 and abs(near - t_sub) <= 1.5 / FPS,
       f"«yoqtiradigan» held n1593-1595 (diff vs n1592 {[round(h, 3) for h in held]}), «doʻstingizga» appears n1596 {t_sub:.3f}s, "
       f"voice onset {near:.3f}s (Δ {abs(near - t_sub):.3f}); mean change above the band n1592→1593 {outside:.2f}")
    json.dump(res, open(f'{outdir}/verify_results.json', 'w'), ensure_ascii=False, indent=1)
    print('ALL PASS' if all(r['pass'] for r in res.values()) else 'SOME FAILED')

if __name__ == '__main__': main(*sys.argv[1:3])
