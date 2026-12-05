"""QA for 2027_yil.mp4: every check from the brief, results to build/qa_results.json."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
import make as M

MP4, VOICE = f"{M.ROOT}/2027_yil.mp4", f"{M.ROOT}/voice.mp3"
def probe(path, sel, entry, extra=()):
    return subprocess.run(["ffprobe", "-v", "error", *extra, "-select_streams", sel, "-show_entries", f"stream={entry}",
                           "-of", "default=nw=1:nk=1", path], capture_output=True, text=True).stdout.split()
def decode(w, h, keep=lambda n: True):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", MP4, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE); out, n = {}, 0
    while (b := p.stdout.read(w * h * 3)):
        if keep(n): out[n] = np.frombuffer(b, np.uint8).reshape(h, w, 3)
        n += 1
    p.wait(); return out, n
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(np.mean((a.astype(float) - b.astype(float)) ** 2), 1e-9))
R = {}

# 1-2. four timestamps (frame 0 included): decoded frame must be the rendered frame for that word, not a neighbour
picks = [0.0, M.wt(6, "yiling", .1), M.wt(11, "hayron", .1), M.wt(13, "repost", .1)]
need = {round(t * M.FPS) for t in picks} | {round(M.wt(s, w, .2) * M.FPS) for s, w in ((11, "hayron"), (12, "tashla"), (13, "repost"))} | {M.NF - 1}
pans = set().union(*(range(*M.frange(i)) for i in (4, 10, 12)))
full, n_frames = decode(M.W, M.H, lambda n: n in need or n in pans)
rows = []
for t in picks:
    n = round(t * M.FPS); ref = {k: M.frame(k) for k in (n - 1, n, n + 1) if 0 <= k < M.NF}
    best = max(ref, key=lambda k: psnr(full[n], ref[k])); w = next(x for x in M.TIM["words"] if x["f"] <= n < x["f_end"])
    sid = max(i for i in M.IDS if M.START[i] <= n)
    rows.append(dict(t=round(t, 3), frame=n, word=w["show"], scene=sid, scene_has_word=w["scene"] == sid,
                     psnr_db=round(psnr(full[n], ref[n]), 1), best_match=best, ok=best == n and w["scene"] == sid))
R["timestamps"] = rows
Image.fromarray(np.hstack([full[r["frame"]] for r in rows])).resize((4 * 360, 640)).save(f"{M.OUT}/qa_frames.jpg", quality=90)
R["hook_frame0"] = dict(text=M.SCN[1]["on_screen_text"], subtitle=M.TIM["words"][0]["show"], ok=rows[0]["ok"])

# 3. duration
vdur = float(probe(MP4, "v:0", "duration")[0]); adur = float(probe(VOICE, "a:0", "duration")[0]); mdur = float(probe(MP4, "a:0", "duration")[0])
R["duration"] = dict(video=vdur, mp4_audio=mdur, voice=adur, ok=abs(vdur - adur) < 1 / M.FPS and abs(mdur - adur) < 1 / M.FPS)

# 4. voice over sfx: worst 1 s window while the voice speaks
raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", VOICE, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout
v = np.frombuffer(raw, np.float32); s = np.load(f"{M.OUT}/sfx_stem.npy").mean(1)[:len(v)]; win = 48000
ratios = [20 * np.log10((np.sqrt((s[k:k + win] ** 2).mean()) + 1e-9) / np.sqrt((v[k:k + win] ** 2).mean()))
          for k in range(0, len(v) - win, win // 4) if np.sqrt((v[k:k + win] ** 2).mean()) > .03]
R["voice_over_sfx"] = dict(worst_sfx_minus_voice_db=round(max(ratios), 1), ok=bool(max(ratios) < -12))

# 5. subtitles inside frame and above bottom UI
bad = []
for w in M.TIM["words"]:
    sw, sh = M.sub_spr(w["show"], w["key"]).size
    if not (0 < M.W / 2 - sw / 2 and M.W / 2 + sw / 2 < M.W and M.SUB_Y + sh / 2 < M.H - 300): bad.append(w["show"])
R["subtitles_in_frame"] = dict(outside=bad, ok=not bad)

# 6. cta icons visible on their words (orange accent pixels near the icon anchor)
acc = M.hexc(M.ACC) * 255; cta = []
for sid, word in ((11, "hayron"), (12, "tashla"), (13, "repost")):
    n = round(M.wt(sid, word, .2) * M.FPS); f = full[n].astype(float); top = f[:M.SUB_Y - 120]
    px = int((np.abs(top - acc).sum(2) < 60).sum()); cta.append(dict(scene=sid, word=word, frame=n, accent_px=px, ok=px > 800))
R["cta_icons"] = cta

# 7-8. frame count, no frozen/duplicated frame anywhere (joins included), smooth pans
sm, _ = decode(270, 480); small = np.stack([sm[k] for k in sorted(sm)]).astype(np.float32).mean(3)
diffs = np.abs(np.diff(small, axis=0)).mean((1, 2))
R["frames"] = dict(count=n_frames, expected=M.NF, min_consecutive_diff=round(float(diffs.min()), 3),
                   joins={i: round(float(diffs[M.START[i] - 1]), 2) for i in M.IDS[1:]}, ok=bool(n_frames == M.NF and diffs.min() > .05))
def shift(a, b):
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])); F = np.fft.fft2(a * win) * np.conj(np.fft.fft2(b * win)); c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real; y, x = np.unravel_index(c.argmax(), c.shape)
    def sub(m, p, n): l, r = m[(p - 1) % n], m[(p + 1) % n]; d = l - 2 * m[p] + r; return p + (.5 * (l - r) / d if d else 0)
    py, px = sub(c[:, x], y, c.shape[0]), sub(c[y], x, c.shape[1])
    return (px + c.shape[1] / 2) % c.shape[1] - c.shape[1] / 2, (py + c.shape[0] / 2) % c.shape[0] - c.shape[0] / 2
jit = {}
for sid in (4, 10, 12):
    a, b = M.frange(sid); g = np.stack([full[k][300:1300, 140:940] for k in range(a + 2, b - 2)]).astype(np.float32).mean(3)
    sh = np.array([shift(g[k + 1], g[k]) for k in range(len(g) - 1)])
    ex = np.array([((M.Ctx(k).cx - M.Ctx(k + 1).cx) * M.SW * M.Ctx(k).z, (M.Ctx(k).cy - M.Ctx(k + 1).cy) * M.SH * M.Ctx(k).z) for k in range(a + 2, b - 3)])
    jit[sid] = dict(mean_px_per_frame=np.round(sh.mean(0), 3).tolist(), max_dev_from_camera_path_px=round(float(np.abs(sh - ex).max()), 3))
R["pan_jitter"] = dict(scenes=jit, ok=all(j["max_dev_from_camera_path_px"] < .3 for j in jit.values()))

# 9. loop: last frame framing mirrors frame 0
c0, c1 = M.Ctx(0), M.Ctx(M.NF - 1)
R["loop"] = dict(first=(c0.cx, c0.cy, c0.z), last=(round(c1.cx, 4), round(c1.cy, 4), round(c1.z, 4)), ok=abs(c1.z - c0.z) < 1e-3)
Image.fromarray(np.hstack([full[M.NF - 1], full[0]])).resize((720, 640)).save(f"{M.OUT}/qa_loop.jpg", quality=90)

R["all_ok"] = all(x["ok"] for x in [*rows, R["hook_frame0"], R["duration"], R["voice_over_sfx"], R["subtitles_in_frame"], *cta, R["frames"], R["pan_jitter"], R["loop"]])
json.dump(R, open(f"{M.OUT}/qa_results.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
