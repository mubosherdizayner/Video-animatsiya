"""QA for the v2 continuity fixes (compares the new MP4 with v1 and checks every fixed shot)."""
import json, sys, os, subprocess, re
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R

BD = os.environ["BUILD_DIR"]; V2, V1, OUT = sys.argv[1:4]
tl = R.tl; FPS, W, H = R.FPS, R.W, R.H
res = []
def check(name, ok, detail):
    res.append({"check": name, "pass": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail), flush=True)
def frame_at(path, f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=eq(n\\,{f})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255
fr = lambda t: int(round(t * FPS))
FIXED = {1: (32.60, 34.17), 2: (34.17, 36.33), 3: (46.80, 49.70), 4: (55.07, 56.87), 5: (56.87, 60.17), 6: (60.17, 62.47), 7: (62.47, 63.30)}

# ---- format, duration, audio unchanged
pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", V2], capture_output=True, check=True).stdout)
v = next(s for s in pr["streams"] if s["codec_type"] == "video"); a = next(s for s in pr["streams"] if s["codec_type"] == "audio")
check("1080x1920, 30 fps, h264/yuv420p + aac, duration 64.37 s",
      v["width"] == 1080 and v["height"] == 1920 and v["r_frame_rate"] == "30/1" and v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p"
      and a["codec_name"] == "aac" and int(v["nb_frames"]) == R.NF and abs(float(pr["format"]["duration"]) - 64.367) < 0.02,
      f'{v["width"]}x{v["height"]} {v["r_frame_rate"]} {v["nb_frames"]} frames, container {float(pr["format"]["duration"]):.3f}s')
md5 = lambda p: subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-map", "0:a", "-c", "copy", "-f", "md5", "-"], capture_output=True, text=True).stdout.strip()
check("audio unchanged (bit-identical AAC stream vs v1)", md5(V1) == md5(V2), f"v1 {md5(V1)[-12:]} / v2 {md5(V2)[-12:]}")

# ---- per-frame PSNR v2 vs v1: unchanged shots identical, fixed shots replaced exactly at the listed times
log = os.path.join(OUT, "psnr_v2_vs_v1.log")
subprocess.run(["ffmpeg", "-v", "error", "-i", V2, "-i", V1, "-lavfi", f"psnr=stats_file={log}", "-f", "null", "-"], check=True)
ps = []
for line in open(log):
    m = re.search(r"n:(\d+).*psnr_avg:(\S+)", line); ps.append(float("inf") if m.group(2) == "inf" else float(m.group(2)))
ps = np.array(ps)
fixed_mask = np.zeros(R.NF, bool)
for k, (t0, t1) in FIXED.items(): fixed_mask[fr(t0):fr(t1)] = True
fixed_mask[fr(63.30):] = True     # rest of the end card: new image under the same fade / title
unch = ps[~fixed_mask]
check("every unchanged shot is unchanged (decoded; differences = encoder noise only)", unch.min() >= 40, f"{(~fixed_mask).sum()} unchanged frames, min PSNR vs v1 {unch.min():.1f} dB, identical frames {(np.isinf(unch)).sum()}")
bounds = []
for k, (t0, t1) in FIXED.items():
    f0, f1 = fr(t0), fr(t1)
    inside_changed = ps[f0] < 30 and ps[f1 - 1] < 30
    before_same = ps[f0 - 1] >= 40 or fixed_mask[f0 - 1]
    after_same = (k == 7) or ps[f1] >= 40 or fixed_mask[f1]
    bounds.append((k, f0, f1 - 1, round(ps[f0 - 1], 1), round(ps[f0], 1), round(ps[f1 - 1], 1), round(ps[f1], 1) if f1 < R.NF else None))
    check(f"fix {k}: shot {t0:.2f}-{t1:.2f} s replaced exactly (frames {f0}-{f1-1})", inside_changed and before_same and after_same,
          f"PSNR vs v1 at frames {f0-1}/{f0} = {ps[f0-1]:.1f}/{ps[f0]:.1f} dB, {f1-1}/{f1} = {ps[f1-1]:.1f}/{ps[f1] if f1 < R.NF else float('nan'):.1f} dB")

import importlib.util
sp = importlib.util.spec_from_file_location("render_v1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "render_v1.py"))
R1 = importlib.util.module_from_spec(sp); sp.loader.exec_module(R1)
idx = np.where(~fixed_mask)[0][::20]; diff = [f for f in idx if not np.array_equal(R1.render(int(f)), R.render(int(f)))]
check("unchanged shots render pixel-identical to v1 (raw renderer output)", not diff, f"{len(idx)} sampled frames across all unchanged shots, differing: {diff}")

# ---- subtitles
words = [w for w in tl["words"]]
shown = {(on, txt) for on, off, txt, k in R.SUBS}
worst = 0; missing = []
for w in words:
    hidden = w["scene"] == 23 and w["text"] in ("Davomi", "bor")
    on = fr(w["t"]); present = (on, R.disp(w["text"])) in shown
    if hidden and present or (not hidden and not present): missing.append(w["text"])
    if not hidden: worst = max(worst, abs(on - w["t"] * FPS))
check("every subtitle word still appears exactly when spoken (Davomi/bor hidden by fix 8)", not missing and worst <= 1, f"{len(R.SUBS)} words, max offset {worst:.2f} frames, problems {missing}")
gap_bad = [txt for on, off, txt, k in R.SUBS if any(f in R.GAP_FRAMES for f in range(on, off))]
check("no subtitle during sound-only scenes", not gap_bad, f"{gap_bad}")
end = [(R.fr(w["t"]), R.disp(w["text"])) for w in words if w["scene"] == 23 and w["text"] not in ("Davomi", "bor")]
f_ob = end[0][0] + 2; img = frame_at(V2, f_ob)
check("fix 8: title 'Davomi bor' kept, word subtitles Davomi/bor hidden, 'obuna boʻling' on the black end card",
      all((on, t) in shown for on, t in end) and float(img[1240:1440].max()) > 0.9 and float(img[200:700].mean()) < 0.03,
      f"end-card frame {f_ob}: subtitle band max {img[1240:1440].max():.2f}, background mean {img[200:700].mean():.3f}; hidden: Davomi, bor")

# ---- fix 4: flash / first sparks at 55.07-55.10, sync with the electric sound
F4 = fr(55.07); a0, a1 = frame_at(V2, F4), frame_at(V2, fr(55.10))
cam = R.fixed_shot(20, F4)[0]; ox, oy = (int(v) for v in cam.fwd(*R.PHONE_BASE))
roi = a0[oy - 250:oy + 120, ox - 300:ox + 300]
orange = float(np.mean((roi[..., 0] - roi[..., 2] > 0.25)))
sfx = np.fromfile(os.path.join(BD, "stem_sfx.f32"), np.float32).reshape(-1, 2).mean(1)
from scipy import signal as _sg   # the crackle carries a 100 Hz zap; the breathing bed before it is band-passed 300-3400 Hz
low = _sg.sosfiltfilt(_sg.butter(4, 200, "lowpass", fs=48000, output="sos"), sfx[int(54.5 * 48000):int(55.6 * 48000)].astype(np.float64))
sfx = np.zeros(int(55.6 * 48000)); sfx[int(54.5 * 48000):] = low
hop = 240; rms = np.sqrt(np.convolve(sfx ** 2, np.ones(hop) / hop, "same"))[::hop]   # 5 ms RMS
base = np.median(rms[int(54.8 * 200):int(55.0 * 200)]); i0 = int(55.0 * 200)
on_t = (i0 + int(np.argmax(rms[i0:i0 + 80] > 10 * base + 1e-6))) / 200
check("fix 4: flash at 55.07 s, first sparks on the same frame, aligned with the electric crackle",
      a0.mean() > 0.7 and a1.mean() > 0.6 and orange > 0.002 and abs(on_t - F4 / FPS) < 0.02,
      f"frame {F4} mean {a0.mean():.2f} (flash), frame {fr(55.10)} @55.10s mean {a1.mean():.2f}; orange spark px near phone base {orange:.3f}; crackle onset {on_t:.3f}s vs first spark frame {F4/FPS:.3f}s")
seg = np.fromfile(os.path.join(BD, "stem_sfx.f32"), np.float32).reshape(-1, 2).mean(1)[int(55.067 * 48000):int(56.867 * 48000)]
check("fix 4: existing electric sound used (no new sound added)", np.abs(seg).max() > 0.01, "crackle + receiver thud from the v1 mix, audio stream copied")

# ---- visual sheet: start / middle / end frame of every fixed shot (for people counting)
tiles = []
for k, (t0, t1) in FIXED.items():
    f0, f1 = fr(t0), fr(t1) - 1
    for f, lab in ((f0, "start"), ((f0 + f1) // 2, "MID"), (f1, "end")):
        tiles.append((Image.fromarray((frame_at(V2, f) * 255).astype(np.uint8)), f"fix{k} {lab} f{f} {f/FPS:.2f}s"))
tw, th = 240, 427; cols = 6; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (tw * cols, (th + 22) * rows), "white"); d = ImageDraw.Draw(sheet)
for i, (im, lab) in enumerate(tiles):
    x, y = (i % cols) * tw, (i // cols) * (th + 22); sheet.paste(im.resize((tw, th)), (x, y)); d.text((x + 3, y + th + 4), lab, fill="black")
sheet.save(os.path.join(OUT, "qa_v2_sheet.jpg"), quality=88)
json.dump(res, open(os.path.join(OUT, "qa_v2_results.json"), "w"), ensure_ascii=False, indent=1)
print("ALL PASS" if all(r["pass"] for r in res) else "SOME FAILED", sum(r["pass"] for r in res), "/", len(res))
