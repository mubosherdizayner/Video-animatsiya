"""QA for the final MP4 — every check from the brief, automated where possible + a visual contact sheet."""
import json, sys, os, subprocess
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R

BD = os.environ["BUILD_DIR"]; MP4 = sys.argv[1]; OUT = sys.argv[2]
tl = R.tl; FPS = R.FPS; W, H = R.W, R.H
res = []
def check(name, ok, detail):
    res.append({"check": name, "pass": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail), flush=True)

def frame_at(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", MP4, "-vf", f"select=eq(n\\,{f})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255
def mse(a, b, rows=(600, 1250)): return float(np.mean((a[rows[0]:rows[1]] - b[rows[0]:rows[1]]) ** 2))
def base(sid, f, name): return R.camera(sid, f).render(name)

# ---- 0. container / stream format and duration
pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", MP4], capture_output=True, check=True).stdout)
v = next(s for s in pr["streams"] if s["codec_type"] == "video"); a = next(s for s in pr["streams"] if s["codec_type"] == "audio")
fmt_ok = (v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p" and v["width"] == 1080 and v["height"] == 1920 and v["r_frame_rate"] == "30/1" and a["codec_name"] == "aac")
check("format mp4/h264/yuv420p/1080x1920/30fps/aac", fmt_ok and pr["format"]["format_name"].startswith("mov,mp4"),
      f'{v["codec_name"]} {v["pix_fmt"]} {v["width"]}x{v["height"]} {v["r_frame_rate"]} {a["codec_name"]} {a.get("sample_rate")}Hz')
vdur = int(v["nb_frames"]) / FPS; adur = float(a["duration"]); voice_dur = tl["duration"]
check("video duration == processed voice track", abs(vdur - voice_dur) <= 1 / FPS and abs(adur - voice_dur) <= 1 / FPS + 0.03,
      f"video {vdur:.3f}s ({v['nb_frames']} frames), audio {adur:.3f}s, processed voice {voice_dur:.3f}s")

# ---- 1. leading silence + inserted gaps
vo = np.fromfile(os.path.join(BD, "voice_proc.f32"), np.float32); SR = 48000
check("voice-over leading silence <= 0.3 s (trim rule)", tl["first_sound_orig"] <= 0.3, f"first sound at {tl['first_sound_orig']}s, trim applied {tl['trim']}s")
for (g0, g1), sid in zip(tl["gaps"], (5, 20)):
    seg = vo[int(round(g0 * SR)) + 200:int(round(g1 * SR)) - 200]
    s = R.SC[sid]
    ok = abs((g1 - g0) - 1.8) < 1e-3 and np.abs(seg).max() < 1e-6 and s["f0"] == R.fr(g0) and s["f1"] == R.fr(g1) and s["f1"] - s["f0"] == 54
    check(f"1.8 s silence inserted; scene {sid} fills exactly the gap", ok,
          f"gap {g0:.3f}-{g1:.3f}s ({g1-g0:.3f}s, peak {np.abs(seg).max():.1e}); scene {sid} frames {s['f0']}-{s['f1']-1} ({s['f1']-s['f0']} frames)")

# ---- 2. scene changes and word sync (timeline level, <= 1 frame)
worst = 0
for s in tl["scenes"]:
    if s["sound_only"] or s["id"] == 1: continue
    w0 = next(w for w in tl["words"] if w["scene"] == s["id"])
    worst = max(worst, abs(R.SC[s["id"]]["f0"] - w0["t"] * FPS))
check("scene changes on the first word of each sentence (<= 1 frame)", worst <= 1.0, f"max offset {worst:.2f} frames")
worst = max(abs(on - w["t"] * FPS) for (on, off, txt, k), w in zip(R.SUBS, tl["words"]))
check("each subtitle word appears when spoken (<= 1 frame)", worst <= 1.0, f"max offset {worst:.2f} frames over {len(R.SUBS)} words")
bad = [txt for on, off, txt, k in R.SUBS if any(f in R.GAP_FRAMES for f in range(on, off))]
check("no subtitle during sound-only scenes", not bad, f"words overlapping gaps: {bad}")

# ---- 3. hook frame 0
f0 = frame_at(0); f3 = frame_at(3)
ref = base(1, 0, "k01")
hook_band = f0[360:560, 100:980]; white_px = float(np.mean((hook_band.min(2) > 0.92)))
moving = float(np.mean(np.abs(f0[700:1250] - f3[700:1250])))
check("frame 0.0 s shows k01 + moving beams/rain + hook text", mse(f0, ref) < 0.01 and white_px > 0.03 and moving > 0.01,
      f"mse vs k01 {mse(f0, ref):.4f}, hook white pixels {white_px:.3f}, motion f0->f3 {moving:.4f}")
# ---- 4. lightning at 0.4 s
whites = [float(frame_at(f)[700:1250].mean()) for f in (12, 13)]
fl = []
for f in range(14, 20):
    fr_ = frame_at(f); fl.append((f, mse(fr_, base(1, f, "k01_flash")) < mse(fr_, base(1, f, "k01"))))
flash_frames = [f for f, isf in fl if isf]
check("lightning at 0.4 s: 2 white frames then k01_flash ~0.15 s", min(whites) > 0.85 and flash_frames == [14, 15, 16, 17, 18],
      f"white frames 12,13 mean {whites[0]:.2f},{whites[1]:.2f}; k01_flash on frames {flash_frames} ({len(flash_frames)/FPS:.3f}s, from {14/FPS:.3f}s)")
# ---- 5. internal cuts
for ev, sid, a_, b_, word in (("cut_k13b", 13, "k13a", "k13b", "«Faqat"), ("cut_k15b", 15, "k15a", "k15b", "«Yo'q.")):
    F = R.fr(tl["events"][ev]); x, y = frame_at(F - 1), frame_at(F)
    ok = mse(x, base(sid, F - 1, a_)) < mse(x, base(sid, F - 1, b_)) and mse(y, base(sid, F, b_)) < mse(y, base(sid, F, a_))
    check(f"cut to {b_} exactly on {word}", ok and abs(F - tl["events"][ev] * FPS) <= 0.5,
          f"word onset {tl['events'][ev]:.3f}s = frame {tl['events'][ev]*FPS:.2f}; cut at frame {F}")
# ---- 6. voice clearly audible over sfx
out = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(__file__), "levels.py"), BD], capture_output=True, text=True).stdout
margin = float(out.strip().splitlines()[-1].split(":")[1].split()[0])
lufs = subprocess.run(["ffmpeg", "-nostats", "-i", MP4, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
I = float(lufs.split("Integrated loudness:")[1].split("I:")[1].split("LUFS")[0]); TP = float(lufs.split("True peak:")[1].split("Peak:")[1].split("dBFS")[0])
check("voice clearly audible over sfx", margin >= 12, f"voice speech RMS is >= {margin} dB above sfx under every spoken scene; final {I} LUFS, true peak {TP} dBFS")
# A/V sync: final AAC audio vs the mix master
mix = np.fromfile(os.path.join(BD, "mix.f32"), np.float32).reshape(-1, 2)[:, 0]
fin = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", MP4, "-f", "f32le", "-ac", "2", "-ar", "48000", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2)[:, 0]
seg = slice(int(10 * SR), int(16 * SR)); lags = range(-960, 961, 4)
xc = [np.dot(mix[seg], fin[seg.start + l:seg.stop + l]) for l in lags]; lag = list(lags)[int(np.argmax(xc))]
check("audio/video sync (final audio vs master)", abs(lag) <= 160, f"offset {lag/SR*1000:.1f} ms")
# ---- 7. subtitles inside frame / safe zone
boxes = []
for on, off, txt, k in R.SUBS:
    spr = R.text_sprite(txt, 124, R.YEL if k else (1, 1, 1), 6, R.SUB_MAXW); al = spr[..., 3] > 0.5
    ys, xs = np.where(al); h_, w_ = spr.shape[:2]
    boxes.append((W / 2 - w_ / 2 + xs.min(), R.SUB_Y - h_ / 2 + ys.min(), W / 2 - w_ / 2 + xs.max(), R.SUB_Y - h_ / 2 + ys.max(), txt))
x0 = min(b[0] for b in boxes); x1 = max(b[2] for b in boxes); y0 = min(b[1] for b in boxes); y1 = max(b[3] for b in boxes)
check("no subtitle outside the frame (safe zone x 120-960, y < 1500)", x0 >= 120 and x1 <= 960 and y1 <= 1500 and y0 >= 1100,
      f"union of subtitle glyph boxes x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f}")
# ---- 8. scene 16 plane on jo'nating ; scene 23 click + Davomi bor
F = R.fr(tl["events"]["jonating"]); a_, b_ = frame_at(F - 1), frame_at(F)
cam = R.camera(16, F); ax, ay = cam.fwd(0.168, 0.362); ax, ay = int(ax), int(ay)
roi = (slice(max(0, ay - 150), ay + 60), slice(max(0, ax - 110), ax + 110))
pre = frame_at(F - 2); before = float(np.mean(np.abs(a_[roi] - pre[roi]).max(2) > 0.25)); appear = float(np.mean(np.abs(b_[roi] - a_[roi]).max(2) > 0.25)); yel = float(np.mean((np.abs(b_[roi][..., 0] - 0.95) < 0.12) & (np.abs(b_[roi][..., 1] - 0.76) < 0.12) & (b_[roi][..., 2] < 0.5)))
check("scene 16: paper plane appears on jo'nating at the radio antenna", appear > 0.03 and before < 0.01 and yel > 0.002 and abs(F - tl["events"]["jonating"] * FPS) <= 0.5 and R.SCENE_OF[F] == 16,
      f"word onset frame {tl['events']['jonating']*FPS:.2f}, plane appears frame {F} at antenna ({ax},{ay}); changed px before {before:.3f} / on the word {appear:.3f}, yellow-outline px {yel:.3f}")
Fd = R.fr(tl["events"]["davomi"]); last = frame_at(R.NF - 1)
band = last[780:980, 150:930]; txt_px = float(np.mean(band.min(2) > 0.92))
check("scene 23: click exactly on Davomi, 'Davomi bor' visible to the end", R.SC[23]["f0"] == Fd and txt_px > 0.05 and float(last[200:600].mean()) < 0.02,
      f"Davomi onset {tl['events']['davomi']:.3f}s = frame {tl['events']['davomi']*FPS:.2f}; scene 23 + click at frame {Fd}; last frame text px {txt_px:.3f}, background black")

# ---- 9. four timestamps: frame + subtitle + scene vs spoken word (visual sheet)
picks = [w for w in tl["words"] if w["text"] in ("Sardorni", "«Qochdik!»", "yigirma", "tirik.")]
tiles = []
for w in picks:
    t = (w["t"] + w["t_end"]) / 2; f = int(t * FPS); img = frame_at(f)
    rend = R.render(f).astype(np.float32) / 255
    sub_err = float(np.mean(np.abs(img[1240:1440] - rend[1240:1440])))
    exp_scene = w["scene"]; ok = R.SCENE_OF[f] == exp_scene and sub_err < 0.03
    check(f"t={t:.2f}s: spoken '{w['text']}' -> scene {R.SCENE_OF[f]} + subtitle '{R.disp(w['text'])}'", ok, f"expected scene {exp_scene}; subtitle band diff vs reference {sub_err:.4f}")
    tiles.append((Image.fromarray((img * 255).astype(np.uint8)), f"t={t:.2f}s  word: {w['text']}  scene {exp_scene}"))
# visual sheet: 4 timestamps + key moments
extra = [(0, "0.0s hook"), (12, "0.40s white"), (15, "0.50s k01_flash"), (R.SC[5]["f0"] + 20, "scene 5 gap"), (R.fr(tl["events"]["cut_k13b"]), "k13b on Faqat"),
         (R.fr(tl["events"]["cut_k15b"]), "k15b on Yo'q"), (R.fr(tl["events"]["jonating"]) + 4, "plane"), (R.SC[20]["f0"] + 5, "scene 20 sparks"), (Fd, "Davomi click"), (R.NF - 1, "last frame")]
for f, lab in extra: tiles.append((Image.fromarray((frame_at(f) * 255).astype(np.uint8)), lab))
tw, th = 270, 480; cols = 7; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (tw * cols, (th + 24) * rows), "white"); d = ImageDraw.Draw(sheet)
for i, (im, lab) in enumerate(tiles):
    x, y = (i % cols) * tw, (i // cols) * (th + 24); sheet.paste(im.resize((tw, th)), (x, y)); d.text((x + 3, y + th + 5), lab, fill="black")
sheet.save(os.path.join(OUT, "qa_sheet.jpg"), quality=88)
json.dump(res, open(os.path.join(OUT, "qa_results.json"), "w"), ensure_ascii=False, indent=1)
print("ALL PASS" if all(r["pass"] for r in res) else "SOME FAILED", sum(r["pass"] for r in res), "/", len(res))
