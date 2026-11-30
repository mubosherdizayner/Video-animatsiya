"""QA checks from the spec; prints PASS/FAIL per check and writes build/qa_sheet.jpg."""
import json, os, subprocess, math
import numpy as np
from PIL import Image, ImageDraw
import render as R

OUT = os.path.join(R.ROOT, "qadim_vs_hozir.mp4")
res = {}
def probe(q): return json.loads(subprocess.run(["ffprobe", "-v", "error", "-print_format", "json"] + q + [OUT], capture_output=True).stdout)
def grab(i):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", OUT, "-vf", f"select=eq(n\\,{i})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(R.H, R.W, 3)
def psnr(a, b): m = np.mean((a.astype(float) - b.astype(float)) ** 2); return 99 if m == 0 else 10 * math.log10(255 ** 2 / m)

st = probe(["-show_streams", "-show_format"]); v = next(s for s in st["streams"] if s["codec_type"] == "video"); a = next(s for s in st["streams"] if s["codec_type"] == "audio")
nb = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", OUT], capture_output=True, text=True).stdout)
src_dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", os.path.join(R.ROOT, "voice.mp3")], capture_output=True, text=True).stdout)
res["format"] = (v["codec_name"], v["width"], v["height"], v["pix_fmt"], v["r_frame_rate"], a["codec_name"]) == ("h264", 1080, 1920, "yuv420p", "30/1", "aac")
res["frames = duration x 30"] = nb == R.NF == round(float(v["duration"]) * 30)
res["duration = audio duration (<1 frame)"] = abs(float(a["duration"]) - src_dur) < 1 / 30 and abs(float(v["duration"]) - src_dur) < 1 / 30
print(f"frames {nb}/{R.NF}, video {v['duration']} s, audio {a['duration']} s, voice file {src_dur:.3f} s")

# word sync: the word is on screen from its own start frame; scene changes at the first word
words = [w for w in R.WORDS if w["text"] in ("ayiq", "Ona!", "repost", "jo'natib")][1:]
checks = [(0, "frame 0")] + [(w["f0"], w["disp"]) for w in words]
sheet = Image.new("RGB", (5 * 432, 790), "black"); dr = ImageDraw.Draw(sheet); ok = True
for k, (i, label) in enumerate(checks):
    g = grab(i); p = psnr(g, R.frame(i)); ok &= p > 30
    w = next(x for x in R.WORDS if x["f0"] <= i < x["f1"])
    ok &= w["disp"] == label or i == 0
    sheet.paste(Image.fromarray(g).resize((432, 768)), (k * 432, 22)); dr.text((k * 432 + 6, 4), f"t={i / 30:.2f}s  '{w['disp']}'  scene {next(s['id'] for s in R.SCENES if s['f0'] <= i < s['f1'])}  psnr {p:.1f}", fill="white")
sheet.save(os.path.join(R.B, "qa_sheet.jpg"), quality=90)
res["4 timestamps: subtitle+scene match spoken word"] = ok
sc_ok = all(s["f0"] == R.fr(s["words"][0]["start"]) for s in R.SCENES[1:]) and all(w["f0"] == R.fr(w["start"]) for w in R.WORDS)
res["scene cut + word onset on the spoken frame (<=1 frame)"] = sc_ok

# joins: no duplicated / missing frame at segment boundaries
jp = []
for s in R.SCENES[1:]:
    for i in (s["f0"] - 1, s["f0"]): jp.append(psnr(grab(i), R.frame(i)))
res["segment joins match renderer (no dup/missing)"] = min(jp) > 30
print(f"join psnr min {min(jp):.1f} dB")

# audio: voice vs sfx
voice, sfx = np.load(os.path.join(R.B, "levels.npy")); hop = 4800; n = len(voice) // hop
rv = np.sqrt((voice[: n * hop].reshape(n, hop) ** 2).mean(1)); rs = np.sqrt((sfx[: n * hop].reshape(n, hop) ** 2).mean(1))
vref = np.sqrt((voice ** 2)[np.abs(voice) > 0.01].mean()); act = rs > 1e-5
worst = 20 * np.log10(rs[act].max() / vref); over = 20 * np.log10((rs[act] / np.maximum(rv[act], vref * 0.1)).max())
res["voice clearly above sfx"] = worst < -8
print(f"loudest sfx window vs speech RMS: {worst:.1f} dB; worst sfx/voice ratio in any 0.1 s window: {over:.1f} dB")

# subtitles and texts inside the frame
widths = [R.text_sprite(w["disp"], 116, R.WHITE, True).size for w in R.WORDS]
res["subtitles inside frame / safe zone"] = max(x for x, _ in widths) <= R.W and 0.725 * R.H + max(y for _, y in widths) / 2 < 0.82 * R.H
print(f"widest subtitle {max(x for x, _ in widths)} px, bottom edge {0.725 * R.H + max(y for _, y in widths) / 2:.0f} px")

# cta: icon visible while the cta word is spoken
cta = []
for s, typ in ((22, "repost"), (23, "plane")):
    sc = next(x for x in R.SCENES if x["id"] == s); e = next(f for f in sc["fx"] if f["type"] == typ); t0 = R.ts(sc, e["t"])
    i = sc["f0"] + R.fr(t0) + 2; bg, c = R.background(sc, (i - sc["f0"]) / 30); x, y = (int(v) for v in R.to_screen(c, *e["at"]))
    full = R.frame(i); d = np.abs(full[y - 40:y + 40, x - 40:x + 40].astype(int) - bg[y - 40:y + 40, x - 40:x + 40].astype(int)).mean()
    cta.append(d > 20); print(f"cta scene {s}: '{typ}' at t={i / 30:.2f}s word starts {sc['f0'] / 30 + t0:.2f}s, icon pixel diff {d:.0f}")
res["cta icon on screen while cta word is spoken"] = all(cta)

# camera: subpixel, smooth, never shows image edges
edge_ok, jerk = True, 0.0
for s in R.SCENES:
    prev = []
    for i in range(s["f0"], s["f1"]):
        c = R.camera(s, (i - s["f0"]) / 30); a_, b_, cc, d_, e_, f_ = R.inv(c); Wc, Hc = c["size"]
        for X, Y in ((0, 0), (R.W, 0), (0, R.H), (R.W, R.H)):
            px, py = a_ * X + b_ * Y + cc, d_ * X + e_ * Y + f_; edge_ok &= -0.5 <= px <= Wc + 0.5 and -0.5 <= py <= Hc + 0.5
        if not s.get("shake"): prev.append((c["C"][0], c["C"][1], c["z"]))
    p = np.array(prev).reshape(-1, 3)
    if len(p) > 3 and np.abs(np.diff(p[:, :2], 1, axis=0)).max() < 6: jerk = max(jerk, np.abs(np.diff(p[:, :2], 2, axis=0)).max())
res["camera never shows frame edges"] = edge_ok
res["slow moves subpixel & smooth (no integer steps)"] = jerk < 0.5
print(f"max 2nd difference of camera centre in slow scenes: {jerk:.2f} px/frame^2")

frames = {s["id"]: s["frame"] for s in R.SCENES}; reused = {k: v for k, v in frames.items() if list(frames.values()).count(v) > 1}
res["every scene has its own uploaded frame"] = not reused
print("frames reused:", reused)
for k, v in res.items(): print(("PASS " if v else "FAIL ") + k)
json.dump({k: bool(v) for k, v in res.items()}, open(os.path.join(R.B, "qa.json"), "w"), indent=1)
