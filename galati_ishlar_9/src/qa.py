import json, subprocess, sys, numpy as np
from render import timeline, Scene, W, H, FPS, WORK, HERE, disp, text_sprite, SPEC

out = f"{HERE}/../galati_ishlar_9.mp4"
tl = timeline(); n = tl["n"]; res = {}
pr = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", out], capture_output=True, text=True).stdout)
v = next(s for s in pr["streams"] if s["codec_type"] == "video"); a = next(s for s in pr["streams"] if s["codec_type"] == "audio")
res["format"] = (v["codec_name"], v["width"], v["height"], v["r_frame_rate"], v["pix_fmt"], a["codec_name"]) == ("h264", W, H, "30/1", "yuv420p", "aac")
res["frames"] = f"{v['nb_read_frames']} == {n}: {int(v['nb_read_frames']) == n}"
res["duration"] = f"video {float(v['duration']):.3f} audio(mix) {n / FPS:.3f} container {float(pr['format']['duration']):.3f}"


def grab(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf", f"select=eq(n\\,{f})", "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32)


def psnr(x, y): return 10 * np.log10(255 ** 2 / np.mean((x - y) ** 2))


def ref(f):
    sc = next(s for s in tl["scenes"] if s["f0"] <= f < s["f1"]); return Scene(sc, tl).frame(f).astype(np.float32), sc["id"]


def word_at(f): return next((disp(w["text"]) for w in tl["words"] if round(w["start"] * FPS) <= f < round(w["off"] * FPS)), None)


checks = [0] + [round(w["start"] * FPS) for w in tl["words"] if w["text"] in ("Teskari", "qaytib", "Izohda", "Davomi")]
joins = [s["f0"] + d for s in tl["scenes"][1:] for d in (-1, 0)]
for f in checks + joins:
    x = grab(f); r, sid = ref(f); p = [psnr(x, r)] + [psnr(x, ref(g)[0]) for g in (f - 1, f + 1) if 0 <= g < n]
    res[f"frame {f} (scene {sid}, word {word_at(f)!r})"] = f"psnr self {p[0]:.1f} vs neighbours {max(p[1:]):.1f} -> {'OK' if p[0] > max(p[1:]) + 0.3 or p[0] > 45 else 'CHECK'}"
silent = [s for s in tl["scenes"] if s["id"] in SPEC["silent_gap"]["scenes"]]
res["silent scenes no subtitle"] = all(word_at(f) is None for s in silent for f in range(s["f0"], s["f1"]))
res["max subtitle width"] = max(text_sprite([disp(w["text"])], SPEC["layout"]["sub_size"], (255, 255, 255, 255), True).width * 1.05 for w in tl["words"]) < W
dav = next(w for w in tl["words"] if w["text"] == "Davomi"); s27 = tl["scenes"][-1]
res["click on Davomi"] = f"click at {dav['start']:.3f}s = frame {dav['start'] * FPS:.2f}, scene 27 starts frame {s27['f0']}"
res["teaser before final"] = [s["id"] for s in tl["scenes"]][-2:] == [26, 27]
for k, val in res.items(): print(f"{k}: {val}")
