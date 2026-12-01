"""QA: duration/frames, per-segment frame counts, safe zone of the end text, QA frame sheet.
usage: qa.py IN_DIR COMP_DIR BUILD_DIR FINAL.mp4"""
import sys, json, subprocess, numpy as np
from PIL import Image, ImageDraw
import render as R

final, build = sys.argv[4], sys.argv[3]
probe = lambda f, *a: subprocess.run(["ffprobe", "-v", "error", *a, "-of", "json", f], capture_output=True, text=True).stdout
res = {}
v = json.loads(probe(final, "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height,pix_fmt,codec_name"))["streams"][0]
fmt = json.loads(probe(final, "-show_entries", "format=duration"))["format"]
a = json.loads(probe(final, "-select_streams", "a:0", "-show_entries", "stream=codec_name,duration"))["streams"][0]
res["video"] = v; res["audio"] = a; res["duration"] = float(fmt["duration"])
res["frames_ok"] = int(v["nb_read_frames"]) == R.N
segs = {}
for s in R.SCENES:
    n = json.loads(probe(f"{build}/seg/seg_{s['id']:02d}.mp4", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames"))["streams"][0]["nb_read_frames"]
    segs[s["id"]] = (s["f0"], int(n) == s["f1"] - s["f0"])
res["segments_ok"] = all(ok for _, ok in segs.values())
res["scene_start_frames"] = {k: f0 for k, (f0, _) in segs.items()}
zone = []
for p in R.text_layout():
    x0, y0, x1, y1 = p["x"], p["y"], p["x"] + p["w"], p["y"] + p["h"]
    if p["icon"]: x1 += p["gap"] + p["isz"]
    zone.append(dict(box=[x0 / R.W, y0 / R.H, x1 / R.W, y1 / R.H], ok=x0 >= 0.08 * R.W and x1 <= 0.84 * R.W and y0 >= 0.56 * R.H and y1 <= 0.78 * R.H))
res["text_safe_zone"] = zone
print(json.dumps(res, indent=1))
ts = [0.0, 3.6, 31.2, 45.0, 47.6, 56.2, 58.4, 60.0]
sheet = Image.new("RGB", (len(ts) * 370, 680), "white"); d = ImageDraw.Draw(sheet)
for i, t in enumerate(ts):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", final, "-vf", f"select=eq(n\\,{round(t * R.FPS)})", "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    im = Image.frombytes("RGB", (R.W, R.H), raw).resize((360, 640), Image.LANCZOS)
    sheet.paste(im, (i * 370, 36)); d.text((i * 370 + 4, 8), f"{t:.2f} s", fill="black")
sheet.save(f"{build}/qa_frames.jpg", quality=88)
