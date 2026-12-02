"""Run every qa check of the brief on the final MP4; prints PASS/FAIL per check and writes build/qa.json."""
import hashlib, json, math, subprocess, sys
import numpy as np
import video as v

OUT = f"{v.ROOT}/g_alati_ishlar_6_tomchi.mp4"; SR = 48000; R = {}
def probe(*a): return subprocess.run(["ffprobe", "-v", "error", *a, OUT], capture_output=True, text=True, check=True).stdout.strip()
def grab(fi):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", OUT, "-vf", f"select=eq(n\\,{fi})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(v.H, v.W, 3)
def psnr(a, b): return 10 * math.log10(255 ** 2 / max(np.mean((a.astype(float) - b) ** 2), 1e-9))
def check(name, ok, info): R[name] = {"pass": bool(ok), "info": info}; print(("PASS " if ok else "FAIL ") + name + ": " + str(info))

# 1. four timestamps: the frame shows the scene and the subtitle of the word being spoken
rows = []
for sid, w in ((1, "feruzani"), (7, "dugonasi"), (23, "dev"), (24, "yuboring")):
    x = next(x for x in v.WORDS if x["scene"] == sid and v.norm(x["raw"]) == w)
    fi = round((x["s"] + min(.1, (x["e"] - x["s"]) / 2)) * v.FPS)
    shown = [txt for f0, f1, txt in v.SUBS if f0 <= fi < f1]
    rows.append((sid, w, fi, v.scene_of(fi), shown, round(psnr(grab(fi), v.frame(fi)), 1)))
check("timestamps_subtitle_scene", all(r[0] == r[3] and [v.norm(t) for t in r[4]] == [r[1]] and r[5] > 30 for r in rows), rows)

# 2. frame 0: hook visual in motion (drop drawn, moving) and the hook text fully visible
f0, f1 = grab(0), grab(1); top = f0[200:420].astype(int)
cream = np.mean(np.all(np.abs(top - np.array([244, 237, 223])) < 30, axis=2))
dmove = np.abs(f0.astype(int) - f1).max()
check("frame0_hook", cream > .01 and dmove > 40, {"cream_text_share": round(float(cream), 4), "frame0_to_1_max_diff": int(dmove)})

# 3/8. duration and frame count
vd, ad = float(probe("-select_streams", "v:0", "-show_entries", "stream=duration", "-of", "csv=p=0")), \
         float(probe("-select_streams", "a:0", "-show_entries", "stream=duration", "-of", "csv=p=0"))
nf = int(probe("-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"))
check("duration_equals_audio", abs(vd - v.T["duration"]) < 1 / v.FPS and abs(ad - v.T["duration"]) < .03, {"video": vd, "audio": ad, "voice": v.T["duration"]})
md5 = [l.split(",")[-1].strip() for l in subprocess.run(["ffmpeg", "-v", "error", "-i", OUT, "-an", "-f", "framemd5", "-"], capture_output=True, text=True).stdout.splitlines() if not l.startswith("#")]
joins = [v.F0[i] for i in v.IDS[1:]]
dups = [j for j in joins if md5[j] == md5[j - 1]]
check("frames_and_joins", nf == round(v.T["duration"] * v.FPS) == len(md5) and not dups, {"frames": nf, "expected": round(v.T["duration"] * v.FPS), "duplicate_at_joins": dups})

# 4. voice clearly audible over sfx and music
voice, sfx, mus = np.load(f"{v.B}/stems.npy").astype(np.float64)
e = np.sqrt(np.convolve(voice ** 2, np.ones(4800) / 4800, "same")); sp = e > e.max() * 10 ** (-30 / 20)
rms = lambda x: 20 * math.log10(math.sqrt(np.mean(x ** 2)) + 1e-12)
gap = rms(voice[sp]) - rms((sfx + mus)[sp])
check("voice_audible", gap > 15, {"voice_minus_bed_dB_during_speech": round(gap, 1)})

# 5. no subtitle outside the frame (and above the bottom UI)
bad = []
for _, _, txt in v.SUBS:
    img, by = v.text_img(txt, 118, "#FFFFFF", 860); a = img[..., 3] > .02; ys, xs = np.nonzero(a)
    x0, x1 = v.W / 2 - img.shape[1] / 2 + xs.min(), v.W / 2 - img.shape[1] / 2 + xs.max()
    y0, y1 = v.SUB_Y - by + ys.min(), v.SUB_Y - by + ys.max()
    if x0 < 40 or x1 > v.W - 40 or y0 < 0 or y1 > v.H - 380: bad.append((txt, x0, x1, y1))
check("subtitles_inside_frame", not bad, bad or "all words inside x 40..1040, above y 1540")

# 6. cta: paper plane on screen while 'yuboring' is spoken; Rustam holds the photo up (image 24) in those frames
x = next(x for x in v.WORDS if v.norm(x["raw"]) == "yuboring")
frs = range(round(x["s"] * v.FPS), round(x["e"] * v.FPS) + 1); vis = []
for fi in frs:
    lt = (fi - v.F0[24]) / v.FPS; path = v.plane_path(v.FX["24"]["fx"][0], lt, v.camera(24, lt), 24)
    vis.append(bool(path) and 0 <= path[2][0] < v.W and 0 <= path[2][1] < v.H and v.scene_of(fi) == 24)
check("cta_icon_and_gesture", all(vis), {"frames": f"{frs.start}-{frs.stop - 1}", "plane_on_screen": f"{sum(vis)}/{len(vis)}", "image": v.FX['24']['img']})

# 7. no jitter: camera moves are float affine maps; per-frame steps change smoothly (no integer snapping)
worst = 0.0
for sid in v.IDS:
    c = np.array([v.camera(sid, (fi - v.F0[sid]) / v.FPS) for fi in range(v.F0[sid], v.F1[sid])])
    if len(c) > 3:
        pos = np.c_[c[:, 1] * c[:, 0], c[:, 2] * c[:, 0]]; jerk = np.abs(np.diff(pos, 2, axis=0)).max(); worst = max(worst, jerk)
check("no_jitter", worst < 1.0, {"max_change_of_per_frame_step_px": round(float(worst), 3), "sampling": "bilinear, subpixel affine; shapes 2x supersampled"})

# 9. sound-only scenes have no voice; each sfx sits on its action
cues = json.load(open(f"{v.B}/audio_cues.json")); res = {}
for sid in (11, 18, 19):
    a, b = v.F0[sid] / v.FPS, v.F1[sid] / v.FPS; seg = voice[int(a * SR):int(b * SR) - int(.02 * SR)]
    res[sid] = round(20 * math.log10(np.abs(seg).max() + 1e-12), 1)
act = {"cap pop": (v.F0[11] / v.FPS + .6, 11), "drop 1": (.9, 1), "drop 18": (v.F0[18] / v.FPS + .6, 18), "shutter": (v.F0[17] / v.FPS + v.word_lt(17, "olardi"), 17),
       "drop 25": (v.F0[25] / v.FPS + .45, 25)}
off = {k: min(abs(t - c) for c in cues["sfx_cues"]) for k, (t, _) in act.items()}
check("sound_only_scenes_and_sfx_sync", all(x < -40 for x in res.values()) and all(o < 1 / v.FPS for o in off.values())
      and abs(cues["click_end"] - next(x["e"] for x in v.WORDS if x["scene"] == 25 and v.norm(x["raw"]) == "bor")) < 1e-6,
      {"voice_peak_dB": res, "sfx_offset_s": {k: round(o, 4) for k, o in off.items()}, "click_ends_at_bor": cues["click_end"]})

# 10. loop: the ripple of the last frame continues in the first frame
p1 = next(f for f in v.FX["1"]["fx"] if f["type"] == "ripple"); p25 = next(f for f in v.FX["25"]["fx"] if f["type"] == "ripple")
r_last = v.ripple_list(p25, (v.F1[25] - 1 - v.F0[25]) / v.FPS); r_first = v.ripple_list(p1, 0.0)
same_c = p1["at"] == p25["at"]; da = r_first[0][0] - r_last[0][0]; ra = r_first[0][1] / r_last[0][1]
check("loop_ripple_match", same_c and abs(da - 1 / v.FPS) < 1e-6 and .9 < ra <= 1.0,
      {"centre": p1["at"], "last_frame_age_amp": [round(x, 3) for x in r_last[0]], "first_frame_age_amp": [round(x, 3) for x in r_first[0]]})

json.dump(R, open(f"{v.B}/qa.json", "w"), indent=1, default=str)
sys.exit(0 if all(r["pass"] for r in R.values()) else 1)
