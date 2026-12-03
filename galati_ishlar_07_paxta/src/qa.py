import json, os, subprocess
import numpy as np
from PIL import Image
from scipy.io import wavfile
import render as r

OUT = os.path.join(r.HERE, r.EP["out"])
W, H, FPS, N = r.W, r.H, r.FPS, r.N
res = {}


def check(name, ok, info):
    res[name] = {"ok": bool(ok), "info": info}
    print(("PASS " if ok else "FAIL ") + name + ": " + json.dumps(info, ensure_ascii=False))


def probe(path, stream):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-count_frames", "-show_entries",
                          "stream=duration,nb_read_frames,width,height,codec_name,pix_fmt,r_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)["streams"][0]


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def phase_shift(a, b):
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    c = np.real(np.fft.ifft2(F / (np.abs(F) + 1e-6)))
    y, x = np.unravel_index(np.argmax(c), c.shape)
    def sub(v, n, axis):
        m, p = c[(y - 1) % n, x] if axis == 0 else c[y, (x - 1) % n], c[(y + 1) % n, x] if axis == 0 else c[y, (x + 1) % n]
        d = (m - p) / (2 * (m - 2 * c[y, x] + p) + 1e-9)
        return ((v + n // 2) % n - n // 2) + d
    return sub(x, a.shape[1], 1), sub(y, a.shape[0], 0)


def word_frame(sid, phrase, lead=0.1):
    return int(round((r.word_t(sid, phrase) + lead) * FPS))


# frames to inspect in full resolution
SAMPLES = [("3b", "tirik!"), ("8a", "paxta"), ("9a", "bazaga"), ("11c", "Izohda")]
CTA = {"11b": [("tirikmi?", "led")], "11c": [("Izohda", "bubble"), ("yozing.", "bubble")], "11d": [("Davomi", "led"), ("bor", "led_off"), ("obuna", "bell")]}
JITTER = ["1b", "2a", "3c", "9a"]
want = {0} | {word_frame(s, p) for s, p in SAMPLES} | {word_frame(s, p, 0.12) for s in CTA for p, _ in CTA[s]}
joins = [s["f0"] for s in r.T["scenes"][1:]]
want |= set(joins) | {j - 1 for j in joins}

full, small, crops = {}, [], {s: [] for s in JITTER}
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", OUT, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
f = 0
while True:
    buf = p.stdout.read(W * H * 3)
    if len(buf) < W * H * 3:
        break
    a = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    g = a.mean(-1)
    small.append(g.reshape(H // 8, 8, W // 8, 8).mean((1, 3)))
    if f in want:
        full[f] = a.copy()
    sid = r.scene_of(f)["id"]
    if sid in crops:
        crops[sid].append(g[700:1212, 284:796].copy())
    f += 1
p.wait()
decoded = f

# 1. four timestamps: decoded frame matches frame(t) of the right scene and word
info = []
for sid, phrase in SAMPLES:
    fr = word_frame(sid, phrase)
    scores = {d: round(psnr(full[fr], r.frame(fr + d)), 1) for d in (-2, 0, 2)}
    sub = next((x["text"] for x in r.SUBS if x["f0"] <= fr < x["f1"]), None)
    info.append({"t": round(fr / FPS, 2), "scene": r.scene_of(fr)["id"], "subtitle": sub, "psnr_vs_render[-2,0,+2]": scores})
    Image.fromarray(full[fr]).resize((540, 960)).save(os.path.join(r.WORK, f"qa_{sid}.png"))
spoken = [next(x["text"] for x in r.SUBS if x["f0"] == int(round(r.word_t(s, p) * FPS))) for s, p in SAMPLES]
check("sync_4_timestamps", all(i["scene"] == s and i["subtitle"] == w and max(i["psnr_vs_render[-2,0,+2]"], key=i["psnr_vs_render[-2,0,+2]"].get) == 0
                               for i, (s, p), w in zip(info, SAMPLES, spoken)), info)

# 2. frame 0 = hook visual + hook text
hook = next(x for x in r.SPANS if x["f0"] == 0)
check("hook_frame0", r.scene_of(0)["id"] == "1a" and psnr(full[0], r.frame(0)) > 35 and hook["text"] == "Tobutda kim yotibdi?",
      {"scene": r.scene_of(0)["id"], "text": hook["text"], "psnr": round(psnr(full[0], r.frame(0)), 1)})

# 3. duration
v, a = probe(OUT, "v:0"), probe(OUT, "a:0")
expect = r.T["audio_dur"] + sum(i["dur"] for i in r.T["inserts"])
check("duration", abs(float(v["duration"]) - expect) < 1 / FPS and abs(float(a["duration"]) - N / FPS) < 0.05,
      {"expected": round(expect, 3), "video": float(v["duration"]), "audio": float(a["duration"]), "inserted_gaps": [i["dur"] for i in r.T["inserts"]]})

# 4. voice over sfx
sr, voice = wavfile.read(os.path.join(r.WORK, "voice.wav"))
_, sfx = wavfile.read(os.path.join(r.WORK, "sfx.wav"))
win = sr // 10
vr = np.sqrt(np.mean(voice[:len(voice) // win * win].reshape(-1, win) ** 2, 1))
fr_ = np.sqrt(np.mean(sfx[:len(sfx) // win * win].reshape(-1, win) ** 2, 1))
speech = vr > vr.max() * 0.1
margin = 20 * np.log10(np.sqrt(np.mean(vr[speech] ** 2)) / (np.sqrt(np.mean(fr_[speech] ** 2)) + 1e-9))
worst = 20 * np.log10(np.min(vr[speech] / (fr_[speech] + 1e-9)))
check("voice_over_sfx", margin >= 15 and worst >= 10, {"speech_vs_sfx_db": round(float(margin), 1), "worst_100ms_window_db": round(float(worst), 1)})

# 5. subtitles inside the frame / safe zone
boxes = []
for x in r.SUBS:
    h_, w_ = r.sub_sprite(x["text"], x["key"]).shape[:2]
    cy = round(r.EP["subtitles"]["y"] * H)
    boxes.append((W // 2 - w_ // 2, cy - h_ // 2, W // 2 + w_ - w_ // 2, cy + h_ - h_ // 2))
check("subtitles_in_frame", all(b[0] >= 0.06 * W and b[2] <= 0.94 * W and b[1] >= 0 and b[3] <= 0.8 * H for b in boxes),
      {"min_x": min(b[0] for b in boxes), "max_x": max(b[2] for b in boxes), "max_bottom": max(b[3] for b in boxes)})

# 6. cta icon + gesture while cta words are spoken
cta = []
for sid, items in CTA.items():
    s = r.SCN[sid]
    for phrase, icon in items:
        fr = word_frame(sid, phrase, 0.12)
        img = full[fr].astype(np.float32)
        cam = r.camera(s, (fr - r.RNG[sid][0]) / FPS, (r.RNG[sid][1] - r.RNG[sid][0]) / FPS)
        if icon in ("led", "led_off"):
            x, y = (int(v_) for v_ in r.to_screen(cam, s["led"]["at"]))
            red = img[y - 6:y + 7, x - 6:x + 7]
            val = float((red[..., 0] - red[..., 1:].mean(-1)).max())
            ok = val > 60 if icon == "led" else val < 40
        elif icon == "bubble":
            x, y = (int(v_) for v_ in r.to_screen(cam, s["bubble"]["tip"]))
            box = img[y - 330:y - 160, x - 400:x - 60]
            val = float((np.abs(box - r.PAL["cream"]).max(-1) < 30).mean())
            ok = val > 0.3
        else:
            box = img[int(0.09 * H):int(0.18 * H), int(0.66 * W):int(0.86 * W)]
            val = float((np.abs(box - r.PAL["cream"]).max(-1) < 30).mean())
            ok = val > 0.05
        cta.append({"scene": sid, "word": phrase, "icon": icon, "gesture_image": s["image"], "value": round(val, 2), "ok": ok})
check("cta_icons_and_gesture", all(c["ok"] for c in cta), cta)

# 7. smooth motion: subpixel shifts between consecutive frames vary smoothly
jit = {}
for sid, cs in crops.items():
    hann = np.outer(np.hanning(512), np.hanning(512))
    sh = np.array([phase_shift(cs[i + 1] * hann, cs[i] * hann) for i in range(len(cs) - 1)])
    k = np.arange(len(sh))
    resid = sh - np.stack([np.polyval(np.polyfit(k, sh[:, a_], 3), k) for a_ in (0, 1)], 1)
    jit[sid] = {"mean_px_per_frame": [round(float(v_), 3) for v_ in np.abs(sh).mean(0)],
                "max_deviation_from_smooth_px": round(float(np.abs(resid).max()), 3)}
check("no_jitter", all(j["max_deviation_from_smooth_px"] < 0.25 for j in jit.values()), jit)

# 8. frame count, joins, no duplicate or missing frames
d = np.array([np.abs(small[i + 1] - small[i]).max() for i in range(len(small) - 1)])
s10 = r.RNG["10"]
black = set(range(s10[1] - int(round(r.SCN["10"]["black_tail"] * FPS)), s10[1]))
dups = [i for i in np.where(d < 0.5)[0].tolist() if i + 1 not in black and i not in black]
segs = {s["id"]: int(probe(os.path.join(r.WORK, "segs", s["id"] + ".mp4"), "v:0")["nb_read_frames"]) == s["f1"] - s["f0"] for s in r.T["scenes"]}
join_psnr = min(min(psnr(full[j], r.frame(j)), psnr(full[j - 1], r.frame(j - 1))) for j in joins)
check("frames_and_joins", decoded == N == int(v["nb_read_frames"]) and not dups and all(segs.values()) and join_psnr > 33,
      {"expected": N, "decoded": decoded, "duplicates": dups, "segments_ok": all(segs.values()), "min_join_psnr": round(join_psnr, 1)})

# 9. static at 0.0 and click-off on 'bor'
env = np.abs(sfx)
t_bor = r.word_t("11d", "bor")
i0 = int((t_bor - 0.15) * sr)
onset = (i0 + int(np.argmax(env[i0:] > env[i0:i0 + int(0.3 * sr)].max() * 0.3))) / sr
check("static_and_click", env[:int(0.03 * sr)].max() > 0.002 and abs(onset - t_bor) <= 1 / FPS,
      {"static_peak_first_30ms": round(float(env[:int(0.03 * sr)].max()), 4), "bor_word": round(t_bor, 3), "click_onset": round(onset, 3)})

# 10. snow only in the listed scenes
orig, has = r.snow, {}
for s in r.T["scenes"]:
    fr = (s["f0"] + s["f1"]) // 2
    a_ = r.frame(fr); r.snow = lambda out, t: None
    has[s["id"]] = bool(np.any(a_ != r.frame(fr))); r.snow = orig
check("snow_scenes", {k for k, v_ in has.items() if v_} == set(r.EP["snow"]), {"with_snow": [k for k, v_ in has.items() if v_]})

check("format", v["codec_name"] == "h264" and v["pix_fmt"] == "yuv420p" and (v["width"], v["height"]) == (W, H) and v["r_frame_rate"] == f"{FPS}/1"
      and a["codec_name"] == "aac", {k: v[k] for k in ("codec_name", "pix_fmt", "width", "height", "r_frame_rate")} | {"audio": a["codec_name"]})
json.dump(res, open(os.path.join(r.HERE, "qa_results.json"), "w"), ensure_ascii=False, indent=1)
print("ALL PASS" if all(x["ok"] for x in res.values()) else "SOME FAILED")
