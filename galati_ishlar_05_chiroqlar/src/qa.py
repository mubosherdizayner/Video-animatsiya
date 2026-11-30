"""QA of the final mp4 against episode.json / timing.json; frames for the eye check go to argv[2]."""
import os, sys, json, math, subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ep5
from sfx import SR

VID, OUTDIR = sys.argv[1], sys.argv[2]
os.makedirs(OUTDIR, exist_ok=True)
W, H, FPS, NF = ep5.W, ep5.H, ep5.FPS, ep5.NF
res = []


def check(name, ok, info=""):
    res.append((name, bool(ok), info)); print(("PASS " if ok else "FAIL ") + name + (" — " + info if info else ""))


def probe(*args):
    return subprocess.run(["ffprobe", "-v", "error", *args, VID], capture_output=True, text=True).stdout.strip()


def grab(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", VID, "-vf", f"select=eq(n\\,{f})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3)


def save(img, name):
    from PIL import Image
    Image.fromarray(img).save(os.path.join(OUTDIR, name))


# 1. four timestamps: scene and subtitle match the spoken word
words = [(s["id"], w) for s in ep5.TM["scenes"] for w in s["words"]]
for sid, w in [words[k] for k in (3, len(words) // 3, 2 * len(words) // 3, len(words) - 2)]:
    f = round((w["s"] + min(0.15, (w["e"] - w["s"]) / 2)) * FPS)
    wa = ep5.word_at(ep5.scene_of(f), f)
    save(grab(f), f"word_{f:04d}_{w['w']}.png")
    check(f"frame {f}: scene {sid}, subtitle '{w['w']}'", ep5.scene_of(f) == sid and wa and wa[0]["w"] == w["w"])

# 2. frame 0 = hook visual + hook text
f0 = grab(0); save(f0, "frame_0000.png")
ref = ep5.frame(0).astype(float)
check("frame 0 shows the hook (unlit room, hook text, first word)", np.abs(f0 - ref).mean() < 3 and ep5.SC[1]["text_at"] == -1 and ep5.word_at(1, 0),
      f"MAE vs frame(0) {np.abs(f0 - ref).mean():.2f}")

# 3. durations
fd, vd, ad = float(probe("-show_entries", "format=duration", "-of", "csv=p=0")), \
    float(probe("-select_streams", "v", "-show_entries", "stream=duration", "-of", "csv=p=0")), \
    float(probe("-select_streams", "a", "-show_entries", "stream=duration", "-of", "csv=p=0"))
voice = ep5.TM["voice_duration"]
check("duration = voice track (audio + inserted silences)", abs(vd - voice) < 1 / FPS and abs(ad - voice) < 1 / FPS,
      f"video {vd:.3f}s, audio {ad:.3f}s, container {fd:.3f}s, voice track {voice:.3f}s")

# 4. voice over sfx
v, s = np.load(os.path.join(ep5.BUILD, "stems.npy"))
hop = int(0.05 * SR); n = len(v) // hop
vr = np.sqrt((v[:n * hop].reshape(n, hop) ** 2).mean(1)); sr_ = np.sqrt((s[:n * hop].reshape(n, hop) ** 2).mean(1))
act = vr > 0.1 * vr.max()
ratio = 20 * np.log10(vr[act].mean() / (sr_[act].mean() + 1e-12))
check("voice clearly audible over sfx", ratio > 15, f"voice/sfx during speech {ratio:.1f} dB; loudest sfx window {20 * np.log10(sr_.max() / vr.max()):.1f} dB vs loudest voice")

# 5. subtitles inside the frame, none in sound_only scenes
worst = max(max(ep5.word_sprite(w["w"]).shape[1] * 1.1 for _, w in words), 0)
inside = worst <= W and ep5.SUB_Y + ep5.word_sprite("Qg").shape[0] * 0.55 < H * 0.8
silent = all(ep5.word_at(s["id"], f) is None for s in ep5.TM["scenes"] if ep5.SC[s["id"]]["role"] == "sound_only" for f in range(s["f0"], s["f1"]))
check("subtitles inside frame / safe zone, none during sound_only", inside and silent, f"widest word sprite at pop {worst:.0f}px of {W}")

# 6. alphabet letters and bulb cues
letters = "".join(l["ch"] for l in ep5.LET)
check("35 Uzbek Cyrillic letters in order", letters == "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЪЬЭЮЯЎҚҒҲ", letters)
ok, info = True, []
for sid, cue_word, last in ((19, "w:yerda", "А"), (21, "w:Qoch", "Ч")):
    ev = ep5.alphabet_events(sid)
    for t, i in ev:
        f = math.ceil(t * FPS - 1e-9); l = ep5.LET[i]
        c = ep5.Ctx(sid, f / FPS); lum = []
        for g in (f - 1, f):  # bulb glass brightness, each frame at its own camera position
            M, _ = ep5.view_matrix(sid, g / FPS, c.Pw, c.Ph, c.zp); Mi = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
            u, vv = (int(k) for k in Mi @ [l["x"] * c.Pw, l["by"] * c.Ph, 1])
            lum.append(ep5.frame(g)[vv - 3:vv + 4, u - 3:u + 4].astype(float).mean())
        jump = lum[1] - lum[0]
        ok &= jump > 8 and abs(f / FPS - t) <= 1 / FPS
        info.append(f"{l['ch']}@f{f}(+{jump:.0f})")
    ok &= abs(ev[-1][0] - ep5.tval(sid, cue_word)) < 1e-6 and ep5.LET[ev[-1][1]]["ch"] == last
check("bulbs light on cue under the right letter (19, 21)", ok, " ".join(info))

# 7. comment bubble exactly during the cta words
t_siz, t_end = ep5.tval(27, "w:Siz"), ep5.TS[28]["end"]
fr = range(ep5.TS[26]["f0"], ep5.TS[29]["f1"])
on = [f for f in fr if ep5.bubble_state(ep5.scene_of(f), f / FPS)]
check("comment bubble shown exactly while cta words are spoken", on[0] == math.ceil(t_siz * FPS - 1e-9) and on[-1] == ep5.TS[28]["f1"] - 1 and len(on) == on[-1] - on[0] + 1,
      f"frames {on[0]}-{on[-1]} ('Siz' at {t_siz:.3f}s)")
save(grab(round((t_siz + 0.5) * FPS)), "cta_bubble.png")

# 8. radio click on 'Davomi'; last frame matches frame 0
t_d = ep5.tval(29, "w:Davomi"); i0 = int(t_d * SR)
seg = np.abs(s[i0 - SR // 10:i0 + SR // 10]); onset = (np.argmax(seg > 0.3 * seg.max()) - SR // 10) / SR
after = np.abs(s[int((t_d + 0.2) * SR):]).max()
last = grab(NF - 1); save(last, "frame_last.png")
band = np.r_[0:int(0.12 * H), int(0.3 * H):int(0.62 * H), int(0.76 * H):H]
mae = np.abs(last[band].astype(float) - f0[band]).mean()
check("radio click on 'Davomi', then silence; last frame matches frame 0", abs(onset) <= 1 / FPS and after == 0 and mae < 6,
      f"click offset {onset * 1000:.0f} ms, sfx after {after:.1g}, image MAE outside text {mae:.2f}")

# 9. smooth camera (no jitter): second difference of zoom/centre per scene is tiny, no steps inside a scene
bad = []
for s_ in ep5.TM["scenes"]:  # per frame zoom/centre change must be smooth: no back-and-forth, no sudden step
    cam = np.array([ep5.camera(s_["id"], f / FPS)[:3] for f in range(s_["f0"], s_["f1"])])
    d1 = np.diff(cam, axis=0); flips = (np.diff(np.sign(np.round(d1, 9)), axis=0) != 0).sum(0).max()
    if len(cam) > 3 and (np.abs(np.diff(d1, axis=0)).max() > 0.02 or flips > len(ep5.SC[s_["id"]]["cam"])):
        bad.append(s_["id"])
check("no jitter in zoom/pan (subpixel affine, smooth keys)", not bad, f"scenes with steps: {bad}" if bad else "float affine warps; zoom/pan monotonic per key, no steps")

# 10. frame count and joins
nb = int(probe("-select_streams", "v", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0"))
segs = [int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0",
                             ep5.seg_path(s_["id"])], capture_output=True, text=True).stdout) == s_["f1"] - s_["f0"] for s_ in ep5.TM["scenes"]]
check("total frames = duration x 30, segments exact at joins", nb == NF == round(voice * FPS) and all(segs), f"{nb} frames, expected {NF}")
json.dump(res, open(os.path.join(OUTDIR, "qa.json"), "w"), ensure_ascii=False, indent=1)
print(sum(r[1] for r in res), "/", len(res), "passed")
