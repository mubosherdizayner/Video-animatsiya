"""Refine word onsets, insert the two 1.8 s gaps, write the processed voice track + timeline."""
import json, sys, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from energy import load, env_db
from script_data import SCENES
FPS = 30; GAP = 1.8; SR = 48000
vo, ctc_json, outdir = sys.argv[1:4]
a16 = load(vo, 16000); db = env_db(a16); mx = db.max(); hop = 0.005
words = json.load(open(ctc_json))

def env_onsets(t0, t1, rel=-32, sustain=4):
    i0, i1 = max(0, int(t0 / hop)), int(t1 / hop)
    on = db[i0:i1 + sustain] > mx + rel; res = []
    for i in range(1, i1 - i0):
        if on[i] and not on[i - 1] and on[i:i + sustain].all(): res.append(round((i0 + i) * hop + 0.01, 3))
    return res

# 0) leading silence
first_sound = env_onsets(0, 1.0, rel=-40)[0] if db[0] < mx - 40 else 0.0
trim = first_sound if first_sound > 0.3 else 0.0
# 1) refine onsets: snap words that follow a pause to the energy onset
for k, w in enumerate(words):
    w["ctc_start"] = w["start"]
    prev_end = words[k - 1]["end"] if k else 0.0
    if k == 0 or w["start"] - prev_end >= 0.10:
        c = env_onsets(max(prev_end, w["start"] - 0.15), w["start"] + 0.08)
        if c:
            best = min(c, key=lambda x: abs(x - w["start"]))
            weak = w["text"].lstrip("«").lower()[:1] in "fshxz"  # weak fricative onsets: energy crosses late
            if -0.12 <= best - w["start"] <= (0.0 if weak else 0.05): w["start"] = best; w["how"] = "energy"
    w.setdefault("how", "ctc")
# sample-level refinement of the energy onsets (1 ms hop, 5 ms window)
dbf = env_db(a16, hop=0.001, win=0.005); mxf = dbf.max()
def lvl(t): return dbf[max(0, int(round((t - 0.0025) / 0.001)))] - mxf
for w in words:
    if w["how"] != "energy": continue
    i0, i1 = int((w["start"] - 0.03) / 0.001), int((w["start"] + 0.015) / 0.001)
    for i in range(i0, i1):
        if (dbf[i:i + 10] > mxf - 38).all(): w["start"] = round(i * 0.001 + 0.0025, 4); break
words[0]["start"] = max(0.0, words[0]["start"])
# 2) insertion points: on the 1/30 s frame grid, in silence, as close as possible before the next word
#    (gap boundaries then fall exactly on frame boundaries and the next scene starts <= 1 frame before its first word)
def after(text_end):
    k = next(i for i, w in enumerate(words) if w["text"] == text_end)
    on = words[k + 1]["start"]; j = int(np.floor((on - 0.002) * FPS))
    a48 = load(vo, 48000); pk = np.abs(a48).max()
    l2 = lambda t: 20 * np.log10(np.sqrt(np.mean(a48[int(t * 48000):int((t + 0.002) * 48000)] ** 2)) / pk + 1e-9)
    while l2(j / FPS - 0.002) > -50 or l2(j / FPS) > -50: j -= 1     # 2 ms windows either side of the cut must be silent
    assert (on - j / FPS) * FPS <= 1.0, (text_end, on, j)
    return round(j / FPS, 6), k
ins1, k1 = after("bo'lmadi.")
ins2, k2 = after("sanmisan?»")
# shift helper (original time -> processed time)
def P(t): return round(t - trim + GAP * (t >= ins1) + GAP * (t >= ins2), 4)
# 3) processed voice at 48 kHz
a = load(vo, SR)
a = a[int(round(trim * SR)):]
i1s, i2s = int(round((ins1 - trim) * SR)), int(round((ins2 - trim) * SR))
f = int(0.004 * SR); ramp = np.linspace(1, 0, f, dtype=np.float32)
def fade_cut(x, i):
    x = x.copy(); x[i - f:i] *= ramp; x[i:i + f] *= ramp[::-1]; return x
a = fade_cut(fade_cut(a, i1s), i2s)
z = np.zeros(int(round(GAP * SR)), np.float32)
proc = np.concatenate([a[:i1s], z, a[i1s:i2s], z, a[i2s:]])
nframes = int(np.ceil(len(proc) / SR * FPS - 1e-6))
proc = np.concatenate([proc, np.zeros(int(round(nframes / FPS * SR)) - len(proc), np.float32)])
dur = len(proc) / SR
proc.astype(np.float32).tofile(os.path.join(outdir, "voice_proc.f32"))
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", os.path.join(outdir, "voice_proc.f32"),
                "-c:a", "pcm_s16le", os.path.join(outdir, "voice_proc.wav")], check=True)
# 4) timeline
for w in words: w["t"] = P(w["start"]); w["t_end"] = P(w["end"])
scenes = []
for sid, frame, txt in SCENES:
    ws = [w for w in words if w["scene"] == sid]
    if sid == 5: start = P(ins1) - GAP
    elif sid == 20: start = P(ins2) - GAP
    elif sid == 1: start = 0.0
    else: start = ws[0]["t"]
    scenes.append({"id": sid, "frame": frame, "start": round(start, 4), "sound_only": not txt})
for i, s in enumerate(scenes):
    s["end"] = scenes[i + 1]["start"] if i + 1 < len(scenes) else round(dur, 4)
# a scene that follows an inserted gap starts exactly at the gap end
for s in scenes:
    if s["id"] in (6, 21):
        prev = next(p for p in scenes if p["id"] == s["id"] - 1)
        s["start"] = prev["end"] = round(prev["start"] + GAP, 4)
def wt(text, scene): return next(w["t"] for w in words if w["text"] == text and w["scene"] == scene)
events = {"cut_k13b": wt("«Faqat", 13), "cut_k15b": wt("«Yo'q.", 15), "nol": wt("nol,", 11),
          "jonating": wt("jo'nating.", 16), "davomi": wt("Davomi", 23), "bor_end": next(w["t_end"] for w in words if w["text"] == "bor")}
tl = {"fps": FPS, "duration": round(dur, 4), "nframes": nframes, "trim": trim, "first_sound_orig": first_sound,
      "insert_orig": [ins1, ins2], "gaps": [[P(ins1) - GAP, P(ins1)], [P(ins2) - GAP, P(ins2)]],
      "scenes": scenes, "events": events, "words": words}
json.dump(tl, open(os.path.join(outdir, "timeline.json"), "w"), ensure_ascii=False, indent=1)
print(f"trim={trim} first_sound={first_sound} insert at {ins1}, {ins2}; duration {dur:.3f}s = {nframes} frames")
for s in scenes: print(f"scene {s['id']:>2} {s['frame']:<5} {s['start']:7.3f} -> {s['end']:7.3f} ({s['end']-s['start']:.2f}s){' SOUND-ONLY' if s['sound_only'] else ''}")
print(events)
for w in words: print(f"{w['scene']:>2} {w['text']:<15} {w['t']:7.3f} {w['how']}  (ctc {w['ctc_start']:.2f})")
