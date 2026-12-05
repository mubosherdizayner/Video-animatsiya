"""Word onsets: faster-whisper (small+medium, word_timestamps) refined on the energy/spectrogram envelope
(stop closures, fricative bursts, pause ends). Subtitle text comes from spec.json, never the transcript."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
FPS, DUR = 30, 29.466125
ONSETS = [0.00, 0.28, 0.58, 0.86, 1.22, 1.42,  1.60, 1.97, 2.14,  2.80, 3.02, 3.28, 3.97,
          5.02, 5.71, 5.95, 6.09, 6.59, 6.90,  7.62, 8.00, 8.23, 8.53, 8.79, 9.20,  9.53, 9.97, 10.27,
          10.97, 11.57, 11.90, 12.25, 12.87, 13.15, 13.49, 13.86,  14.48, 14.91,
          15.57, 15.92, 16.45, 16.88, 17.37,  18.22, 18.82, 19.17, 19.71, 20.15,
          21.08, 21.44, 21.98, 22.39, 22.52, 22.96,  23.65, 24.03, 24.68, 25.29, 25.55,
          26.27, 26.94, 27.27,  27.79, 28.30, 28.64, 28.82]

def display(w):
    w = w.rstrip(".,")
    out = []
    for i, c in enumerate(w):
        out.append(("ʻ" if i and w[i - 1].lower() in "og" else "ʼ") if c == "'" else c)
    return "".join(out)

spec = json.load(open(os.path.join(HERE, "spec.json")))
keys = set(spec["subtitles"]["keywords"])
words = [(s["id"], w) for s in spec["scenes"] for w in s["text"].split() if w != "—"]
assert len(words) == len(ONSETS), (len(words), len(ONSETS))
out, nf = [], round(DUR * FPS)
for i, ((sid, w), t) in enumerate(zip(words, ONSETS)):
    core = w.strip("«».,?!—").lower()
    out.append({"scene": sid, "text": w, "show": display(w), "key": core in keys,
                "t": t, "f": round(t * FPS), "f_end": round(ONSETS[i + 1] * FPS) if i + 1 < len(ONSETS) else nf})
starts = {}
for w in out:
    starts.setdefault(w["scene"], w["f"])
json.dump({"fps": FPS, "duration": DUR, "frames": nf, "scene_start": starts, "words": out},
          open(os.path.join(HERE, "timing.json"), "w"), ensure_ascii=False, indent=1)
print(nf, starts)
