import json, re, sys, difflib, subprocess, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = json.load(open(os.path.join(HERE, "spec.json")))
SR = 16000

def load_audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()

def script_tokens():
    out = []
    for sc in SPEC["scenes"]:
        for k, w in enumerate(sc["text"].split()):
            if not re.search(r"\w", w):
                continue
            parts = re.findall(r"[^-]+-?", w) if len(w) > 16 and "-" in w else [w]
            out += [{"scene": sc["id"], "raw": p, "first": k == 0 and i == 0} for i, p in enumerate(parts)]
    return out

def fold(w):
    w = re.sub(r"[^a-z']", "", w.lower().replace("ʻ", "'").replace("ʼ", "'").replace("‘", "'").replace("’", "'"))
    for a, b in (("o'", "o"), ("g'", "g"), ("'", ""), ("x", "h"), ("q", "k"), ("sh", "s"), ("ch", "c")):
        w = w.replace(a, b)
    return re.sub(r"[aeiou]", "a", w)

def sim(a, b):
    return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()

def align(sw, tr):
    n, m = len(sw), len(tr)
    D = np.full((n + 1, m + 1), 1e9); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            c = D[i, j]
            if c >= 1e9:
                continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]["w"]), "11"))
            if i + 1 < n and j < m: opts.append((i + 2, j + 1, 1.3 - sim(sw[i] + sw[i + 1], tr[j]["w"]), "21"))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1.3 - sim(sw[i], tr[j]["w"] + tr[j + 1]["w"]), "12"))
            if i < n: opts.append((i + 1, j, 0.9, "s"))
            if j < m: opts.append((i, j + 1, 0.9, "t"))
            for a, b, cost, k in opts:
                if c + cost < D[a, b]:
                    D[a, b] = c + cost; B[a, b] = (i, j, k)
    path, a, b = [], n, m
    while (a, b) != (0, 0):
        i, j, k = B[a, b]; path.append((i, j, k)); a, b = i, j
    return path[::-1]

def energy_db(a, hop=0.005):
    h = int(SR * hop); win = int(SR * 0.02)
    e = np.sqrt(np.convolve(a ** 2, np.ones(win) / win, "same"))[::h]
    return 20 * np.log10(e + 1e-9)

def silences(db, hop=0.005, below=35, min_len=0.06):
    sil = np.r_[False, db < db.max() - below, False].astype(int)
    d = np.diff(sil); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(a * hop, b * hop) for a, b in zip(s, e) if (b - a) * hop >= min_len]

def whisper_words(audio, model_dir):
    from faster_whisper import WhisperModel
    m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
    prompt = " ".join(sc["text"] for sc in SPEC["scenes"])
    segs, _ = m.transcribe(audio, language="uz", word_timestamps=True, beam_size=5, initial_prompt=prompt)
    return [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]

def fallback_words(sw, audio):
    db = energy_db(audio); runs = [r for r in silences(db, min_len=0.25)]
    speech = []; t = 0.0
    for a, b in runs + [(len(audio) / SR, len(audio) / SR)]:
        if a - t > 0.1: speech.append((t, a))
        t = b
    lens = np.array([len(w) for w in sw], float); tot = sum(e - s for s, e in speech)
    cum = np.r_[0, np.cumsum(lens)] / lens.sum() * tot
    def at(x):
        for s, e in speech:
            if x <= e - s: return s + x
            x -= e - s
        return speech[-1][1]
    return [{"w": w, "s": at(cum[i]), "e": at(cum[i + 1])} for i, w in enumerate(sw)]

def main(audio_path, out, model_dir=None):
    audio = load_audio(audio_path)
    toks = script_tokens(); sw = [t["raw"] for t in toks]
    try:
        tr = whisper_words(audio, model_dir); how = "whisper"
    except Exception as ex:
        print("whisper failed:", ex); tr = fallback_words(sw, audio); how = "energy"
    times = [None] * len(sw)
    for i, j, k in align(sw, tr):
        if k == "11" and sim(sw[i], tr[j]["w"]) > 0.3: times[i] = [tr[j]["s"], tr[j]["e"]]
        elif k == "12": times[i] = [tr[j]["s"], tr[j + 1]["e"]]
        elif k == "21":
            s, e = tr[j]["s"], tr[j]["e"]; r = len(sw[i]) / (len(sw[i]) + len(sw[i + 1]))
            times[i], times[i + 1] = [s, s + (e - s) * r], [s + (e - s) * r, e]
    for i in range(len(sw)):
        if times[i] is None:
            p = max([k for k in range(i) if times[k]], default=None)
            q = min([k for k in range(i + 1, len(sw)) if times[k]], default=None)
            t0 = times[p][1] if p is not None else 0.0; t1 = times[q][0] if q is not None else t0 + 0.4
            lo = p if p is not None else -1; hi = q if q is not None else len(sw)
            d = (t1 - t0) / (hi - lo - 1); times[i] = [t0 + d * (i - lo - 1), t0 + d * (i - lo)]
    runs = silences(energy_db(audio))
    for k in range(len(sw)):
        s, e = times[k]
        c = [b for a, b in runs if s - 0.15 <= b <= s + 0.3 and a <= s + 0.05 and b < e - 0.08 and (k == 0 or b > times[k - 1][0] + 0.05)]
        if c:
            times[k][0] = min(c)
            if k and times[k - 1][1] > times[k][0]: times[k - 1][1] = times[k][0]
    times[0][0] = 0.0
    for t, (s, e) in zip(toks, times): t.update(start=round(s, 3), end=round(e, 3))
    json.dump({"how": how, "audio_dur": len(audio) / SR, "transcript": tr, "words": toks}, open(out, "w"), ensure_ascii=False, indent=1)
    print(how, " ".join(f"{w['w']}[{w['s']:.2f}]" for w in tr))
    for t in toks: print(f"{t['scene']:>2} {t['raw']:<16} {t['start']:6.2f} {t['end']:6.2f}")

if __name__ == "__main__":
    main(*sys.argv[1:])
