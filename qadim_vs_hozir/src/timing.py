"""Word timestamps: faster-whisper (or energy fallback) aligned to the script text, onsets snapped to speech energy."""
import json, os, re, sys, difflib, subprocess
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "build")
SR, HOP = 16000, 0.005
APOS = "ʻʼ'`‘’"

def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z'çıʃ]", "", w)

def fold(w):
    w = norm(w).replace("ç", "ch").replace("ʃ", "sh").replace("ı", "i").replace("'", "")
    for a, b in (("kh", "h"), ("x", "h"), ("q", "k"), ("sh", "s"), ("ch", "c"), ("ng", "n")): w = w.replace(a, b)
    return re.sub(r"[aeiou]", "a", w)

def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()

def script_words(scenes):
    out = []
    for sc in scenes:
        toks = [t for t in sc["text"].split() if re.search(r"\w", t)]
        out += [{"scene": sc["id"], "text": t, "first": i == 0} for i, t in enumerate(toks)]
    return out

def transcribe(pcm, prompt):
    try:
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        m = WhisperModel(snapshot_download("Systran/faster-whisper-medium"), device="cpu", compute_type="int8")
        segs, _ = m.transcribe(pcm, language="uz", word_timestamps=True, beam_size=5, initial_prompt=prompt)
        return [{"w": w.word, "s": w.start, "e": w.end} for s in segs for w in s.words]
    except Exception as e:
        print("whisper unavailable:", e); return None

def align(sw, tr):
    n, m = len(sw), len(tr); D = np.full((n + 1, m + 1), 1e9); D[0, 0] = 0; back = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i, j] >= 1e9: continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]["w"]), "11"))
            if i + 1 < n and j < m: opts.append((i + 2, j + 1, 1.3 - sim(sw[i] + sw[i + 1], tr[j]["w"]), "21"))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1.3 - sim(sw[i], tr[j]["w"] + tr[j + 1]["w"]), "12"))
            if i < n: opts.append((i + 1, j, 0.9, "s"))
            if j < m: opts.append((i, j + 1, 0.9, "t"))
            for a, b, c, k in opts:
                if D[i, j] + c < D[a, b]: D[a, b] = D[i, j] + c; back[(a, b)] = (i, j, k)
    times, a, b = [None] * n, n, m
    while (a, b) != (0, 0):
        i, j, k = back[(a, b)]; a, b = i, j
        if k == "11": times[i] = [tr[j]["s"], tr[j]["e"]]
        elif k == "12": times[i] = [tr[j]["s"], tr[j + 1]["e"]]
        elif k == "21":
            s, e = tr[j]["s"], tr[j]["e"]; l1, l2 = len(norm(sw[i])), len(norm(sw[i + 1]))
            mid = s + (e - s) * l1 / (l1 + l2); times[i], times[i + 1] = [s, mid], [mid, e]
    for i in range(n):
        if times[i] is None:
            p = max([k for k in range(i) if times[k]], default=None); q = min([k for k in range(i + 1, n) if times[k]], default=None)
            t0 = times[p][1] if p is not None else 0.0; t1 = times[q][0] if q is not None else t0 + 0.4
            times[i] = [t0, t0 + (t1 - t0) / ((q or n) - (p if p is not None else -1) - 1)]
    return times

def silences(pcm):
    h = int(SR * HOP); fr = pcm[: len(pcm) // h * h].reshape(-1, h)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9); sil = db < db.max() - 36
    runs, i = [], 0
    while i < len(sil):
        if sil[i]:
            j = i
            while j < len(sil) and sil[j]: j += 1
            if (j - i) * HOP >= 0.06: runs.append((i * HOP, j * HOP))
            i = j
        else: i += 1
    return runs

def features(pcm):
    h = int(SR * HOP); n = len(pcm) // h - 4
    fr = np.stack([pcm[i * h: i * h + 4 * h] for i in range(n)]) * np.hanning(4 * h)
    sp = np.abs(np.fft.rfft(fr, axis=1)); fq = np.fft.rfftfreq(4 * h, 1 / SR)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9); cen = (sp * fq).sum(1) / (sp.sum(1) + 1e-9)
    return np.pad(db, (2, 0), constant_values=-120), np.pad(cen, (2, 0))

def energy_fallback(pcm, sw):
    runs = [r for r in silences(pcm) if r[1] - r[0] > 0.18]
    spans = [(a[1], b[0]) for a, b in zip(runs, runs[1:])] or [(0, len(pcm) / SR)]
    chars = np.cumsum([len(norm(w)) + 1 for w in sw]); tot = chars[-1]; t0, t1 = spans[0][0], spans[-1][1]
    return [[t0 + (t1 - t0) * (c - len(norm(w)) - 1) / tot, t0 + (t1 - t0) * c / tot] for w, c in zip(sw, chars)]

def main(audio):
    spec = json.load(open(os.path.join(ROOT, "spec.json")))
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", audio, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                                       capture_output=True, check=True).stdout, np.float32)
    lead = np.argmax(np.abs(pcm) > 0.02) / SR
    trim = lead if lead > 0.3 else 0.0
    pcm = pcm[int(trim * SR):]
    sw = script_words(spec["scenes"])
    cache = os.path.join(B, "words_raw.json")
    tr = json.load(open(cache)) if os.path.exists(cache) else transcribe(pcm, " ".join(s["text"] for s in spec["scenes"][:3]))
    if tr: json.dump(tr, open(cache, "w"), ensure_ascii=False)
    times = align([w["text"] for w in sw], tr) if tr else energy_fallback(pcm, [w["text"] for w in sw])
    db, cen = features(pcm); mx = db.max(); f = lambda t: int(round(t / HOP))
    for k, (s, e) in enumerate(times):
        if k == 0 or not (sw[k]["first"] or re.search(r"[.,:;?!…—-]$", sw[k - 1]["text"])): continue
        i0, i1 = f(max(times[k - 1][0] + 0.1, s - 0.45)), f(s + 0.4)
        qm = np.r_[False, db[i0:i1] < mx - 48, False]; ed = np.flatnonzero(np.diff(qm.astype(int)))
        q0 = i0 + max(zip(ed[::2], ed[1::2]), key=lambda r: r[1] - r[0])[0] if len(ed) else None
        L = q0 and next((j for j in range(q0, i1) if db[j] > mx - 20 or (db[j] > mx - 26 and cen[j] > 800)), None)
        if not L: continue
        q = max(q0, L - 30) + int(np.argmin(db[max(q0, L - 30):L + 1]))
        on = next((j for j in range(q, L) if db[j] > max(db[q] + 10, mx - 45) and (cen[j] > 800 or db[j] > mx - 18)), L)
        if on is not None:
            times[k][0] = on * HOP
            if k: times[k - 1][1] = min(times[k - 1][1], times[k][0])
    times[0][0] = 0.0
    for w, (s, e) in zip(sw, times): w["start"], w["end"] = round(s, 3), round(e, 3)
    json.dump({"trim": trim, "duration": len(pcm) / SR, "words": sw}, open(os.path.join(B, "timing.json"), "w"), ensure_ascii=False, indent=1)
    for w in sw: print(f"{w['scene']:>2} {w['text']:<18} {w['start']:6.2f} {w['end']:6.2f}")

if __name__ == "__main__": main(sys.argv[1])
