# Word timestamps (faster-whisper) aligned to the script, silent gaps inserted -> timing.json + voice.f32
import json, re, sys, difflib, numpy as np
SR, HOP = 48000, 0.005
spec = json.load(open("spec.json"))
APOS = "ʻʼ'`‘’"

def fold(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "")
    w = re.sub(r"[^a-z]", "", w).replace("x", "h").replace("q", "k").replace("sh", "s").replace("ch", "c")
    return re.sub(r"[aeiou]+", "a", w)
def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()

def script_words():
    out = []
    for sc in spec["scenes"]:
        q, brk, k = False, False, 0
        for t in sc.get("text", "").split():
            if not re.search(r"\w", t): brk = True; continue
            q = q or "«" in t
            out.append({"scene": sc["id"], "text": t, "first": k == 0, "quote": q, "brk": brk})
            q, brk, k = q and "»" not in t, False, k + 1
    return out

def transcribe(x, model_dir):
    from faster_whisper import WhisperModel
    m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4)
    prompt = " ".join(s.get("text", "") for s in spec["scenes"])
    from scipy.signal import resample_poly
    segs, _ = m.transcribe(resample_poly(x, 1, 3).astype(np.float32), language="uz", word_timestamps=True, beam_size=5, initial_prompt=prompt)
    return [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]

def align(sw, tr):
    n, m = len(sw), len(tr); D = np.full((n + 1, m + 1), 1e9); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i, j] >= 1e9: continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]["w"])))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1.3 - sim(sw[i], tr[j]["w"] + tr[j + 1]["w"])))
            if i + 1 < n and j < m: opts.append((i + 2, j + 1, 1.3 - sim(sw[i] + sw[i + 1], tr[j]["w"])))
            if i < n: opts.append((i + 1, j, 0.9))
            if j < m: opts.append((i, j + 1, 0.9))
            for a, b, c in opts:
                if D[i, j] + c < D[a, b]: D[a, b] = D[i, j] + c; B[(a, b)] = (i, j)
    path, ab = [], (n, m)
    while ab != (0, 0): path.append((B[ab], ab)); ab = B[ab]
    T = [None] * n
    for (i, j), (a, b) in path[::-1]:
        if a - i == 1 and b - j >= 1: T[i] = [tr[j]["s"], tr[b - 1]["e"]]
        elif a - i == 2 and b - j == 1:
            s, e = tr[j]["s"], tr[j]["e"]; l1, l2 = len(fold(sw[i])), len(fold(sw[i + 1]))
            mid = s + (e - s) * l1 / (l1 + l2); T[i], T[i + 1] = [s, mid], [mid, e]
    for i in range(n):  # spread unmatched words by character count
        if T[i] is None:
            p = max([k for k in range(i) if T[k]], default=None); q = min([k for k in range(i, n) if T[k]], default=None)
            t0 = T[p][1] if p is not None else 0.0; t1 = T[q][0] if q is not None else t0 + 0.5
            ks = list(range((p if p is not None else -1) + 1, q if q is not None else n)); L = [len(sw[k]) for k in ks]
            c = np.cumsum([0] + L) / sum(L)
            for k, a, b in zip(ks, c[:-1], c[1:]): T[k] = [t0 + (t1 - t0) * a, t0 + (t1 - t0) * b]
    return T

def energy_db(x):
    h = int(HOP * SR); n = len(x) // h
    return 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-9)

def runs_of(db, thr=38, min_len=0.06):
    sil = db < db.max() - thr; runs, i = [], 0
    while i < len(sil):
        j = i
        while j < len(sil) and sil[j] == sil[i]: j += 1
        if sil[i] and (j - i) * HOP >= min_len: runs.append((i * HOP, j * HOP))
        i = j
    return runs

def bands(x):
    from scipy.signal import butter, sosfilt
    h = int(0.01 * SR); f = lambda y: 20 * np.log10(np.sqrt((y[:len(y) // h * h].reshape(-1, h) ** 2).mean(1)) + 1e-9)
    return f(sosfilt(butter(4, 1000, "lp", fs=SR, output="sos"), x)), f(sosfilt(butter(4, 3000, "hp", fs=SR, output="sos"), x))

def consonant_onset(word, s, lo, hi):
    """onset of a phrase head with no pause before it: sibilant start or stop closure, 10 ms grid"""
    c = word.lstrip("«").lower()[:1]; i0 = int((s - 0.05) * 100)
    if c in "szjc":
        w = np.arange(i0, i0 + 40); thr = hi[w].max() - 12
        ok = (hi[w] > thr) & (hi[w] > lo[w] + 5)
        for k in range(len(w) - 3):
            if ok[k:k + 3].all(): return w[k] / 100
    if c in "bdgptkq":
        w = np.arange(i0, i0 + 25); ok = lo[w] < lo[w].min() + 6
        return next(w[k] for k in range(len(w)) if ok[k:k + 4].all() or k == len(w) - 1) / 100
    return s

def refine(T, sw, db, x):
    """phrase onsets -> end of the pause whisper skipped; words inside a phrase mapped linearly, then snapped to short pauses"""
    runs = runs_of(db)
    heads = [k for k in range(len(sw)) if k == 0 or sw[k]["first"] or sw[k]["brk"] or re.search(r"[.,:!?…»]$", sw[k - 1]["text"])]
    on = {}
    for k in heads:
        c = [r for r in runs if T[k][0] - 0.15 <= r[1] <= T[k][0] + 0.6 and r[1] - r[0] >= 0.12]
        c = c or [r for r in runs if T[k][0] <= r[1] <= T[k][0] + 0.35]
        on[k] = max(c, key=lambda r: r[1] - r[0]) if c else None
    lo, hi = bands(x)
    R = [t[:] for t in T]
    for n, k in enumerate(heads):
        end = heads[n + 1] if n + 1 < len(heads) else len(sw)
        a0, b0 = T[k][0], T[end - 1][1]
        A = on[k][1] if on[k] else (a0 if k == 0 else consonant_onset(sw[k]["text"], a0, lo, hi))
        nxt = on.get(end)
        B = nxt[0] if nxt else (runs[-1][0] if end == len(sw) else b0)
        f = lambda t: A + (t - a0) * (B - A) / max(b0 - a0, 1e-3)
        for i in range(k, end): R[i] = [f(T[i][0]), f(T[i][1])]
        for i in range(k + 1, end):
            c = [r for r in runs if abs(r[1] - R[i][0]) <= 0.12]
            if c: R[i][0] = min(c, key=lambda r: abs(r[1] - R[i][0]))[1]; R[i - 1][1] = min(R[i - 1][1], min(c, key=lambda r: abs(r[1] - R[i][0]))[0])
    for i in range(1, len(R)): R[i - 1][1] = min(R[i - 1][1], R[i][0])
    return R

def main(model_dir, raw, out_voice):
    x = np.fromfile(raw, dtype=np.float32)
    sw = script_words()
    try: tr = json.load(open("whisper_words.json"))
    except OSError:
        tr = transcribe(x, model_dir); json.dump(tr, open("whisper_words.json", "w"), ensure_ascii=False, indent=0)
    db = energy_db(x)
    T = refine(align([w["text"] for w in sw], tr), sw, db, x)
    # silent gaps: the pause after the anchor word becomes exactly the silent scenes' total length
    gaps = []
    ids = [s["id"] for s in spec["scenes"]]; S = {s["id"]: s for s in spec["scenes"]}
    k = 0
    while k < len(ids):
        if "silence_s" in S[ids[k]]:
            j = k
            while j < len(ids) and "silence_s" in S[ids[j]]: j += 1
            prev_last = max(i for i, w in enumerate(sw) if w["scene"] < ids[k])
            gaps.append({"word": prev_last, "scenes": ids[k:j], "len": sum(S[i]["silence_s"] for i in ids[k:j])})
            k = j
        else: k += 1
    pieces, cur, shift, shifts = [], 0, 0.0, []
    for g in gaps:
        e0, s1 = T[g["word"]][1], T[g["word"] + 1][0]
        cut = int(round((e0 + s1) / 2 * SR)); add = g["len"] - (s1 - e0)
        pieces += [x[cur:cut], np.zeros(int(round(add * SR)), np.float32)]; cur = cut
        shifts.append((g["word"] + 1, add)); g.update(t0=e0 + shift); shift += add
    pieces.append(x[cur:]); y = np.concatenate(pieces)
    y = np.pad(y, (0, int(np.ceil(len(y) / SR * 30 - 1e-6)) * SR // 30 - len(y))); y.tofile(out_voice)
    acc = 0.0
    for i in range(len(sw)):
        acc += sum(a for w, a in shifts if w == i)
        sw[i]["start"], sw[i]["end"] = round(T[i][0] + acc, 3), round(T[i][1] + acc, 3)
    sw[0]["start"] = 0.0
    scenes = []
    for sc in spec["scenes"]:
        ws = [w for w in sw if w["scene"] == sc["id"]]
        if ws: t0 = ws[0]["start"]
        else:
            g = next(g for g in gaps if sc["id"] in g["scenes"])
            t0 = g["t0"] + sum(S[i]["silence_s"] for i in g["scenes"] if i < sc["id"])
        scenes.append({"id": sc["id"], "t0": round(t0, 3)})
    json.dump({"duration": round(len(y) / SR, 4), "gaps": gaps, "scenes": scenes, "words": sw}, open("timing.json", "w"), ensure_ascii=False, indent=1)
    for w in sw: print(f"{w['scene']:>2} {w['text']:<18} {w['start']:7.3f} {w['end']:7.3f}")
    print("duration", len(y) / SR, "gaps", gaps)

if __name__ == "__main__": main(*sys.argv[1:4])
