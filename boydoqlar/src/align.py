import json, re, sys, difflib, numpy as np
APOS = "ʻʼ'`‘’"
ONES = "nol bir ikki uch to'rt besh olti yetti sakkiz to'qqiz".split()
TENS = ["", "o'n", "yigirma", "o'ttiz", "qirq", "ellik", "oltmish", "yetmish", "sakson", "to'qson"]

def num_words(n):
    out = []
    if n >= 1000: out += [ONES[n // 1000], "ming"]; n %= 1000
    if n >= 100: out += [ONES[n // 100], "yuz"]; n %= 100
    if n >= 10: out.append(TENS[n // 10]); n %= 10
    if n: out.append(ONES[n])
    return " ".join(out) or "nol"

def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z0-9' -]", "", w)

def fold(w):
    w = norm(w).replace(" ", "").replace("-", "").replace("o'", "o").replace("g'", "g").replace("'", "")
    for a, b in (("kh", "h"), ("x", "h"), ("q", "k"), ("sh", "s"), ("ch", "c"), ("ng", "n")): w = w.replace(a, b)
    return re.sub(r"[aeiou]", "a", w)

def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()

def prep(tr):
    out = []
    for t in tr:
        w = t["w"].strip()
        if w.startswith("-") and out: out[-1]["w"] += w; out[-1]["e"] = t["e"]
        else: out.append({"w": w, "s": t["s"], "e": t["e"]})
    for t in out:
        m = re.match(r"(\d+)(-?\w*)", norm(t["w"]))
        if m: t["w"] = num_words(int(m.group(1))) + ("inchi" if m.group(2).strip("-") else "")
    return out

def script_words(scenes):
    return [{"scene": sc["id"], "text": w, "k": k} for sc in scenes
            for k, w in enumerate(x for x in sc["text"].split() if re.search(r"\w", x))]

def align(sw, tr):
    n, m, INF = len(sw), len(tr), 1e9
    D = np.full((n + 1, m + 1), INF); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i, j] >= INF: continue
            opts = [(i + g, j + 1, 1 - sim(" ".join(x["text"] for x in sw[i:i + g]), tr[j]["w"]) + 0.25 * (g - 1)) for g in (1, 2, 3) if i + g <= n and j < m]
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1 - sim(sw[i]["text"], tr[j]["w"] + tr[j + 1]["w"]) + 0.3))
            if i < n: opts.append((i + 1, j, 0.9))
            if j < m: opts.append((i, j + 1, 0.9))
            for a, b, c in opts:
                if D[i, j] + c < D[a, b]: D[a, b] = D[i, j] + c; B[a, b] = (i, j)
    times, a, b = [None] * n, n, m
    while (a, b) != (0, 0):
        i, j = B[a, b]
        if a > i and b > j:
            s, e = tr[j]["s"], tr[b - 1]["e"]; L = [len(fold(x["text"])) for x in sw[i:a]]; c = np.cumsum([0] + L) / sum(L)
            for k in range(a - i): times[i + k] = [s + (e - s) * c[k], s + (e - s) * c[k + 1]]
        a, b = i, j
    for i in range(n):
        if times[i] is None:
            p = next(k for k in range(i, -1, -1) if times[k]); q = next(k for k in range(i, n) if times[k])
            times[i] = [times[p][1], times[q][0]]
    return times

def silences(wav, rel, min_dur, hop=0.01):
    x = np.fromfile(wav, np.float32); h = int(16000 * hop)
    db = 20 * np.log10(np.sqrt((x[:len(x) // h * h].reshape(-1, h) ** 2).mean(1)) + 1e-9)
    sil, runs, i = db < db.max() - rel, [], 0
    while i < len(sil):
        j = i
        while j < len(sil) and sil[j]: j += 1
        if (j - i) * hop >= min_dur: runs.append((i * hop, j * hop))
        i = max(j, i + 1)
    return runs

def fix_tokens(tr, runs):
    for a, b in runs:
        for k, t in enumerate(tr):
            if a - 0.15 <= t["s"] <= b + 0.1 and t["e"] > b + 0.05:
                t["s"] = b
                if k: tr[k - 1]["e"] = min(tr[k - 1]["e"], a)
                break
    return tr

def snap(times, runs, pauses):
    for k, (s, e) in enumerate(times):
        if any(abs(s - p[1]) < 0.011 for p in pauses): continue
        c = [r[1] for r in runs if max(s - 0.05, times[k - 1][0] + 0.1 if k else 0) <= r[1] <= min(s + 0.25, e)]
        if c:
            times[k][0] = min(c, key=lambda r: abs(r - s - 0.12))
            if k and times[k - 1][1] > times[k][0]: times[k - 1][1] = times[k][0]
    times[0][0] = 0.0
    return times

if __name__ == "__main__":
    spec, words, wav, out = sys.argv[1:5]
    sw = script_words(json.load(open(spec))["scenes"])
    pauses = silences(wav, 32, 0.15)
    times = snap(align(sw, fix_tokens(prep(json.load(open(words))), pauses)), silences(wav, 34, 0.03), pauses)
    for w, (s, e) in zip(sw, times): w["start"], w["end"] = round(s, 3), round(max(e, s + 0.05), 3)
    json.dump(sw, open(out, "w"), ensure_ascii=False, indent=0)
    for w in sw: print(f"{w['scene']:>2} {w['text']:<18} {w['start']:6.2f} {w['end']:6.2f}")
