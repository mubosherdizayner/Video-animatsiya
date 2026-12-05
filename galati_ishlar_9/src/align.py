import json, re, difflib, sys, numpy as np
APOS = "ʻʼ'`‘’"
def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z']", "", w)
def fold(w):
    w = norm(w).replace("o'", "o").replace("g'", "g").replace("'", "")
    for a, b in (("kh", "h"), ("x", "h"), ("q", "k"), ("sh", "s"), ("ch", "c"), ("ng", "n"), ("g", "k")): w = w.replace(a, b)
    return re.sub(r"[aeiou]", "a", w)
def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()
def align(sw, tr):
    n, m = len(sw), len(tr); D = np.full((n + 1, m + 1), 1e9); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            c = D[i, j]
            if c >= 1e9: continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]['w']), '11'))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1 - sim(sw[i], tr[j]['w'] + tr[j + 1]['w']) + 0.2, '12'))
            if i < n: opts.append((i + 1, j, 0.9, 's0'))
            if j < m: opts.append((i, j + 1, 0.9, '0t'))
            for a, b, cost, k in opts:
                if c + cost < D[a, b]: D[a, b] = c + cost; B[(a, b)] = (i, j, k)
    path, a, b = [], n, m
    while (a, b) != (0, 0):
        i, j, k = B[(a, b)]; path.append((i, j, k)); a, b = i, j
    return path[::-1]
def main(raw, voice_f32, out):
    spec = json.load(open("spec.json")); tr = [w for w in json.load(open(raw)) if norm(w['w']) and w['e'] - w['s'] >= 0.03]
    sw = [{"scene": s["id"], "text": w} for s in spec["scenes"] for w in s.get("text", "").split() if norm(w)]
    t = [None] * len(sw)
    for i, j, k in align([w["text"] for w in sw], tr):
        if k == '11': t[i] = [tr[j]['s'], tr[j]['e']]
        elif k == '12': t[i] = [tr[j]['s'], tr[j + 1]['e']]
    assert all(t), [w for w, x in zip(sw, t) if not x]
    x = np.fromfile(voice_f32, np.float32); hop = 240
    db = 20 * np.log10(np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-6)
    act = np.r_[True, db > db.max() - 40, True]; ch = np.flatnonzero(np.diff(act.astype(int)))
    sil = [(a / 200, b / 200) for a, b in zip(ch[::2], ch[1::2]) if b - a >= 24]
    for k in range(len(sw)):
        s, e = t[k]
        c = [b for a, b in sil if a <= s + 0.1 and s - 0.1 <= b <= min(s + 0.5, e - 0.08)]
        if c: t[k][0] = max(c)
        c = [a for a, b in sil if e - 0.2 <= a <= e + 0.05 and a > t[k][0] + 0.08]
        if c: t[k][1] = min(c)
        if k: t[k - 1][1] = min(t[k - 1][1], t[k][0])
    for sid, i, st in spec.get("timing_overrides", []):
        k = [n for n, w in enumerate(sw) if w["scene"] == sid][i]; t[k][0] = st; t[k - 1][1] = min(t[k - 1][1], st)
    t[0][0] = 0.0
    for k in range(len(t)): t[k][1] = max(t[k][1], t[k][0] + 0.1) if k + 1 == len(t) else min(max(t[k][1], t[k][0] + 0.1), t[k + 1][0])
    for w, (s, e) in zip(sw, t): w["start"], w["end"] = round(s, 3), round(e, 3)
    json.dump(sw, open(out, "w"), ensure_ascii=False, indent=0)
    for w in sw: print(f"{w['scene']:>2} {w['text']:<16} {w['start']:6.2f} {w['end']:6.2f}")
if __name__ == "__main__": main(*sys.argv[1:4])
