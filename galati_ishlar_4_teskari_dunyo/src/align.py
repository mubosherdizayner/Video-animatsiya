# Align script words to faster-whisper words, then refine onsets/ends with audio energy.
import json, re, difflib, sys
import numpy as np, soundfile as sf
from script_data import SCENES

APOS = "ʻʼ'`‘’ʹ′"
def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z']", "", w)
def fold(w):
    w = norm(w).replace("o'", "o").replace("g'", "g").replace("'", "")
    for a, b in [("kh", "h"), ("x", "h"), ("q", "k"), ("sh", "s"), ("ch", "c"), ("ng", "n"), ("w", "v"), ("y", "i")]:
        w = w.replace(a, b)
    return re.sub(r"[aeiou]", "a", w)
def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()

def align(sw, tr):
    n, m = len(sw), len(tr); INF = 1e9
    D = np.full((n + 1, m + 1), INF); B = {}; D[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            c = D[i, j]
            if c >= INF: continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]['w']), '11'))
            if i + 1 < n and j < m: opts.append((i + 2, j + 1, 1 - sim(sw[i] + sw[i + 1], tr[j]['w']) + 0.3, '21'))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1 - sim(sw[i], tr[j]['w'] + tr[j + 1]['w']) + 0.3, '12'))
            if i < n: opts.append((i + 1, j, 0.9, 's0'))
            if j < m: opts.append((i, j + 1, 0.9, '0t'))
            for a, b, cost, k in opts:
                if c + cost < D[a, b]: D[a, b] = c + cost; B[(a, b)] = (i, j, k)
    path = []; a, b = n, m
    while (a, b) != (0, 0):
        i, j, k = B[(a, b)]; path.append((i, j, k)); a, b = i, j
    return path[::-1]

def energy_db(wav, hop=0.005):
    x, sr = sf.read(wav)
    h = int(hop * sr); n = len(x) // h
    e = np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-9
    return 20 * np.log10(e), hop

def main(words_json, wav, out):
    tr = json.load(open(words_json))
    sw = []
    for sid, role, fr, txt in SCENES:
        for k, w in enumerate(txt.split()):
            if norm(w) == "": continue          # bare dash
            sw.append({"scene": sid, "text": w, "first": k == 0})
    path = align([w['text'] for w in sw], tr)
    times = [None] * len(sw)
    for i, j, k in path:
        if k == '11' and sim(sw[i]['text'], tr[j]['w']) > 0.3: times[i] = [tr[j]['s'], tr[j]['e'], 'm']
        elif k == '21':
            s, e = tr[j]['s'], tr[j]['e']; l1, l2 = len(norm(sw[i]['text'])), len(norm(sw[i + 1]['text']))
            mid = s + (e - s) * l1 / (l1 + l2); times[i] = [s, mid, 'split']; times[i + 1] = [mid, e, 'split']
        elif k == '12': times[i] = [tr[j]['s'], tr[j + 1]['e'], 'm2']
    for i in range(len(sw)):
        if times[i] is None:
            p = max([k for k in range(i) if times[k]], default=None)
            q = min([k for k in range(i + 1, len(sw)) if times[k]], default=None)
            t0 = times[p][1] if p is not None else 0.0; t1 = times[q][0] if q is not None else t0 + 0.5
            cnt = (q if q is not None else len(sw)) - (p if p is not None else -1) - 1
            pos = i - (p if p is not None else -1); ds = (t1 - t0) / cnt
            times[i] = [t0 + ds * (pos - 1), t0 + ds * pos, 'interp']
    db, hop = energy_db(wav); mx = db.max(); sil = db < mx - 38
    runs = []; i = 0; n = len(sil)
    while i < n:
        if sil[i]:
            j = i
            while j < n and sil[j]: j += 1
            if (j - i) * hop >= 0.06: runs.append((i * hop, j * hop))
            i = j
        else: i += 1
    # onset snap: a word that starts after a pause starts where that pause ends
    for k, w in enumerate(sw):
        s, e, how = times[k]
        prev_s = times[k - 1][0] if k else -1
        c = [r for r in runs if s - 0.2 <= r[1] <= s + 0.45 and r[0] <= s + 0.08 and r[1] < e - 0.08 and r[1] > prev_s + 0.05]
        if c:
            ns = min(c, key=lambda r: r[1])[1]
            times[k][0] = round(ns, 3); times[k][2] = how + '+on'
            if k and times[k - 1][1] > ns: times[k - 1][1] = ns
    # end snap: a word followed by a pause ends where the pause starts
    for k, w in enumerate(sw):
        s, e, how = times[k]
        nxt = times[k + 1][0] if k + 1 < len(sw) else 1e9
        c = [r for r in runs if e - 0.35 <= r[0] <= e + 0.25 and r[0] > s + 0.08 and r[1] <= nxt + 0.02 and r[1] - r[0] >= 0.12]
        if c:
            times[k][1] = round(min(c, key=lambda r: abs(r[0] - e))[0], 3); times[k][2] += '+end'
    times[0][0] = max(0.0, times[0][0])
    for k, w in enumerate(sw):
        w['start'], w['end'], w['how'] = round(times[k][0], 3), round(times[k][1], 3), times[k][2]
    json.dump(sw, open(out, 'w'), ensure_ascii=False, indent=1)
    for w in sw: print(f"{w['scene']:>3} {w['text']:<22} {w['start']:6.2f} {w['end']:6.2f} {w['how']}")

if __name__ == "__main__": main(*sys.argv[1:4])
