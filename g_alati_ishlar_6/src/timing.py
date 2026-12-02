"""Insert the sound-only gaps, get word timestamps (faster-whisper) and align them to the script text."""
import json, re, sys, difflib, subprocess, os
import numpy as np

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = json.load(open(f"{ROOT}/prompt.json"))
APOS = "ʻʼ'`‘’"
GAPS = [("qoldi", 10, 2.0), ("olardi", 17, 3.0)]          # (last word, its scene, seconds)


def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z']", "", w)


def fold(w):
    w = norm(w).replace("'", "").replace("x", "h").replace("q", "k").replace("sh", "s").replace("ch", "c")
    return re.sub(r"[aeiou]+", "a", w)


def sim(a, b): return difflib.SequenceMatcher(None, fold(a), fold(b)).ratio()


def db_env(a, hop=0.01):
    n = int(hop * SR); k = len(a) // n
    return 20 * np.log10(np.sqrt((a[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)


def whisper(a, model):
    import hashlib
    cache = f"{ROOT}/build/whisper_{hashlib.md5(a.tobytes()).hexdigest()[:12]}.json"
    if os.path.exists(cache): return json.load(open(cache))
    from faster_whisper import WhisperModel
    a16 = np.interp(np.arange(0, len(a), SR / 16000), np.arange(len(a)), a).astype(np.float32)
    m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
    segs, _ = m.transcribe(a16, language="uz", word_timestamps=True, beam_size=5,
                           initial_prompt="Feruza, Nilufar, Mubosher, Sherzod, Rustam, Sardor, Dev. Ziyofat, hovuz, ko'zoynak.")
    out = [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]
    json.dump(out, open(cache, "w"), ensure_ascii=False)
    return out


def script_words():
    out = []
    for sc in P["scenes"]:
        toks = [t for t in sc.get("text", "").split() if norm(t)]
        out += [{"scene": sc["id"], "raw": t, "first": i == 0} for i, t in enumerate(toks)]
    return out


def align(sw, tr):
    n, m = len(sw), len(tr); INF = 1e9
    D = np.full((n + 1, m + 1), INF); D[0, 0] = 0; B = {}
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i, j] >= INF: continue
            opts = []
            if i < n and j < m: opts.append((i + 1, j + 1, 1 - sim(sw[i], tr[j]["w"])))
            if i + 1 < n and j < m: opts.append((i + 2, j + 1, 1.3 - sim(sw[i] + sw[i + 1], tr[j]["w"])))
            if i < n and j + 1 < m: opts.append((i + 1, j + 2, 1.3 - sim(sw[i], tr[j]["w"] + tr[j + 1]["w"])))
            if i < n: opts.append((i + 1, j, 0.9))
            if j < m: opts.append((i, j + 1, 0.9))
            for a, b, c in opts:
                if D[i, j] + c < D[a, b]: D[a, b] = D[i, j] + c; B[(a, b)] = (i, j)
    times = [None] * n; a, b = n, m
    while (a, b) != (0, 0):
        i, j = B[(a, b)]
        if a - i == 1 and b - j >= 1: times[i] = [tr[j]["s"], tr[b - 1]["e"]]
        elif a - i == 2:                                   # one whisper word = two script words: split by letters
            s, e = tr[j]["s"], tr[j]["e"]; l1, l2 = len(norm(sw[i])), len(norm(sw[i + 1]))
            mid = s + (e - s) * l1 / (l1 + l2); times[i], times[i + 1] = [s, mid], [mid, e]
        a, b = i, j
    assert all(times), [sw[i] for i, t in enumerate(times) if not t]
    return times


def voiced(a, hop=0.01):
    """Per hop: True where the sound is voice (most energy below 900 Hz), not breath or hiss."""
    n = int(hop * SR); k = len(a) // n - 1; win = np.hanning(2 * n); f = np.fft.rfftfreq(2 * n, 1 / SR)
    X = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(a, 2 * n)[::n][:k] * win, axis=1)) ** 2
    return np.append(X[:, (f > 70) & (f < 900)].sum(1) / (X.sum(1) + 1e-12) > 0.3, False)


def refine(times, env, vo, words):
    """Snap word starts to the audio: a word never starts inside a pause (move to the pause end, or to the voice
    after a breath), else to the strongest energy onset within ±0.2 s; starts stay in order."""
    top = env.max(); quiet = env < top - 45; voice = vo[:len(env)] & (env > top - 30); runs, i = [], 0
    while i < len(env):
        r = i
        while i < len(env) and quiet[i]: i += 1
        if i - r >= 3: runs.append((r, i))
        i += 1
    prev = -1
    for t, w in zip(times, [''] + words):
        prev += 0.085 * max(1, len(re.findall(r"[aeiou]", norm(w))))     # earliest start: ~85 ms per syllable before
        k = int(round(t[0] / 0.01)); ke = int(round(t[1] / 0.01))
        ends = [r1 for r0, r1 in runs if (r0 - 20 <= k < r1 or abs(r1 - k) <= 25) and r0 < ke - 3 and r1 * 0.01 > prev]
        if ends:
            e = min(ends, key=lambda x: abs(x - k))
            j = next((i for i in range(e, min(e + 50, len(env))) if voice[i]), e)
            s = (j - 3 if j - e > 12 else e) * 0.01
        else:
            lo, hi = max(k - 20, int(prev / 0.01) + 1, 1), min(k + 20, len(env) - 9)       # strong onsets only
            cand = [(env[i + 1:i + 9].max() - env[i] - abs(i - k), i) for i in range(lo, hi)
                    if env[i] <= min(env[i - 1], env[i + 1]) and (env[i] < top - 34 or env[i + 1:i + 9].max() - env[i] >= 15)]
            s = (max(cand)[1] + 1) * 0.01 if cand else t[0]
        t[0] = prev = max(s, prev)
    for a, b in zip(times, times[1:]): a[1] = min(max(a[1], a[0] + 0.08), b[0])
    return times


def main(mp3, model, out_wav, out_json):
    raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", mp3, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                                       capture_output=True, check=True).stdout, np.float32).copy()
    env = db_env(raw); lead = np.argmax(env > env.max() - 40) * 0.01
    if lead > 0.3: raw = raw[int((lead - 0.1) * SR):]
    tr1 = whisper(raw, model); env = db_env(raw); quiet = env < env.max() - 35
    pieces, pos, inserts = [], 0, []
    for word, _, sec in GAPS:
        j = next(j for j, w in enumerate(tr1) if fold(w["w"]).startswith(fold(word)) and (not inserts or w["s"] > inserts[-1][0]))
        k1, k2 = int(tr1[j]["e"] / 0.01), int(tr1[j + 1]["s"] / 0.01) + 30
        runs, i = [], k1                                    # longest quiet run between the word and the next one
        while i < k2:
            r = i
            while i < k2 and quiet[i]: i += 1
            runs.append((i - r, r, i)); i += 1
        _, r0, r1 = max(runs); cut = int((r0 + r1) / 2 * 0.01 * SR)
        pieces += [raw[pos:cut], np.zeros(int(sec * SR), np.float32)]; pos = cut
        inserts.append((cut / SR, sec))
    pieces.append(raw[pos:]); voice = np.concatenate(pieces)
    nfr = int(np.ceil(len(voice) / SR * 30 - 1e-6)); voice = np.pad(voice, (0, nfr * SR // 30 - len(voice)))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", "pcm_f32le", out_wav],
                   input=voice.tobytes(), check=True)
    tr = whisper(voice, model)
    sw = script_words()
    times = refine(align([w["raw"] for w in sw], tr), db_env(voice), voiced(voice), [w["raw"] for w in sw])
    for w, t in zip(sw, times): w["s"], w["e"] = round(t[0], 3), round(t[1], 3)
    gap_t, acc = [], 0.0
    for t, sec in inserts: gap_t.append(t + acc); acc += sec
    starts = {}
    for w in sw:
        if w["first"]: starts[w["scene"]] = w["s"]
    starts[1] = 0.0
    starts[11] = gap_t[0]; starts[18] = gap_t[1]; starts[19] = gap_t[1] + 1.2
    json.dump({"duration": nfr / 30, "frames": nfr, "gaps": gap_t, "whisper": tr, "words": sw,
               "scene_start": {str(k): starts[k] for k in sorted(starts)}}, open(out_json, "w"), ensure_ascii=False, indent=1)
    print("frames", nfr, "gaps", gap_t)
    for w in sw: print(f"{w['scene']:>2} {w['raw']:<16}{w['s']:7.2f}{w['e']:7.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
