"""Script words -> final timeline: whisper alignment, energy onset refinement, sound_only silence inserts."""
import json, re, subprocess, difflib, sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FPS, SR = 30, 44100


def norm(s):
    s = s.lower().replace("ʻ", "").replace("'", "").replace("ʼ", "")
    return re.sub(r"[^a-zа-яёўқғҳ]", "", s)


def display(tok):
    tok = tok.replace("«", "").replace("»", "").rstrip(",.:;")
    tok = re.sub(r"([oOgG])'", r"\1ʻ", tok)
    return tok.replace("'", "ʼ")


def load_pcm(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def silences(pcm, thr_db=-46, min_dur=0.07, hop=0.005):
    h = int(hop * SR); n = len(pcm) // h
    db = 10 * np.log10((pcm[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    db = np.convolve(db, np.ones(3) / 3, "same")
    q = np.r_[False, db < thr_db, False].astype(int)
    st, en = np.flatnonzero(np.diff(q) == 1), np.flatnonzero(np.diff(q) == -1)
    return [(a * h / SR, b * h / SR) for a, b in zip(st, en) if (b - a) * h / SR >= min_dur]


def align(script_words, wh):
    """character-level match of script words onto whisper tokens -> (start, end) per script word"""
    s_str, s_pos = "", []
    for w in script_words:
        s_pos.append(len(s_str)); s_str += norm(w)
    w_str, owner = "", []
    for i, t in enumerate(wh):
        n = norm(t["w"]); w_str += n; owner += [i] * len(n)
    sm = difflib.SequenceMatcher(None, s_str, w_str, autojunk=False)
    cmap = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            cmap[a + k] = b + k

    def ctime(ci, edge):
        keys = [c for c in range(ci, len(s_str)) if c in cmap] if edge == "s" else [c for c in range(ci, -1, -1) if c in cmap]
        wi = cmap[keys[0]] if keys else (len(w_str) - 1 if edge == "e" else 0)
        tok = wh[owner[wi]]
        first = owner.index(owner[wi]); ln = owner.count(owner[wi])
        frac = (wi - first + (1 if edge == "e" else 0)) / ln
        return tok["s"] + frac * (tok["e"] - tok["s"])

    out = []
    for i, w in enumerate(script_words):
        a = s_pos[i]; b = a + len(norm(w)) - 1
        out.append([ctime(a, "s"), ctime(b, "e")])
    return out


def ctc_align(pcm, script_words, model):
    """MMS forced aligner (CTC, ONNX): exact char spans of the script over the audio -> (start, end) per word"""
    import onnxruntime as ort, json as js
    vocab = js.load(open(os.path.join(model, "vocab.json")))
    x16 = np.interp(np.arange(0, len(pcm) / SR, 1 / 16000), np.arange(len(pcm)) / SR, pcm).astype(np.float32)
    x16 = (x16 - x16.mean()) / np.sqrt(x16.var() + 1e-7)
    sess = ort.InferenceSession(os.path.join(model, "onnx", "model.onnx"))
    lg = sess.run(None, {"input_values": x16[None]})[0][0]
    lp = lg - lg.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
    chars, wid = [], []
    for i, w in enumerate(script_words):
        for c in norm(w):
            chars.append(vocab[c]); wid.append(i)
    lab = np.zeros(2 * len(chars) + 1, int); lab[1::2] = chars
    S, T = len(lab), lp.shape[0]
    skip = np.zeros(S, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    al = np.full(S, -np.inf); al[:2] = lp[0, lab[:2]]
    bp = np.zeros((T, S), np.int8)
    for t in range(1, T):
        c0, c1 = al, np.r_[-np.inf, al[:-1]]
        c2 = np.where(skip, np.r_[-np.inf, -np.inf, al[:-2]], -np.inf)
        st = np.stack([c0, c1, c2]); k = st.argmax(0)
        al = st[k, np.arange(S)] + lp[t, lab]; bp[t] = k
    s = S - 1 if al[-1] > al[-2] else S - 2
    path = np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= int(bp[t, s])
    sec = len(x16) / 16000 / T
    out = [[None, None] for _ in script_words]
    for t, st in enumerate(path):
        if st % 2:
            w = wid[st // 2]
            out[w][0] = t * sec if out[w][0] is None else out[w][0]
            out[w][1] = (t + 1) * sec
    return out


def refine(times, chars, sil, dur):
    """energy speech chunks; each word joins the chunk holding its whisper end; chunk onset = first word start,
    later words keep whisper starts unless implausible, then spread by character count"""
    edges = [0.0] + [x for a, b in sil for x in (a, b)] + [dur]
    chunks = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2) if edges[i + 1] - edges[i] > 0.05]
    pick = lambda t: min(range(len(chunks)), key=lambda c: max(chunks[c][0] - t, t - chunks[c][1], 0))
    owner = [pick(e - 0.05) for _, e in times]
    for c, (c0, c1) in enumerate(chunks):
        idx = [i for i, o in enumerate(owner) if o == c]
        if not idx:
            continue
        total = sum(len(chars[i]) for i in idx)
        prop, acc = {}, 0
        for i in idx:
            prop[i] = c0 + (c1 - c0) * acc / total; acc += len(chars[i])
        times[idx[0]][0] = c0
        for p, i in zip(idx, idx[1:]):
            s = times[i][0]
            if not (times[p][0] + 0.05 * len(chars[p]) <= s <= c1 - 0.04 * len(chars[i])):
                times[i][0] = max(prop[i], times[p][0] + 0.05 * len(chars[p]))
        for p, i in zip(idx, idx[1:] + [None]):
            times[p][1] = times[i][0] if i is not None else c1


def main():
    ep = json.load(open(os.path.join(HERE, "episode.json")))
    wh = json.load(open(os.path.join(HERE, "whisper_words.json")))
    pcm = load_pcm(os.path.join(ROOT, "assets", "voice.mp3"))
    dur0 = len(pcm) / SR
    sil = silences(pcm)

    words = []  # (scene_id, token)
    for sc in ep["scenes"]:
        for tok in sc.get("text", "").split():
            if norm(tok):
                words.append((sc["id"], tok))
    times = align([t for _, t in words], wh)
    refine(times, [norm(t) for _, t in words], sil, dur0)
    if len(sys.argv) > 1:  # forced-aligner model dir: exact spans, whisper result kept as the check
        ctc = ctc_align(pcm, [t for _, t in words], sys.argv[1])
        for (w0, _), (c0, _), (_, tok) in zip(times, ctc, words):
            if abs(w0 - c0) > 0.12:
                print(f"  whisper/ctc differ: {tok} {w0:.2f} vs {c0:.2f}")
        for wt in ctc:
            b = min((b for a, b in sil), key=lambda b: abs(b - wt[0]))
            wt[0] = b if abs(b - wt[0]) < 0.08 else wt[0]
            a = min((a for a, b in sil), key=lambda a: abs(a - wt[1]))
            wt[1] = a if abs(a - wt[1]) < 0.08 else wt[1]
        times = ctc
    times[0][0] = 0.0  # the voice starts at 0 (no leading silence to trim)

    # silence inserts: before each run of sound_only scenes, at the pause after the previous word
    scenes, inserts = ep["scenes"], []
    for i, sc in enumerate(scenes):
        if sc["role"] == "sound_only" and scenes[i - 1]["role"] != "sound_only":
            last = max(k for k, (sid, _) in enumerate(words) if sid == scenes[i - 1]["id"])
            at = times[last][1] + 0.06
            run = 0.0
            for s2 in scenes[i:]:
                if s2["role"] != "sound_only":
                    break
                run += s2["silence_s"]
            inserts.append([round(at, 4), run])

    def shift(t):
        return t + sum(d for a, d in inserts if a <= t)

    dur = dur0 + sum(d for _, d in inserts)
    n_frames = int(round(dur * FPS))
    out_scenes, k = [], 0
    for i, sc in enumerate(scenes):
        ws = [(display(tok), times[j]) for j, (sid, tok) in enumerate(words) if sid == sc["id"]]
        ws = [{"w": d, "s": round(shift(s), 4), "e": round(shift(e), 4)} for d, (s, e) in ws]
        if i == 0:
            start = 0.0
        elif sc["role"] == "sound_only":
            if scenes[i - 1]["role"] != "sound_only":
                ins = inserts[k]; k += 1; start = shift(ins[0]) - ins[1]
            else:
                start = out_scenes[-1]["start"] + scenes[i - 1]["silence_s"]
        else:
            start = ws[0]["s"]
        out_scenes.append({"id": sc["id"], "start": round(start, 4), "words": ws})
    for i, sc in enumerate(out_scenes):
        sc["end"] = out_scenes[i + 1]["start"] if i + 1 < len(out_scenes) else n_frames / FPS
        sc["f0"] = int(round(sc["start"] * FPS)); sc["f1"] = int(round(sc["end"] * FPS))
    json.dump({"fps": FPS, "frames": n_frames, "duration": n_frames / FPS, "voice_duration": dur,
               "inserts": inserts, "scenes": out_scenes},
              open(os.path.join(HERE, "timing.json"), "w"), ensure_ascii=False, indent=1)
    for sc in out_scenes:
        print(sc["id"], f'{sc["start"]:.3f}-{sc["end"]:.3f} [{sc["f0"]}-{sc["f1"]})',
              " ".join(f'{w["w"]}@{w["s"]:.2f}' for w in sc["words"]))
    print("inserts", inserts, "duration", dur, "frames", n_frames)


if __name__ == "__main__":
    main()
