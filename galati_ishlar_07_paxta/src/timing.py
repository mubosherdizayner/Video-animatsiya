import json, os, re, subprocess, sys, difflib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EP = json.load(open(os.path.join(HERE, "episode.json")))
WORK = os.environ.get("WORK", os.path.join(HERE, "..", "work"))
SR, FPS = 48000, EP["output"]["fps"]
TM = EP["timing"]


def load_audio(path, sr=SR):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def energy_db(a, hop=480):
    n = len(a) // hop
    e = np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9
    return 20 * np.log10(e), hop / SR


def norm(w):
    return re.sub(r"[^a-zʻʼ]", "", w.lower().replace("'", "ʻ").replace("’", "ʻ").replace("‘", "ʻ").replace("ʼ", "ʻ")).replace("ʻ", "")


def script_words():
    out = []
    for s in EP["scenes"]:
        for tok in s.get("text", "").split():
            if norm(tok):
                out.append({"scene": s["id"], "raw": tok})
    return out


def whisper_words(audio):
    cache = os.path.join(WORK, "whisper_raw.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    from faster_whisper import WhisperModel
    m = WhisperModel(os.environ.get("WHISPER_DIR", TM["model"]), device="cpu", compute_type="int8", cpu_threads=os.cpu_count())
    a16 = audio[::3].copy()
    prompt = " ".join(s.get("text", "") for s in EP["scenes"])
    segs, _ = m.transcribe(a16, language=TM["language"], word_timestamps=True, beam_size=5, initial_prompt=prompt)
    res = [{"w": w.word, "s": w.start, "e": w.end} for sg in segs for w in sg.words]
    json.dump(res, open(cache, "w"), ensure_ascii=False, indent=0)
    return res


def align(words, ww):
    sc, si = "", []
    for i, w in enumerate(words):
        n = norm(w["raw"]); sc += n; si += [i] * len(n)
    wc, wt = "", []
    for w in ww:
        n = norm(w["w"])
        for k in range(len(n)):
            wt.append(w["s"] + (w["e"] - w["s"]) * k / max(len(n), 1))
        wc += n
    t = [None] * len(sc)
    for a, b, n in difflib.SequenceMatcher(None, sc, wc, autojunk=False).get_matching_blocks():
        for k in range(n):
            t[a + k] = wt[b + k]
    pos = 0
    for i, w in enumerate(words):
        n = len(norm(w["raw"]))
        hit = [(k, t[pos + k]) for k in range(n) if t[pos + k] is not None]
        w["s"] = hit[0][1] - hit[0][0] * 0.07 if hit else None
        w["e"] = max(x["e"] for x in ww if x["s"] <= hit[-1][1] + 1e-6) if hit else None
        pos += n
    known = [i for i, w in enumerate(words) if w["s"] is not None]
    for i, w in enumerate(words):
        if w["s"] is None:
            lo = max([k for k in known if k < i], default=None); hi = min([k for k in known if k > i], default=None)
            w["s"] = words[lo]["s"] + 0.3 * (i - lo) if hi is None else words[hi]["s"] - 0.3 * (hi - i) if lo is None else \
                words[lo]["s"] + (words[hi]["s"] - words[lo]["s"]) * (i - lo) / (hi - lo)
    return words


def fallback(words, audio):
    db, hop = energy_db(audio)
    speech = np.where(db > db.max() - 40)[0] * hop
    total = sum(len(norm(w["raw"])) + 2 for w in words)
    acc = 0
    for w in words:
        w["s"] = float(speech[int(acc / total * (len(speech) - 1))]); acc += len(norm(w["raw"])) + 2
    return words


def refine(words, audio):
    db, hop = energy_db(audio, 240)
    loud = db > db.max() - 40
    edge = np.diff(loud.astype(int))
    offs, ons = np.where(edge == -1)[0] + 1, np.where(edge == 1)[0] + 1
    runs = [(a * hop, b * hop) for a in offs for b in ons[ons > a][:1]]
    prev, anchor = -1.0, (0.0, 0.0)
    for w in words:
        ws, s = w["s"], w["s"]
        lead = [b for a, b in runs if b - a >= 0.1 and a <= ws + 0.25 and ws < b <= w["e"] + 0.1]
        if lead:
            s = lead[-1]; anchor = (ws, s - ws)
        else:
            s = ws + anchor[1] * max(0.0, 1 - (ws - anchor[0]) / 0.8)
            near = [b for a, b in runs if b - a >= 0.04 and s - 0.02 <= b <= s + 0.12]
            if near:
                s = min(near, key=lambda b: abs(b - s))
        w["s"] = prev = max(s, prev + 0.1)
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else len(audio) / SR
        quiet = [a for a, b in runs if w["s"] + 0.08 < a < nxt and b - a >= 0.1]
        w["e"] = min(quiet[0], nxt) if quiet else nxt
    return words


def build():
    os.makedirs(WORK, exist_ok=True)
    audio = load_audio(os.path.join(HERE, EP["audio"]))
    db, hop = energy_db(audio)
    lead = np.argmax(db > db.max() - 40) * hop
    trim = lead - 0.1 if lead > TM["trim_silence_over"] else 0.0
    audio = audio[int(trim * SR):]
    words = script_words()
    try:
        words = align(words, whisper_words(audio))
        method = "faster-whisper"
    except Exception as e:
        print("whisper failed:", e); words = fallback(words, audio); method = "energy"
    words = refine(words, audio)
    inserts = []
    for g in TM["sound_only_gaps"]:
        last = norm(g["after"].split()[-1]); idx = max(i for i, w in enumerate(words) if norm(w["raw"]) == last)
        w, nxt = words[idx], words[idx + 1]["s"]
        pause = nxt - w["e"]
        p = np.floor((w["e"] + min(0.12, pause / 2)) * FPS) / FPS
        inserts.append({"scene": g["scene"], "t": float(p), "dur": 0.0 if pause >= TM["gap_min_existing"] else g["seconds"]})
    shift = lambda t: t + sum(i["dur"] for i in inserts if i["t"] <= t + 1e-9)
    dur = len(audio) / SR + sum(i["dur"] for i in inserts)
    N = int(np.ceil(dur * FPS - 1e-6))
    for w in words:
        w["s"], w["e"] = shift(w["s"]), shift(w["e"])
    starts = []
    for s in EP["scenes"]:
        if s.get("sound_only"):
            ins = next(i for i in inserts if i["scene"] == s["id"])
            starts.append(int(round(shift(ins["t"] - 1e-6) * FPS)))
        else:
            starts.append(0 if not starts else int(round(next(w["s"] for w in words if w["scene"] == s["id"]) * FPS)))
    scenes = [{"id": s["id"], "f0": f0, "f1": f1} for s, f0, f1 in zip(EP["scenes"], starts, starts[1:] + [N])]
    out = {"method": method, "trim": trim, "audio_dur": len(audio) / SR, "frames": N, "inserts": inserts, "scenes": scenes,
           "words": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items()} for w in words]}
    json.dump(out, open(os.path.join(WORK, "timing.json"), "w"), ensure_ascii=False, indent=1)
    for s in scenes:
        print(s["id"], s["f0"], s["f1"], " ".join(f'{w["raw"]}@{w["s"]:.2f}' for w in words if w["scene"] == s["id"]))
    print("frames", N, "dur", dur, "inserts", inserts, "method", method)


if __name__ == "__main__":
    build()
