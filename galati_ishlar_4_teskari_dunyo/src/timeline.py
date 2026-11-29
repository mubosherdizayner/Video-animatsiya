# Build the final timeline: narration cut after «tomdi», 3.6 s sound-only gap for 8a/8b.
import json, re, sys
import numpy as np, soundfile as sf
from script_data import SCENES, GAP, CUT_AFTER

FPS = 30
APOS_MAP = [("O'", "Oʻ"), ("o'", "oʻ"), ("G'", "Gʻ"), ("g'", "gʻ"), ("'", "ʼ")]

def display_word(w):
    """Script word -> subtitle word: proper Uzbek oʻ gʻ ʼ, no « » : — and no trailing . or ,"""
    for a, b in APOS_MAP: w = w.replace(a, b)
    w = re.sub(r"[«»:—]", "", w)
    w = re.sub(r"[.,]+$", "", w)
    return w.strip()

def main(words_json, narr_wav, out):
    words = json.load(open(words_json))
    x, sr = sf.read(narr_wav)
    narr_dur = len(x) / sr
    cut_word = [w for w in words if w['text'].rstrip('.,').lower() == CUT_AFTER][0]
    # cut right after the word: where the word's tail has decayed (energy 45 dB below peak), max +120 ms
    h = int(0.002 * sr); n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1)) + 1e-9); pk = db.max()
    i0 = int(cut_word['end'] / 0.002)
    i = i0
    while i < i0 + 60 and db[i] > pk - 45: i += 1
    cut = round(i * 0.002, 3)
    shift = lambda t: t if t < cut else t + GAP
    total = narr_dur + GAP
    # words on the final timeline
    fw = []
    for w in words:
        fw.append({**w, "start": round(shift(w['start']), 3), "end": round(shift(w['end']), 3),
                   "disp": display_word(w['text'])})
    # scene starts = first word of each scene's text; 8a/8b split the silent span equally
    starts = {}
    for w in fw:
        if w['first'] and w['scene'] not in starts: starts[w['scene']] = w['start']
    starts['1a'] = 0.0
    nine = starts['9a']
    starts['8a'] = cut
    starts['8b'] = round(cut + (nine - cut) / 2, 3)
    ids = [s[0] for s in SCENES]
    scenes = []
    for k, (sid, role, frame, text) in enumerate(SCENES):
        s = starts[sid]; e = starts[ids[k + 1]] if k + 1 < len(ids) else total
        scenes.append({"id": sid, "role": role, "frame": frame, "text": text, "start": s, "end": round(e, 3),
                       "f0": int(round(s * FPS)), "f1": int(round(e * FPS)) if k + 1 < len(ids) else int(round(total * FPS))})
    # subtitles: word on screen from its onset until the next word (max 0.35 s after it ends)
    subs = []
    for k, w in enumerate(fw):
        if not w['disp']: continue
        nxt = fw[k + 1]['start'] if k + 1 < len(fw) else total
        scene_end = [x for x in scenes if x['id'] == w['scene']][0]['end']
        end = min(nxt, w['end'] + 0.35, scene_end)
        subs.append({"text": w['disp'], "scene": w['scene'], "start": w['start'], "end": round(end, 3)})
    def precise_onset(t_final, floor_db=-60):
        # first 2 ms frame above floor_db, searching back from the aligned onset (original timeline)
        t = t_final if t_final < cut else t_final - GAP
        i = int(t / 0.002)
        j = i
        while j > i - 50 and db[j - 1] > floor_db: j -= 1
        if db[j] <= floor_db:
            k = j
            while k < i + 50 and db[k] <= floor_db: k += 1
            j = k
        return round(shift(j * 0.002), 3)
    def wt(scene, txt, key="start"):
        return [w for w in fw if w['scene'] == scene and txt in w['text']][0][key]
    events = {
        "cut": cut, "gap_end": round(cut + GAP, 3), "total": round(total, 4), "narr_dur": round(narr_dur, 4),
        "sardor_shout_start": wt("10", "Sardor"), "sardor_shout_end": wt("10", "Sardor", "end"),
        "davomi": precise_onset(wt("11d", "Davomi")), "dostingizga": wt("11c", "do'stingizga"), "jonating": wt("11c", "jo'nating"),
        "jonating_end": wt("11c", "jo'nating", "end"),
        "sardorga": wt("3b", "Sardorga"), "qoydi_5c": wt("5c", "qo'ydi"), "vafli": wt("2b", "vafli"),
    }
    json.dump({"scenes": scenes, "words": fw, "subs": subs, "events": events}, open(out, "w"), ensure_ascii=False, indent=1)
    for s in scenes: print(f"{s['id']:>3} {s['start']:7.3f} {s['end']:7.3f} ({s['end']-s['start']:.2f}s) f{s['f0']}-{s['f1']}")
    print(events)

if __name__ == "__main__": main(*sys.argv[1:4])
