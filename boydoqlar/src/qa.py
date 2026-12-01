import json, os, re, subprocess, sys, wave
import numpy as np
import render as r

out = sys.argv[1]; res = {}
def probe(sel, key): return subprocess.run(["ffprobe", "-v", "error", "-select_streams", sel, "-show_entries", key, "-of", "default=nw=1:nk=1", out], capture_output=True, text=True).stdout.split()
def grab(f):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf", f"select=eq(n\\,{f})", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(r.H, r.W, 3).astype(np.float32)
def psnr(a, b): return 10 * np.log10(255 ** 2 / max(((a - b) ** 2).mean(), 1e-9))

v = probe("v:0", "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames"); a = probe("a:0", "stream=codec_name,duration")
vd = float(probe("v:0", "stream=duration")[0])
res["format"] = dict(video=v, audio=a, ok=v[:4] == ["h264", "1080", "1920", "yuv420p"] and v[4] == "30/1" and a[0] == "aac")
res["frames"] = dict(total=int(v[5]), expected=r.N, ok=int(v[5]) == r.N and sum(r.F1[s] - r.F0[s] for s in r.SIDS) == r.N)
res["duration"] = dict(video=vd, audio=r.DUR, ok=abs(vd - r.DUR) < 1 / r.FPS)

checks = []
for sid, word in [(2, "saqlangan"), (7, "aldov"), (10, "izohga"), (18, "chiqdi")]:
    t = r.wt(sid, word) + .1; f = round(t * r.FPS); shown = [w for w in r.WORDS if round(w["start"] * r.FPS) <= f][-1]
    checks.append(dict(t=round(t, 2), scene=max(s for s in r.SIDS if r.F0[s] <= f), word=shown["text"], psnr=round(psnr(grab(f), r.frame(f).astype(np.float32)), 1)))
res["sync_frames"] = dict(checks=checks, ok=all(c["psnr"] > 33 and c["scene"] == s for c, s in zip(checks, (2, 7, 10, 18))))
res["scene_starts"] = {s: dict(first_word=r.swords(s)[0]["text"], t=r.T0[s], frame=r.F0[s]) for s in r.SIDS}

f0 = r.frame(0); gold = (np.abs(f0[int(.17 * r.H):int(.24 * r.H)].astype(int) - r.GOLD).sum(2) < 40).sum()
res["hook_frame0"] = dict(gold_text_pixels=int(gold), first_scene_image=r.L[1]["img"], ok=gold > 500)

joins = [round(psnr(grab(r.F0[s] - 1), grab(r.F0[s])), 1) for s in r.SIDS[1:]]
res["segment_joins"] = dict(psnr_prev_vs_first=joins, ok=max(joins) < 40)

vo = np.frombuffer(wave.open(r.VOICE).readframes(10 ** 9), np.int16).astype(np.float32)
mx = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-ac", "1", "-ar", "48000", "-f", "s16le", "-"], capture_output=True).stdout
mx = np.frombuffer(mx, np.int16).astype(np.float32)[:len(vo)]; g = (mx @ vo) / (vo @ vo); sf = mx - g * vo
db = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
res["voice_vs_sfx"] = dict(voice_rms_db=round(db(g * vo), 1), sfx_rms_db=round(db(sf), 1), ok=db(g * vo) - db(sf) > 12)

subs = [r.disp(w["text"]) for w in r.WORDS if w["scene"] != 18]
wide = [s for s in subs if r.text_spr(s, r.fit_size(s, 104, r.W - 2 * r.MARGIN)).width - 28 > r.W - 2 * r.MARGIN]
res["subtitles_in_frame"] = dict(too_wide=wide, y=r.SUB_Y / r.H, ok=not wide)
els = r.end_layout(); boxes = [(x - s.width / 2 + 16, y - s.height / 2, x + s.width / 2 - 16, y + s.height / 2) for (s, m), x, y, ta, sp in els]
res["end_card_safe_zone"] = dict(min_x=round(min(b[0] for b in boxes)), max_x=round(max(b[2] for b in boxes)), min_y=round(min(b[1] for b in boxes)), max_y=round(max(b[3] for b in boxes)),
    ok=min(b[0] for b in boxes) >= r.MARGIN - 1 and max(b[2] for b in boxes) <= r.W - r.MARGIN + 1 and min(b[1] for b in boxes) > .1 * r.H and max(b[3] for b in boxes) < .8 * r.H)
res["end_card_timing"] = dict(line1=round(els[0][3], 2), chiqdi=r.wt(18, "chiqdi"), names=[round(e[3], 2) for e in els if e[4] is not None], rahmat=r.wt(18, "rahmat"),
    keyingisida=r.wt(18, "keyingisida"), line3=[round(e[3], 2) for e in els[len(els) - 7:]], shine_from=round(r.N / r.FPS - .8, 2),
    names_not_spoken=not any(r.key(n) in {r.key(w["text"]) for w in r.WORDS} for n in r.SPEC["end_card"]["names"]))
res["letters"] = dict(sample=[s for s in subs if re.search("[ʻʼ]", s)], ascii_apostrophes=[s for s in subs if "'" in s], ok=not any("'" in s for s in subs))
cut = (round(r.TT(1, .55) * r.FPS) + 4); res["cut_1a_1b"] = dict(cut_frame=cut, tup_at=round(cut / r.FPS, 3), image_before=r.L[1]["img"], image_after="1b")
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qa_results.json"), "w"), ensure_ascii=False, indent=1, default=float)
for k, x in res.items(): print(k, "OK" if x.get("ok", True) else "FAIL", {a: b for a, b in x.items() if a != "ok"} if isinstance(x, dict) else x)
