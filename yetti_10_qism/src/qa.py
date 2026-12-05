# QA on the final MP4: timing, frames, sync, levels, subtitles, joins, smoothness -> qa_results.json + check frames
import json, sys, subprocess, numpy as np
from PIL import Image
import video as V, audio as A

def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=codec_name,width,height,r_frame_rate,pix_fmt,nb_read_frames,duration",
                          "-of", "json", path], capture_output=True, text=True).stdout
    return json.loads(out)["streams"]

def grab(path, idx):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, V.H, V.W, 3)

def psnr(a, b): return 10 * np.log10(255 ** 2 / (((a.astype(float) - b.astype(float)) ** 2).mean() + 1e-9))

def shift(a, b):
    g = lambda x: x.astype(float).mean(2)[::2, ::2]
    fa, fb = np.fft.fft2(g(a) - g(a).mean()), np.fft.fft2(g(b) - g(b).mean())
    r = np.fft.ifft2(fa * fb.conj() / (np.abs(fa * fb.conj()) + 1e-9)).real; y, x = np.unravel_index(r.argmax(), r.shape)
    m, c, p = r[y, x - 1], r[y, x], r[y, (x + 1) % r.shape[1]]
    x = x + .5 * (m - p) / (m - 2 * c + p); x = x - r.shape[1] if x > r.shape[1] / 2 else x
    return round(2 * x, 2)

def main(final, mix_wav, voice_f32, outdir):
    res = {}; st = probe(final); v = next(s for s in st if s["codec_name"] == "h264"); a = next(s for s in st if s["codec_name"] == "aac")
    nfr = int(v["nb_read_frames"]); dur = V.NF / V.FPS
    res["format"] = f'{v["width"]}x{v["height"]} {v["r_frame_rate"]} {v["pix_fmt"]} h264 + aac'
    res["frames"] = dict(video=nfr, expected=V.NF, ok=nfr == V.NF)
    res["duration"] = dict(video=float(v["duration"]), audio=float(a["duration"]), voice_with_gaps=dur, ok=abs(float(v["duration"]) - dur) < 1 / V.FPS)
    ws = [next(w for w in V.WORDS if w["scene"] == k) for k in (3, 13, 23, 31)]
    idx = [w["f"] for w in ws]; got = grab(final, idx)
    res["sync_words"] = []
    for w, g in zip(ws, got):
        ref = V.frame(w["f"]); prev = V.frame(w["f"] - 1)
        Image.fromarray(g).save(f"{outdir}/qa_{w['f']:04d}.png")
        res["sync_words"].append(dict(word=w["text"], t=w["start"], frame=w["f"], scene=V.scene_of(w["f"]), expected_scene=w["scene"],
                                      psnr_vs_render=round(psnr(g, ref), 1), psnr_vs_prev=round(psnr(g, prev), 1)))
    f0 = grab(final, [0])[0]; Image.fromarray(f0).save(f"{outdir}/qa_0000.png")
    res["hook_frame0"] = dict(psnr_vs_render=round(psnr(f0, V.frame(0)), 1))
    joins = [V.START[k] for k in V.IDS[1:]]; fr = grab(final, sorted(set(joins + [j - 1 for j in joins])))
    mp = dict(zip(sorted(set(joins + [j - 1 for j in joins])), fr))
    res["joins"] = dict(min_psnr=round(min(psnr(mp[i], V.frame(i)) for i in mp), 1), checked=len(mp))
    vo = np.fromfile(voice_f32, np.float32)
    sil = {}
    for k in (5, 6, 15, 16):
        s0, s1 = V.START[k] / V.FPS, V.END[k] / V.FPS; seg = vo[int(s0 * A.SR) + 2400:int(s1 * A.SR) - 2400]
        sil[k] = dict(seconds=round(s1 - s0, 3), expected=V.SC[k]["silence_s"], voice_peak=float(np.abs(seg).max()))
    res["silent_scenes"] = sil
    bus, loud = A.build(); vv = vo.astype(float) * .89 / np.abs(vo).max(); e = A.filt(np.abs(vv), "lowpass", 8)
    speech = e > e.max() * .08; duck = 1 - .5 * np.clip(e / (e.max() * .08), 0, 1); s = (bus[:len(vv)] * duck)
    rms = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-12)
    res["levels_db"] = dict(voice_rms_in_speech=round(rms(vv[speech]), 1), sfx_rms_in_speech=round(rms(s[speech]), 1),
                            margin=round(rms(vv[speech]) - rms(s[speech]), 1), roar_peak_silent=round(20 * np.log10(np.abs(loud).max()), 1))
    widths = []
    for w in V.WORDS:
        txt = V.uz(w["text"].strip("«»,.:")); spr = V.text_sprite(txt, 124, V.YELLOW if w["quote"] else V.WHITE, maxw=5000)
        widths.append((spr.width - 80) * min(1, 860 / (spr.width - 80)) * 1.1)
    res["subtitle_max_width_px"] = dict(max=round(max(widths)), frame=V.W, ok=max(widths) < V.W - 100)
    dav = next(w for w in V.WORDS if w["text"].startswith("Davomi")); res["click_on_davomi"] = dict(click_t=round(A.T(31, "Davomi"), 3), word_t=dav["start"],
        offset_frames=round((A.T(31, "Davomi") - dav["start"]) * V.FPS, 2))
    k = 13; ii = list(range(V.START[k] + 2, V.START[k] + 30)); fr = grab(final, ii); dx = [shift(fr[n + 1], fr[n]) for n in range(len(fr) - 1)]
    res["drift_scene13_dx_halfres"] = dx
    json.dump(res, open(f"{outdir}/qa_results.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(res, indent=1, ensure_ascii=False))

if __name__ == "__main__": main(*sys.argv[1:5])
