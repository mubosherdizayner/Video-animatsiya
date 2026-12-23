"""Eco Aloe reklamasi montaji. Kesim, rang, matn va tovush royxat.json dan o'qiladi.
  python3 montaj.py KLIPLAR SHRIFTLAR CHIQISH            -> 540x960 qoralama
  python3 montaj.py KLIPLAR SHRIFTLAR CHIQISH --toliq    -> 1080x1920 yakuniy
O'zgarmagan sahnalar qayta render qilinmaydi (segment nomida ro'yxat izi bor)."""
import sys, json, hashlib, subprocess, time, wave
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); from matn import Matn; import tozalash

SHU = Path(__file__).parent; RO = json.loads((SHU / "royxat.json").read_text()); FPS = 24
SAH = {k["n"]: k for k in RO["kesim"]}; UZ = {n: sum(b - a + 1 for a, b in k["qism"]) for n, k in SAH.items()}
B, N = {}, 0
for n in SAH: B[n] = N; N += UZ[n]

def f(sahna, kadr):
    """Klip kadri -> videodagi kadr."""
    o = B[sahna]
    for a, b in SAH[sahna]["qism"]:
        if kadr <= b: return o + kadr - a
        o += b - a + 1
    return o + kadr - b - 1

def oqi(yol):
    """Klipni RGB kadrlarga ochadi (manba BT.601 matritsada)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(yol), "-vf", "scale=in_color_matrix=bt601:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgb24", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(r, np.uint8).reshape(-1, 1280, 720, 3)

def lut(g):
    """Kanal kuchaytirish; yorqin joy yumshoq yig'iladi, oq kuyib ketmaydi."""
    x = np.arange(256) / 255.; L = []
    for k in g: y = x * k; y = np.where(x > .75, y + (np.minimum(1, k) - k) * ((x - .75) / .25) ** 2, y); L.append(np.clip(y * 255, 0, 255))
    return np.round(np.stack(L, 1)).astype(np.uint8)

def tozala(F, kadr, p):
    """Qulflangan kamerada chap chetni shu klipning toza kadrlari bilan yopadi: [en, toza_bosh, toza_oxir, qaysi kadrgacha]."""
    en, a, b, gacha = p
    if kadr >= gacha: return F[kadr]
    toza = np.median(F[a:b + 1, :, :en], 0).astype(np.float32); x = F[kadr].copy(); d = np.abs(x[:, :en].astype(np.float32) - toza).mean(2)
    m = cv2.GaussianBlur(cv2.dilate((cv2.GaussianBlur(d, (0, 0), 3) > 12).astype(np.float32), np.ones((13, 13))), (0, 0), 3)[..., None]; m *= np.clip((en - np.arange(en)) / 10, 0, 1)[None, :, None]
    x[:, :en] = np.round(x[:, :en] * (1 - m) + toza * m).astype(np.uint8); return x

def sahna(n, klip, shrift, chiq, en):
    """Bitta sahna -> bitta segment."""
    k = SAH[n]; boy = en * 16 // 9; S = en / 1080; q = json.dumps([k, RO["rang"][k["klip"]], RO["matn"], B[n], en, "v3"]) + (SHU / "matn.py").read_text(); toza = tozalash.kerak(k["klip"], k["qism"]); q += (SHU / "tozalash.py").read_text() if toza else ""
    chiqish = Path(chiq) / f"seg_{en}_{n:02d}_{hashlib.md5(q.encode()).hexdigest()[:8]}.mp4"
    if chiqish.exists(): return n, chiqish, 0.
    t0 = time.time(); F = oqi(Path(klip) / f"{k['klip']}.mp4"); F = tozalash.tuzat(k["klip"], F, klip, chiq) if toza else F; L = lut(RO["rang"][k["klip"]])
    M = [Matn(m.get("uslub", RO["matn"]["uslub"]), [[tuple(w) for w in r] for r in m["qator"]], m["y"], m["bosh"], m["oxir"], shrift, S, m.get("kat", 0), birinchi=m.get("birinchi", False), tugaydi=m.get("tugaydi", True))
         for m in RO["matn"]["yozuv"] if m["bosh"] * FPS < B[n] + UZ[n] and m["oxir"] * FPS > B[n]]
    vaqtincha = chiqish.with_suffix(".tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{en}x{boy}", "-r", "24", "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-threads", "2", "-g", "48", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-video_track_timescale", "24000", str(vaqtincha)], stdin=subprocess.PIPE)
    i = B[n]
    for a, b in k["qism"]:
        for kd in range(a, b + 1):
            x = tozala(F, kd, k["toza_chap"]) if "toza_chap" in k else F[kd]
            x = np.stack([cv2.LUT(x[..., c], L[:, c]) for c in range(3)], 2) if RO["rang"][k["klip"]] != [1, 1, 1] else x
            x = cv2.resize(x, (en, boy), interpolation=cv2.INTER_LANCZOS4 if en > 720 else cv2.INTER_AREA)
            if en > 720: x = cv2.addWeighted(x, 1.38, cv2.GaussianBlur(x, (0, 0), 1.3), -.38, 0)
            for m in M: x = m.chiz(x, i / FPS)
            p.stdin.write(np.ascontiguousarray(x).tobytes()); i += 1
    p.stdin.close()
    if p.wait(): raise RuntimeError(f"sahna {n}: ffmpeg xatosi")
    vaqtincha.rename(chiqish); return n, chiqish, time.time() - t0

def klip_ovozi(klip):
    """Kliplarning o'z tovushi: 120 Hz dan pasti kesilgan, har kesimda 10 ms fade."""
    from tovush import filtr, SR
    X = np.zeros((int(N * SR / FPS), 2)); O = {}; m = int(.010 * SR)
    for n, k in SAH.items():
        if k["klip"] in RO["klip_tovushi"]["ochir"]: continue
        if k["klip"] not in O: O[k["klip"]] = filtr(np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(Path(klip) / f"{k['klip']}.mp4"), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32).reshape(-1, 2).astype(float), 120, None)
        for a, b in k["qism"]:
            y = O[k["klip"]][int(a * SR / FPS):int((b + 1) * SR / FPS)].copy(); r = np.linspace(0, 1, m)[:, None]; y[:m] *= r; y[-m:] *= r[::-1]; i = int(f(n, a) * SR / FPS); X[i:i + len(y)] += y[:len(X) - i]
    return X

def ovoz(klip, chiq):
    import tovush as T
    Y, yol, hod, g = T.yig(RO, f, B, N, klip_ovozi(klip)); w = Path(chiq) / "ovoz.wav"
    with wave.open(str(w), "wb") as h: h.setnchannels(2); h.setsampwidth(3); h.setframerate(T.SR); h.writeframes(np.ascontiguousarray(np.clip(Y, -1, 1) * 8388607).astype("<i4", order="C").view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    np.savez(Path(chiq) / "yollar.npz", g=g, **{k: v.astype(np.float32) for k, v in yol.items()}); return w

if __name__ == "__main__":
    klip, shrift, chiq = sys.argv[1:4]; en = 1080 if "--toliq" in sys.argv else 540; Path(chiq).mkdir(parents=True, exist_ok=True); t0 = time.time(); segs = {}
    print(f"{N} kadr = {N / FPS:.3f} s, {len(SAH)} sahna, {en}x{en * 16 // 9}", flush=True)
    with ProcessPoolExecutor(4) as ex:
        ov = ex.submit(ovoz, klip, chiq); ish = [ex.submit(sahna, n, klip, shrift, chiq, en) for n in sorted(SAH, key=lambda n: -UZ[n])]
        for i, r in enumerate(as_completed(ish), 1): n, s, d = r.result(); segs[n] = s; print(f"[{i}/{len(SAH)}] sahna {n:02d} {'tayyor edi' if not d else f'{d:.1f} s'}  jami {time.time() - t0:.0f} s", flush=True)
        w = ov.result()
    r = Path(chiq) / "concat.txt"; r.write_text("".join(f"file '{segs[n].resolve()}'\n" for n in SAH)); nat = Path(chiq) / ("eco_aloe_reklama_1080x1920.mp4" if en == 1080 else "eco_aloe_qoralama_540x960.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(r), "-i", str(w), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(nat)], check=True)
    print(f"TAYYOR {nat}  {time.time() - t0:.0f} s", flush=True)
