"""Ekran matni: 3 ta ko'rinish. Hamma o'lcham 1080x1920 uchun, S = chiqish eni / 1080."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

USLUB = {
 1: dict(font="Nunito.ttf",      size=(103, 96), fill=(255, 247, 232), urgu=(255, 247, 232), chet=0,  chet_rang=None,         qiya=0,  anim="pop"),
 2: dict(font="Fredoka.ttf",     size=(114, 114), fill=(255, 255, 255), urgu=(255, 255, 255), chet=11, chet_rang=(27, 58, 30), qiya=-3, anim="prujina"),
 3: dict(font="InterDisplay-Black.otf", size=(100, 88), fill=(255, 255, 255), urgu=(255, 207, 77), chet=0, chet_rang=None,     qiya=0,  anim="surilish"),
}

def _qoplama(size, chiz, blur, rang, kuch):
    m = Image.new("L", size, 0); chiz(ImageDraw.Draw(m)); m = m.filter(ImageFilter.GaussianBlur(blur))
    a = np.minimum(np.asarray(m, np.float32) / 255 * kuch, 1)
    return np.dstack([np.full(a.shape, c, np.float32) for c in rang] + [a])

def _ust(ost, ust):                       # premultiply qilinmagan RGBA ustma-ust
    a, b = ust[..., 3:], ost[..., 3:]; o = a + b * (1 - a)
    rgb = (ust[..., :3] * a + ost[..., :3] * b * (1 - a)) / np.maximum(o, 1e-6)
    return np.dstack([rgb, o])

class Matn:
    """qatorlar: [[(so'z, urg'u?), ...], ...]; y: birinchi qator markazi; bosh/oxir: soniya."""
    def __init__(s, uslub, qatorlar, y, bosh, oxir, fontdir, S=1.0, kat=0, birinchi=False, tugaydi=True, interval=None):
        qatorlar = [[(t.replace("oʻ", "o‘").replace("gʻ", "g‘"), g) for t, g in q] for q in qatorlar]   # hamma shriftda bor shakl
        u = s.u = USLUB[uslub]; s.bosh, s.oxir, s.birinchi, s.tugaydi, s.S = bosh, oxir, birinchi, tugaydi, S
        px = u["size"][kat] * S; f = ImageFont.truetype(f"{fontdir}/{u['font']}", int(round(px)))
        lh = (interval or 1.06) * px; bosh_joy = f.getlength(" "); P = int(60 * S) + 4; s.soz = []
        asc, desc = f.getmetrics(); c = int(round(u["chet"] * S)); k = 0
        for qi, q in enumerate(qatorlar):
            w = [f.getlength(t) for t, _ in q]; x = (1080 * S - sum(w) - bosh_joy * (len(q) - 1)) / 2
            for (t, urg), ww in zip(q, w):
                size = (int(ww) + 2 * P, asc + desc + 2 * P)
                g = lambda d, dy=0, st=0: d.text((P, P + dy), t, font=f, fill=255, stroke_width=st)
                im = _qoplama(size, lambda d: g(d, 9 * S, c), 20 * S, (14, 16, 34), 1.25)          # yumshoq keng soya
                im = _ust(im, _qoplama(size, lambda d: g(d, 5 * S, c), 5 * S, (14, 16, 34), .75))   # yaqin soya
                if c: im = _ust(im, _qoplama(size, lambda d: g(d, 0, c), .4, u["chet_rang"], 1))
                im = _ust(im, _qoplama(size, g, .3, u["urgu"] if urg else u["fill"], 1))
                im[..., :3] *= im[..., 3:]                                                          # premultiply
                s.soz.append((im, x + ww / 2, y * S + qi * lh, k, qi)); x += ww + bosh_joy; k += 1
        s.markaz = (540 * S, y * S + (len(qatorlar) - 1) * lh / 2); s.f = f

    def _holat(s, t, k, qi):              # -> masshtab, dy, burchak, shaffoflik
        a, S = s.u["anim"], s.S; ms, dy, al, bur = 1., 0., 1., 0.
        e = lambda p: 1 - (1 - p) ** 3
        if s.birinchi:                    # birinchi kadrdayoq to'liq turadi, faqat yengil "o'tirish" harakati
            p = np.clip((t - s.bosh) / .45, 0, 1); ms = 1 + .045 * (1 - e(p)) if a != "surilish" else 1; dy = -14 * S * (1 - e(p)) if a == "surilish" else 0
        else:
            p = (t - s.bosh - (k * .07 if a != "surilish" else qi * .11)) / (.30 if a == "pop" else .55 if a == "prujina" else .34)
            if p <= 0: return 0, 0, 0, 0
            p = min(p, 1)
            if a == "pop": ms, al = 1 + 2.2 * (p - 1) ** 3 + 1.2 * (p - 1) ** 2, min(p * 3, 1); ms = .55 + .45 * ms if p < 1 else 1
            elif a == "prujina": v = np.exp(-5.5 * p) * np.cos(11 * p); ms, bur, al = 1 - (.75 if v > 0 else .14) * v, 8 * v, min(p * 5, 1)
            else: dy, al = 70 * S * (1 - e(p)), min(p * 2.2, 1)
        if s.tugaydi:
            q = np.clip((t - s.oxir + .22) / .22, 0, 1)
            if q > 0:
                if a == "pop": ms *= 1 - .35 * q ** 2; al *= 1 - q ** 1.5
                elif a == "prujina": ms *= 1 + .12 * np.sin(np.pi * q) - .5 * q ** 3; al *= 1 - q ** 3
                else: dy -= 60 * S * q ** 2; al *= 1 - q
        return ms, dy, bur, al

    def chiz(s, kadr, t):
        if not (s.bosh <= t < s.oxir + 1e-6): return kadr
        H, W = kadr.shape[:2]; out = kadr.astype(np.float32); th = s.u["qiya"]
        for im, cx, cy, k, qi in s.soz:
            ms, dy, bur, al = s._holat(t, k, qi)
            if al <= .003: continue
            r = np.deg2rad(th); mx, my = s.markaz; g = ms if s.birinchi else 1; X, Y = (cx - mx) * g, (cy - my) * g   # 1-matn butun blok bo'lib harakatlanadi
            px, py = mx + X * np.cos(r) - Y * np.sin(r), my + X * np.sin(r) + Y * np.cos(r) + dy
            h, w = im.shape[:2]; M = cv2.getRotationMatrix2D((w / 2 - .5, h / 2 - .5), -(th + bur), ms)
            x0, y0 = int(np.floor(px - w / 2)), int(np.floor(py - h / 2)); M[0, 2] += px - w / 2 - x0; M[1, 2] += py - h / 2 - y0
            sp = cv2.warpAffine(im, M, (w + 2, h + 2), flags=cv2.INTER_CUBIC if ms != 1 or th or bur or dy else cv2.INTER_LINEAR) * al
            a0, b0, a1, b1 = max(x0, 0), max(y0, 0), min(x0 + w + 2, W), min(y0 + h + 2, H)
            sp = sp[b0 - y0:b1 - y0, a0 - x0:a1 - x0]; roi = out[b0:b1, a0:a1]; roi *= 1 - np.clip(sp[..., 3:], 0, 1); roi += sp[..., :3]
        return np.clip(out + .5, 0, 255).astype(np.uint8)
