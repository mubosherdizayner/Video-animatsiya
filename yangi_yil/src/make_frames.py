"""Build the 5 missing frames (7, 9, 10, 11, 13) from the uploaded plates and character cutouts.
Output per scene: kadr_XX.png base at working size + optional moving layers (kadr_XX.json)."""
import sys, os, json, numpy as np
from PIL import Image, ImageFilter, ImageDraw
from scipy import ndimage as ndi

IN, CUT, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
SW, SH = 756, 1344
K = 1296 / SW                       # source px -> working px (1.2x cover of 1080x1920)
WW, WH = 1296, 2304
STREET = "Snowy_street_in_winter_mahalla_ba3c7d88.jpg"
KITCHEN = "Kitchen_interior_with_stove_and_fe3ebdb7.jpg"


def plate(name, box=None, blur=0):
    im = Image.open(f"{IN}/{name}").convert("RGB")
    if box: im = im.crop(box)
    im = im.resize((WW, WH), Image.LANCZOS)
    if blur: im = im.filter(ImageFilter.GaussianBlur(blur * K))
    return np.asarray(im, np.float32) / 255


def sprite(name, s, tint=(1, 1, 1), sharpen=0):
    im = Image.open(f"{CUT}/{name}.png")
    im = im.resize((round(im.width * s * K), round(im.height * s * K)), Image.LANCZOS)
    if sharpen:
        rgb = im.convert("RGB").filter(ImageFilter.UnsharpMask(2, sharpen, 2))
        im = Image.merge("RGBA", (*rgb.split(), im.getchannel("A")))
    a = np.asarray(im, np.float32) / 255
    a[..., :3] *= np.array(tint, np.float32)
    return np.clip(a, 0, 1)


def shadow(spr, w=0.8, h=0.07, op=0.38, col=(0.32, 0.38, 0.5)):
    """Pad a standing sprite and put a soft contact shadow under its feet."""
    H, W = spr.shape[:2]
    pad = int(H * h * 1.5)
    out = np.zeros((H + pad, W + 2 * pad, 4), np.float32)
    yy, xx = np.mgrid[0:H + pad, 0:W + 2 * pad]
    r = ((xx - (W / 2 + pad)) / (W * w / 2)) ** 2 + ((yy - (H - 2)) / (H * h / 2)) ** 2
    sh = np.clip(1 - r, 0, 1) ** 1.5 * op
    sh = ndi.gaussian_filter(sh, H * 0.012)
    out[..., :3] = col
    out[..., 3] = sh
    return over(out, spr, pad, 0), pad


def over(dst, src, x, y):
    """Alpha-composite src (RGBA) onto dst (RGB or RGBA) at integer position, returns dst."""
    dst = dst.copy()
    h, w = src.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[..., 3:4]
    d = dst[y0:y1, x0:x1]
    if dst.shape[2] == 4:
        ao = a + d[..., 3:4] * (1 - a)
        d[..., :3] = (s[..., :3] * a + d[..., :3] * d[..., 3:4] * (1 - a)) / np.maximum(ao, 1e-6)
        d[..., 3:4] = ao
    else:
        d[...] = s[..., :3] * a + d * (1 - a)
    return dst


def place(base, spr, cx, bottom, layers=None, name=None, motion=None):
    """Put sprite with bottom-centre at (cx, bottom) in source units; static -> base, else layer."""
    x, y = round(cx * K - spr.shape[1] / 2), round(bottom * K - spr.shape[0])
    if motion is None:
        return over(base, spr, x, y)
    Image.fromarray((spr * 255).astype(np.uint8)).save(f"{OUT}/{name}.png")
    layers.append({"img": f"{name}.png", "x": x, "y": y, **motion})
    return base


def save(sid, base, layers=()):
    Image.fromarray((np.clip(base, 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/kadr_{sid:02d}.png")
    json.dump({"layers": list(layers)}, open(f"{OUT}/kadr_{sid:02d}.json", "w"), indent=1)


def supersampled(fn, box, ss=2):
    """Render RGBA shape fn(xx, yy)->(rgb, alpha) at ss x inside box (working px), downsample."""
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[y0 * ss:y1 * ss, x0 * ss:x1 * ss].astype(np.float32) / ss
    rgb, a = fn(xx, yy)
    img = np.dstack([rgb * a[..., None], a])
    img = img.reshape(y1 - y0, ss, x1 - x0, ss, 4).mean((1, 3))
    img[..., :3] /= np.maximum(img[..., 3:4], 1e-6)
    return img


def snowman(cx, ground):
    """Painted snowman (working px), soft shading lit from upper left, dark outline."""
    balls = [(cx, ground - 95 * K, 100 * K), (cx + 2 * K, ground - 238 * K, 72 * K), (cx - 2 * K, ground - 340 * K, 52 * K)]
    box = (int(cx - 110 * K), int(ground - 400 * K), int(cx + 110 * K), int(ground + 8 * K))
    noise = ndi.gaussian_filter(np.random.default_rng(9).standard_normal((box[3] - box[1], box[2] - box[0])), 2.5)
    def fn(xx, yy):
        a = np.zeros(xx.shape, np.float32); rgb = np.zeros(xx.shape + (3,), np.float32)
        for bx, by, r in balls:
            d = np.hypot(xx - bx, yy - by) / r
            inside = np.clip((1 - d) * r / 1.2, 0, 1)
            nx, ny = (xx - bx) / r, (yy - by) / r
            nz = np.sqrt(np.clip(1 - nx ** 2 - ny ** 2, 0, 1))
            lit = np.clip(-0.45 * nx - 0.55 * ny + 0.7 * nz, 0, 1)
            col = np.array([0.66, 0.73, 0.84]) + (np.array([0.97, 0.975, 0.985]) - np.array([0.66, 0.73, 0.84])) * lit[..., None] ** 0.8
            rim = np.clip((d - 0.93) / 0.07, 0, 1)[..., None]
            col = col * (1 - rim * 0.3) * (1 - 0.55 * np.clip((d - 0.975) * r / 2.0, 0, 1)[..., None])
            rgb = np.where(inside[..., None] > 0, col, rgb) if True else rgb
            a = np.maximum(a, inside)
        n = ndi.zoom(noise, (xx.shape[0] / noise.shape[0], xx.shape[1] / noise.shape[1]), order=1)
        rgb = rgb * (1 + 0.035 * n[..., None])
        # coal eyes, buttons, carrot nose
        hx, hy, hr = balls[2]
        for ex, ey, er in [(hx - 17 * K, hy - 10 * K, 5.5 * K), (hx + 15 * K, hy - 11 * K, 5.5 * K),
                           (balls[1][0], balls[1][1] - 25 * K, 6 * K), (balls[1][0], balls[1][1] + 5 * K, 6.5 * K),
                           (balls[1][0] + 1 * K, balls[1][1] + 35 * K, 6.5 * K)]:
            m = np.clip((er - np.hypot(xx - ex, yy - ey)) / 1.2, 0, 1)[..., None]
            rgb = rgb * (1 - m) + np.array([0.12, 0.12, 0.14]) * m
        t = np.clip((xx - (hx - 2 * K)) / (34 * K), 0, 1)
        half = (1 - t) * 6.5 * K
        m = np.clip((half - np.abs(yy - (hy + 4 * K + t * 4 * K))) / 1.2, 0, 1) * ((xx > hx - 2 * K) & (xx < hx + 32 * K))
        carrot = np.array([0.93, 0.5, 0.18]) * (0.85 + 0.25 * np.clip((hy + 4 * K + t * 4 * K - yy) / (6 * K) + 0.5, 0, 1))[..., None]
        rgb = rgb * (1 - m[..., None]) + carrot * m[..., None]
        # stick arms
        for (x0, y0, x1, y1) in [(-60, -235, -150, -300), (-125, -280, -150, -320), (60, -235, 150, -290), (128, -275, 150, -315)]:
            px, py = cx + x0 * K, ground + y0 * K
            vx, vy = (x1 - x0) * K, (y1 - y0) * K
            u = np.clip(((xx - px) * vx + (yy - py) * vy) / (vx * vx + vy * vy), 0, 1)
            dist = np.hypot(xx - px - u * vx, yy - py - u * vy)
            m = np.clip((2.6 * K * (1 - 0.5 * u) - dist) / 1.2, 0, 1)
            rgb = rgb * (1 - m[..., None]) + np.array([0.36, 0.25, 0.17]) * m[..., None]
            a = np.maximum(a, m)
        return rgb, a
    return supersampled(fn, box), box


def hat():
    im = np.asarray(Image.open(f"{CUT}/seller.png"), np.float32) / 255
    h = im[:112, 100:275].copy()
    r, g, b = h[..., 0], h[..., 1], h[..., 2]
    skin = np.clip((r - b - 0.17) * 6, 0, 1) * (r > 0.55)
    yy = np.arange(h.shape[0])[:, None]
    lum = 0.3 * r + 0.59 * g + 0.11 * b
    keep = (1 - skin) * np.where(yy < 78, 1, (lum < 0.4))
    keep = ndi.binary_opening(keep > 0.5, iterations=2)
    lab, n = ndi.label(keep)
    keep = lab == (np.argmax(ndi.sum(keep, lab, range(1, n + 1))) + 1)
    h[..., 3] *= ndi.gaussian_filter(keep.astype(np.float32), 0.8)
    Image.fromarray((h * 255).astype(np.uint8)).save(f"{CUT}/hat.png")


def night(img):
    """Evening regrade of a daylight plate: navy dusk, bluish snow, darker sky toward the top."""
    lum = img @ np.array([0.3, 0.59, 0.11], np.float32)
    yy = np.linspace(0, 1, img.shape[0], dtype=np.float32)[:, None, None]
    dark, light = np.array([0.03, 0.045, 0.09]), np.array([0.44, 0.52, 0.68])
    out = dark + (light - dark) * lum[..., None] ** 1.8
    out = out * (0.45 + 0.55 * np.clip(yy / 0.6, 0, 1)) + img * 0.04
    return out


def glow(img, cx, cy, r, col, gain):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    g = np.exp(-((xx - cx * K) ** 2 + (yy - cy * K) ** 2) / (2 * (r * K) ** 2))
    return img + np.array(col, np.float32) * g[..., None] * gain


def warm_fill(img, poly_mask, col=(1.0, 0.72, 0.36)):
    m = ndi.gaussian_filter(poly_mask.astype(np.float32), 1.0)[..., None]
    lum = (img @ np.array([0.3, 0.59, 0.11], np.float32))[..., None]
    lit = np.array(col, np.float32) * (0.55 + 0.6 * np.clip(lum * 2.5, 0, 1))
    return img * (1 - m) + lit * m


def rect(x0, y0, x1, y1):
    m = np.zeros((WH, WW), bool)
    m[int(y0 * K):int(y1 * K), int(x0 * K):int(x1 * K)] = True
    return m


# ---- 7: mahalla street, family walking home ------------------------------------------------
b = plate(STREET)
L = []
fam, pad = shadow(sprite("family30", 0.74, (0.97, 0.99, 1.03)), w=0.95, h=0.05)
b = place(b, fam, 548, 1262 + pad / K, L, "k07_family",
          {"keys": [[0, 0, 0, 1.0], [2.5, -6, 18, 1.06]], "bob": [1.6, 1.8, 0]})
save(7, b, L)

# ---- 9: yard, grandpa's fur hat on the snowman, kids laugh ---------------------------------
hat()
b = plate(STREET, (0, 250, 600, 1317))
L = []
gp, pad = shadow(sprite("grandpa_coat", 0.80))
b = place(b, gp, 118, 1236 + pad / K)
kids, pad = shadow(sprite("kids28", 0.66), w=0.7)
b = place(b, kids, 300 + kids.shape[1] / 2 / K, 1206 + pad / K, L, "k09_kids", {"keys": [[0, 0, 0, 1], [2.5, 0, 0, 1]], "hop": [5, 2.6]})
sm, box = snowman(330 * K, 1226 * K)
smsh, _ = shadow(np.zeros((40, int(240 * K), 4), np.float32), w=1.0, h=1.4, op=0.32)
b = over(b, smsh, int(330 * K - smsh.shape[1] / 2), int(1226 * K - smsh.shape[0] * 0.8))
Image.fromarray((sm * 255).astype(np.uint8)).save(f"{OUT}/k09_snowman.png")
L.append({"img": "k09_snowman.png", "x": box[0], "y": box[1], "keys": [[0, 0, 0, 1], [2.5, 0, 0, 1]]})
ht = sprite("hat", 0.80)
b = place(b, ht, 330, 872, L, "k09_hat", {"keys": [[0, -34, -90, 1], [0.75, 0, 0, 1], [0.9, 0, 3, 1], [1.05, 0, 0, 1]]})
save(9, b, L)

# ---- 10: kitchen, olivye; the sister sneaks a sausage slice --------------------------------
b = plate(KITCHEN)
src = b.copy()
L = []
place(b, sprite("grandma", 0.77, (1.0, 0.98, 0.95)), 660, 455 + 802 * 0.77, L, "k10_grandma", {"keys": [[0, 0, 0, 1], [2.5, 0, 0, 1]], "bob": [1.2, 2.6, 0.3]})
place(b, sprite("mother", 0.98, (1.0, 0.98, 0.95)), 470, 425 + 682 * 0.98, L, "k10_mother", {"keys": [[0, 0, 0, 1], [2.5, 0, 0, 1]], "bob": [1.2, 2.6, 0]})
yy, xx = np.mgrid[0:WH, 0:WW].astype(np.float32) / K
cl = Image.new("L", (WW, WH)); ImageDraw.Draw(cl).polygon([(x * K, y * K) for x, y in [(435, 756), (712, 767), (756, 900), (756, 1030), (320, 1008), (316, 1000), (330, 870)]], fill=255)
cloth = (np.asarray(cl) > 127) | ((xx > 318) & (yy > 1000))
wall = np.array([0.6, 0.75, 0.79], np.float32)
items = np.zeros_like(cloth)
for (ex, ey, rx, ry) in [(500, 760, 57, 30), (613, 748, 65, 37), (660, 768, 52, 44), (566, 788, 45, 28), (682, 800, 30, 30)]:
    items |= ((xx - ex) / rx) ** 2 + ((yy - ey) / ry) ** 2 < 1
diff = np.abs(src - wall).sum(-1) > 0.16
items = ndi.binary_fill_holes(ndi.binary_closing(items & diff, iterations=3))
occ = ndi.gaussian_filter((cloth | items).astype(np.float32), 0.8)
Image.fromarray((np.dstack([src, occ]) * 255).astype(np.uint8)).save(f"{OUT}/k10_table.png")
L.append({"img": "k10_table.png", "x": 0, "y": 0, "keys": [[0, 0, 0, 1], [2.5, 0, 0, 1]]})
gs, pad = shadow(sprite("girl_side", 0.63, (1.0, 0.98, 0.95)), w=0.9, h=0.06)
place(b, gs, 268, 1236 + pad / K, L, "k10_girl", {"keys": [[0, 0, 0, 1], [0.5, 0, 0, 1], [1.0, 7, -2, 1], [1.9, -3, 0, 1]]})
def sausage(xx, yy, cx=24, cy=14):
    d = ((xx - cx) / 11.5) ** 2 + ((yy - cy) / 6.2) ** 2
    a = np.clip((1 - d) * 8, 0, 1)
    col = np.array([0.80, 0.40, 0.42]) * (1 - 0.35 * np.clip(d * 1.4 - 0.4, 0, 1))[..., None]
    for fx, fy in [(-4, -1), (3, 2), (5, -2), (-2, 3)]:
        f = np.clip((1.6 - np.hypot(xx - cx - fx, yy - cy - fy)) * 1.5, 0, 1)[..., None]
        col = col * (1 - f) + np.array([0.97, 0.9, 0.86]) * f
    return col, a
sl = supersampled(lambda x, y: sausage(x / K, y / K), (0, 0, int(48 * K), int(28 * K)), 4)
for i, (sx, sy) in enumerate([(440, 812), (462, 818), (448, 830), (474, 832)]):
    b = over(b, sl, int((sx - 24) * K), int((sy - 14) * K))
Image.fromarray((sl * 255).astype(np.uint8)).save(f"{OUT}/k10_slice.png")
L.append({"img": "k10_slice.png", "x": int((418 - 24) * K), "y": int((826 - 14) * K),
          "keys": [[0, 0, 0, 1], [0.9, 0, 0, 1], [1.3, -40, -22, 1], [1.9, -82, 118, 1], [2.5, -82, 118, 1]]})
save(10, b, L)

# ---- 11: front gate, plates exchanged with the neighbour ----------------------------------
b = plate(STREET, (60, 480, 500, 1262), blur=1.6)
L = []
nb = sprite("neighbour", 1.19)
b = place(b, nb, 590, 640 + nb.shape[0] / K, L, "k11_neighbour", {"keys": [[0, 0, 0, 1], [0.6, 0, 0, 1], [1.8, -6, 0, 1], [2.5, -6, 0, 1]], "bob": [1.0, 0.7, 0.2]})
non = sprite("non22", 0.76)
dish = supersampled(lambda x, y: ((np.array([0.95, 0.95, 0.93]) * (0.82 + 0.18 * np.clip(1 - (((x - 110) / 105) ** 2 + ((y - 38) / 36) ** 2), 0, 1) ** 0.5)[..., None]),
                                   np.clip((1 - ((x - 110) / 105) ** 2 - ((y - 38) / 36) ** 2) * 30, 0, 1)), (0, 0, 220, 80), 2)
dish = over(dish, non, int(110 - non.shape[1] / 2), int(36 - non.shape[0] / 2 - 4))
b = place(b, dish, 590, 1146, L, "k11_dish", {"keys": [[0, 0, 0, 1], [0.6, 0, 0, 1], [1.8, -6, 0, 1], [2.5, -6, 0, 1]], "bob": [1.0, 0.7, 0.2]})
m14 = sprite("mom14", 1.78, (0.94, 0.97, 1.04), sharpen=70)
b = place(b, m14, 170, 1352, L, "k11_mother", {"keys": [[0, 0, 0, 1], [0.4, 0, 0, 1], [1.7, 16, -3, 1], [2.5, 16, -3, 1]]})
save(11, b, L)

# ---- 13: the house front at evening, warm windows -----------------------------------------
b = night(plate(STREET))
win = rect(216, 742, 256, 755) | rect(161, 738, 173, 806) | rect(511, 713, 520, 777)
b = warm_fill(b, win)
b = glow(b, 236, 706, 7, (1.0, 0.88, 0.62), 2.2)
b = glow(b, 236, 735, 60, (1.0, 0.6, 0.26), 0.7)
b = glow(b, 240, 890, 120, (1.0, 0.58, 0.28), 0.26)
b = glow(b, 167, 772, 26, (1.0, 0.62, 0.28), 0.5)
b = glow(b, 515, 745, 34, (1.0, 0.62, 0.28), 0.5)
save(13, b)
print("frames ok")
