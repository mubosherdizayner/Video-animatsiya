"""Cut characters/props out of the uploaded images with BiRefNet-lite (MIT, ONNX)."""
import sys, os, numpy as np, onnxruntime as ort
from PIL import Image
from scipy import ndimage as ndi

IN, OUT, MODEL = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def matte(im):
    x = np.asarray(im.convert("RGB").resize((1024, 1024), Image.BILINEAR), np.float32) / 255
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    y = 1 / (1 + np.exp(-y))
    return np.asarray(Image.fromarray((y * 255).astype(np.uint8)).resize(im.size, Image.BICUBIC), np.float32) / 255

def save(im, a, name):
    rgba = np.dstack([np.asarray(im.convert("RGB")), (np.clip(a, 0, 1) * 255).astype(np.uint8)])
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    Image.fromarray(rgba).save(f"{OUT}/{name}.png")

CROPS = {  # name: (file, crop box)
    "family30": ("Family_walking_in_winter_bazaar_2da12019.jpg", (180, 380, 600, 1050)),
    "kids28": ("Family_shopping_at_winter_bazaar_71364f50.jpg", (330, 560, 710, 1200)),
    "mom14": ("Family_celebrating_in_living_room_41c3d731.jpg", (200, 440, 450, 870)),
    "table10": ("Kitchen_interior_with_stove_and_fe3ebdb7.jpg", (290, 690, 756, 1280)),
    "non22": ("Family_gathering_in_living_room_d50a61b7.jpg", (270, 930, 440, 1030)),
}
SHEETS = {  # name: (file, component index left->right)
    "grandma": ("Character_reference_sheet_of_Buvi_5eb7086b.jpg", 0),
    "mother": ("Character_reference_sheet_of_woman_f423d4c1.jpg", 0),
    "girl_side": ("Character_reference_sheet_of_girl_178fbf77.jpg", 1),
    "neighbour": ("Character_reference_sheet_of_woman_5dc0a790.jpg", 0),
    "seller": ("Character_reference_sheet_of_mar#U2026_c1ed7bad.jpg", 0),
    "grandpa_coat": ("Grandfather_character_reference_#U2026_6128483b.jpg", 2),
}
for name, (f, box) in CROPS.items():
    im = Image.open(f"{IN}/{f}").crop(box)
    save(im, matte(im), name)
for name, (f, k) in SHEETS.items():
    im = Image.open(f"{IN}/{f}")
    a = matte(im)
    lab, n = ndi.label(a > 0.5)
    sizes = ndi.sum(np.ones_like(a), lab, range(1, n + 1))
    big = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] > 0.05 * sizes.max()]
    big.sort(key=lambda i: ndi.center_of_mass(lab == i)[1])
    keep = ndi.binary_dilation(lab == big[k], iterations=6)
    save(im, a * keep, name)
print("ok")
