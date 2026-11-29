"""Map a crop box measured on the rendered 1080x1920 frame of a source shot to source-normalized coords."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render as R
FIXES = {  # fix id: (source image, source scene id, crop on rendered frame)
    1: ("k15a", 15, (0.02, 0.32, 0.56, 0.86)),
    2: ("k12", 12, (0.00, 0.30, 0.58, 0.88)),
    3: ("k17", 17, (0.02, 0.25, 0.62, 0.85)),
    4: ("k18", 18, (0.36, 0.36, 0.98, 0.98)),
    5: ("k19", 19, (0.14, 0.10, 0.86, 0.82)),
    6: ("k22", 22, (0.16, 0.20, 0.70, 0.74)),
}
def mid_frame(sid):
    s = R.SC[sid]
    if sid == 15: return (s["f0"] + R.F_15B - 1) // 2      # k15a part only
    return (s["f0"] + s["f1"] - 1) // 2
def to_src(sid, f, box):
    cam = R.camera(sid, f); a, b, cc, d, e, ff = cam.aff
    x0, y0, x1, y1 = box
    sx = lambda X, Y: (a * X * R.W + b * Y * R.H + cc) / R.SRC_W
    sy = lambda X, Y: (d * X * R.W + e * Y * R.H + ff) / R.SRC_H
    return (sx(x0, y0), sy(x0, y0), sx(x1, y1), sy(x1, y1))
def src_crops():
    out = {}
    for k, (img, sid, box) in FIXES.items():
        f = mid_frame(sid); out[k] = {"image": img, "measured_on_frame": f, "crop_rendered": box, "crop_src": [round(v, 4) for v in to_src(sid, f, box)]}
    return out
if __name__ == "__main__":
    r = src_crops(); print(json.dumps(r, indent=1))
    json.dump(r, open(os.path.join(os.environ["BUILD_DIR"], "fix_crops.json"), "w"), indent=1)
