"""CTC forced alignment of the script words to the voice-over (MMS-300m aligner, ONNX)."""
import json, sys, os, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, onnxruntime as ort
from energy import load
from script_data import script_words
model_dir, audio_path, out = sys.argv[1:4]
vocab = json.load(open(os.path.join(model_dir, "vocab.json")))
APOS = "ʻʼ'`‘’"
def norm(w):
    w = w.lower()
    for a in APOS: w = w.replace(a, "'")
    return re.sub(r"[^a-z']", "", w)
sr = 16000
a = load(audio_path, sr)
x = (a - a.mean()) / (a.std() + 1e-7)
sess = ort.InferenceSession(os.path.join(model_dir, "onnx/model.onnx"), providers=["CPUExecutionProvider"])
iname = sess.get_inputs()[0].name
t0 = time.time()
# windowed inference: 20 s windows with 2 s context each side
win, ctx = 20 * sr, 2 * sr
stride = 320
chunks = []
pos = 0
while pos < len(x):
    s0 = max(0, pos - ctx); s1 = min(len(x), pos + win + ctx)
    lg = sess.run(None, {iname: x[None, s0:s1].astype(np.float32)})[0][0]
    f0 = (pos - s0) // stride; f1 = f0 + min(win, len(x) - pos) // stride
    chunks.append(lg[f0:f1]); pos += win
logits = np.concatenate(chunks, 0)
print("inference", round(time.time() - t0, 1), "s; frames", logits.shape, file=sys.stderr)
lp = logits - logits.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
words = script_words()
toks = []; owner = []
for i, w in enumerate(words):
    for ch in norm(w["text"]):
        toks.append(vocab[ch]); owner.append(i)
L = len(toks); S = 2 * L + 1; T = lp.shape[0]
lab = np.zeros(S, int); lab[1::2] = toks
NEG = -1e18
dp = np.full(S, NEG); dp[0] = lp[0, 0]; dp[1] = lp[0, lab[1]]
bp = np.zeros((T, S), np.int8)
skip_ok = np.zeros(S, bool)
for s in range(3, S, 2): skip_ok[s] = lab[s] != lab[s - 2]
for t in range(1, T):
    c0 = dp; c1 = np.concatenate([[NEG], dp[:-1]]); c2 = np.concatenate([[NEG, NEG], dp[:-2]])
    c2 = np.where(skip_ok, c2, NEG)
    st = np.stack([c0, c1, c2]); arg = st.argmax(0)
    dp = st[arg, np.arange(S)] + lp[t, lab]; bp[t] = arg
s = int(S - 1 if dp[S - 1] > dp[S - 2] else S - 2)
path = np.zeros(T, int)
for t in range(T - 1, -1, -1):
    path[t] = s; s -= int(bp[t, s])
fd = stride / sr
ws = {}
for t, s in enumerate(path):
    if s % 2 == 1:
        i = owner[(s - 1) // 2]
        ws.setdefault(i, [t, t]); ws[i][1] = t
for i, w in enumerate(words):
    f0, f1 = ws[i]; w["start"] = round(f0 * fd, 3); w["end"] = round((f1 + 1) * fd, 3)
    # mean confidence of the word's chars
    fr = [t for t in range(f0, f1 + 1) if path[t] % 2 == 1]
    w["conf"] = round(float(np.mean([lp[t, lab[path[t]]] for t in fr])), 3)
json.dump(words, open(out, "w"), ensure_ascii=False, indent=1)
for w in words: print(f"{w['scene']:>2} {w['text']:<22} {w['start']:6.2f} {w['end']:6.2f} {w['conf']:6.2f}")
