import json, sys, numpy as np
from faster_whisper import WhisperModel
model_dir, audio, out = sys.argv[1:4]
spec = json.load(open("spec.json"))
prompt = " ".join(s.get("text", "") for s in spec["scenes"])[:600]
m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4)
segs, _ = m.transcribe(np.fromfile(audio, dtype=np.float32), language="uz", word_timestamps=True,
                       beam_size=5, vad_filter=False, initial_prompt=prompt)
res = [{"w": w.word, "s": w.start, "e": w.end, "p": w.probability} for s in segs for w in s.words]
json.dump(res, open(out, "w"), ensure_ascii=False, indent=0)
print(" ".join(f"{r['w']}[{r['s']:.2f}-{r['e']:.2f}]" for r in res))
