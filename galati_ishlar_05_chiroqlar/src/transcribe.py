import json, sys, subprocess
import numpy as np
from faster_whisper import WhisperModel
model_dir, audio, ep, out = sys.argv[1:5]
pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", audio, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                   capture_output=True, check=True).stdout, np.float32)
script = " ".join(s["text"] for s in json.load(open(ep))["scenes"] if "text" in s)
m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=4)
segs, _ = m.transcribe(pcm, language="uz", word_timestamps=True, beam_size=5, vad_filter=False, initial_prompt=script)
res = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3)} for s in segs for w in s.words]
json.dump(res, open(out, "w"), ensure_ascii=False, indent=0)
print(" ".join(f"{r['w']}[{r['s']:.2f}-{r['e']:.2f}]" for r in res))
