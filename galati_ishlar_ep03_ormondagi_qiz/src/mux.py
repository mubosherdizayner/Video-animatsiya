"""Loudness-normalize the mix (-15 LUFS, -1.5 dBTP ceiling) and mux it with the rendered picture."""
import subprocess, sys, re
video, mixwav, out = sys.argv[1:4]
st = subprocess.run(["ffmpeg", "-nostats", "-i", mixwav, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
I = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", st)[-1]); gain = -15.0 - I
af = f"volume={gain:.2f}dB,alimiter=limit=0.82:attack=3:release=60:level=disabled:latency=1"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-i", mixwav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-af", af, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out], check=True)
print(f"mix {I} LUFS -> gain {gain:+.2f} dB; wrote {out}")
