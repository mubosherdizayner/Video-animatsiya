#!/usr/bin/env bash
# Rebuild «G'alati ishlar» 4-qism «Teskari dunyo» from the voice-over and the Google Flow frames.
# usage: ./build.sh <frames.zip | frames_dir> <narration.mp3> <faster-whisper model dir>
set -euo pipefail
cd "$(dirname "$0")"
FR=$1; NARR=$2; MODEL=$3
mkdir -p build
if [[ $FR == *.zip ]]; then rm -rf build/frames && mkdir build/frames && unzip -q -o "$FR" -d build/frames; FR=$PWD/build/frames; fi
FR=$(realpath "$FR")
# narration has 0.02 s of leading silence (< 0.3 s), so no trim is needed
ffmpeg -hide_banner -loglevel error -y -i "$NARR" -ac 1 -ar 48000 -c:a pcm_f32le build/narr48.wav
ffmpeg -hide_banner -loglevel error -y -i "$NARR" -ac 1 -ar 16000 -f f32le build/narr16.f32
cd src
python3 transcribe.py "$MODEL" ../build/narr16.f32 ../build/whisper_words.json
python3 align.py ../build/whisper_words.json ../build/narr48.wav ../build/words.json
python3 timeline.py ../build/words.json ../build/narr48.wav ../build/timeline.json
python3 audio.py ../build/timeline.json ../build/narr48.wav ../build/mix_raw.wav ../build/audio_env.json
ffmpeg -hide_banner -loglevel error -y -i ../build/mix_raw.wav \
  -af "volume=12dB,acompressor=threshold=-20dB:ratio=2:attack=8:release=150:knee=4:makeup=2.15,alimiter=limit=0.8:attack=5:release=60:level=false" \
  -ar 48000 -c:a pcm_s16le ../build/mix_final.wav
python3 render.py "$FR" ../build/timeline.json ../build/audio_env.json ../build/video_noaudio.mp4
ffmpeg -hide_banner -loglevel error -y -i ../build/video_noaudio.mp4 -i ../build/mix_final.wav -map 0:v -map 1:a \
  -c:v copy -c:a aac -b:a 192k -ar 48000 -ac 2 -movflags +faststart ../galati_ishlar_4_teskari_dunyo.mp4
python3 qa.py ../galati_ishlar_4_teskari_dunyo.mp4 ../build "$FR" ../build/qa
