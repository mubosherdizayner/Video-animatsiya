#!/bin/bash
# usage: ./add_music.sh yangi_yil.mp4 music.mp3 sfx.wav out.mp4
# Music: leading silence trimmed, cut at 45.00 s (40 ms fade), silent to 47.60 s, resumes from where it
# stopped with a 1.5 s fade-in, fades out 61.0-62.5 s; mixed with the sfx at -14 LUFS, true peak <= -1 dBTP.
set -e
ffmpeg -y -v error -i "$1" -stream_loop 1 -i "$2" -i "$3" -filter_complex "
[1:a]silenceremove=start_periods=1:start_threshold=-45dB,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit[m1][m2];
[m1]atrim=0:45,asetpts=PTS-STARTPTS,afade=t=out:st=44.96:d=0.04[a];
[m2]atrim=45:59.9,asetpts=PTS-STARTPTS,afade=t=in:d=1.5[b];
anullsrc=r=48000:cl=stereo,atrim=0:2.6,aformat=sample_fmts=fltp[gap];
[a][gap][b]concat=n=3:v=0:a=1,afade=t=out:st=61:d=1.5[mus];
[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[fx];
[mus][fx]amix=inputs=2:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,atrim=0:62.5[out]" \
  -map 0:v -map "[out]" -c:v copy -c:a aac -b:a 192k -movflags +faststart "$4"
