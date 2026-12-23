# full render: 240 frames 720x1280 in 3 workers (resumable), upscaled to 1080x1920 and muxed
PY=${PY:-python}; O=$TMPDIR/f; mkdir -p $O; rm -f $O/*.tmp.png; unset FORCE; export Q=1
for k in 0 1 2; do $PY shots.py 720 1280 12 $O $(seq $k 3 239) > $TMPDIR/f$k.log 2>&1 & done; wait
[ $(ls $O/????.png | wc -l) = 240 ] || { echo incomplete; exit 1; }
$PY audio.py $TMPDIR/a.wav
ffmpeg -y -v error -framerate 24 -i $O/%04d.png -i $TMPDIR/a.wav -filter_complex "[0:v]hqdn3d=1.2:1:2.5:2,scale=1080:1920:flags=lanczos,format=gbrp,split[a][b];[b]gblur=22[c];[a][c]blend=all_mode=screen:all_opacity=.10,eq=saturation=1.06:contrast=1.05,unsharp=5:5:.45,format=yuv420p[v]" -map "[v]" -map 1:a -c:v libx264 -preset slow -crf 16 -c:a aac -b:a 224k -t 10 -movflags +faststart $TMPDIR/final.mp4
