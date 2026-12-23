# fast draft: every 2nd frame, 4 workers
export Q=.5; PY=${PY:-python}; O=$TMPDIR/p; mkdir -p $O; rm -f $O/*.tmp.png
for k in 0 1 2 3; do (sleep $((k*2)); OMP_NUM_THREADS=1 $PY shots.py 360 640 8 $O $(seq $((k*2)) 8 239) > $TMPDIR/p$k.log 2>&1) & done; wait
$PY audio.py $TMPDIR/a.wav
ffmpeg -y -v error -framerate 12 -pattern_type glob -i "$O/????.png" -i $TMPDIR/a.wav -vf "scale=720:1280:flags=lanczos,eq=saturation=1.05:contrast=1.04" -r 24 -c:v libx264 -crf 19 -pix_fmt yuv420p -c:a aac -b:a 192k -t 10 -movflags +faststart $TMPDIR/preview.mp4
