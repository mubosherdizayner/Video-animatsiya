# usage: keys.sh "f f f" "f f f" "f f f"
export FORCE=1 Q=.5;PY=/tmp/claude-0/s/730376470237/scratchpad/h/v/bin/python; O=$TMPDIR/k; rm -rf $O; n=0
for g in "$@"; do n=$((n+1)); timeout 110 $PY shots.py ${RES:-324 576 14} $O $g > $TMPDIR/l$n 2>&1 & done; wait
grep -hE "Error|line [0-9]" $TMPDIR/l? | grep -v CUEW; python3 sheet.py $O $TMPDIR/k.png ${COLS:-6} 324
