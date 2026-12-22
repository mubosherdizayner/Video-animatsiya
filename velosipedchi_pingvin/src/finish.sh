#!/bin/bash
# soft glow + vignette + sound -> final MP4
set -e; cd "$(dirname "$0")"
ffmpeg -y -v error -i out/video.mp4 -i out/audio.wav -filter_complex "[0:v]format=gbrp,split[a][b];[b]scale=270:480,curves=all='0/0 0.72/0 1/1',gblur=sigma=9,scale=1080:1920:flags=bicubic[g];[a][g]blend=all_mode=screen:all_opacity=0.28,eq=saturation=1.08:gamma=1.04,vignette=PI/16,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[v]" -map "[v]" -map 1:a -r 30 -c:v libx264 -preset medium -crf 19 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:a aac -b:a 192k -movflags +faststart ../velosipedchi_pingvin.mp4
