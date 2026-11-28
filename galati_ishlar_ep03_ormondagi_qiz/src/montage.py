import sys, os
from PIL import Image, ImageDraw
out=sys.argv[1]; files=sys.argv[2:]; w,h=360,640
m=Image.new('RGB',(w*len(files),h+22),'white'); d=ImageDraw.Draw(m)
for i,f in enumerate(files):
    m.paste(Image.open(f).convert('RGB').resize((w,h)),(i*w,0)); d.text((i*w+4,h+4),os.path.basename(f),fill='black')
m.save(out,quality=88)
