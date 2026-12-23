import sys,glob;from PIL import Image,ImageDraw
d,o,n,w=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);F=sorted(f for f in glob.glob(d+'/*.png') if '.tmp.' not in f)
if len(sys.argv)>5:F=[f for f in F if int(f[-8:-4]) in eval(sys.argv[5])]
I=[Image.open(f).convert('RGB') for f in F];h=int(I[0].height*w/I[0].width);W=Image.new('RGB',(n*w,h*((len(I)+n-1)//n)))
for k,i in enumerate(I):i=i.resize((w,h));ImageDraw.Draw(i).text((4,4),F[k][-8:-4],fill='white');W.paste(i,(k%n*w,k//n*h))
W.save(o)
