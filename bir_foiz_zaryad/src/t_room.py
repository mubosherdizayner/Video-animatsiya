import sys,time;from room import *
t=time.time();sc=fresh();b=Boy(hair=.4);R=Room(fur=.5);ph=Phone();pl=Plug();print('build',time.time()-t);w,h,s=[int(q) for q in sys.argv[2:5]];cycles(sc,w,h,s)
hold=lambda s,x:dict(M=handM(s,(-.25 if s=='L' else .25,-.25,.95),(.5 if s=='L' else -.5,-.75,-.1)),p=(x,-.33,.28),pole=(np.sign(x),.3,-1))
b.set(gaze=(0,-.4,.4),face={'openL':.3,'openR':.3},hands={'L':hold('L',.09),'R':hold('R',-.09)},rot={'neck01':(.12,0,0)})
k=sys.argv[1]
if k=='dark':R.light(0.)
if k=='near':R.stoolvis(1);cam(sc,(-.66,-2.52,.30),(-.18,-.2,.42),30)
else:R.stoolvis(0);cam(sc,(0,-3.3,.80),(0.02,0,.70),58)
sc.render.filepath=f'{TMP}/room_{k}.png';t=time.time();bpy.ops.render.render(write_still=True);print(k,time.time()-t)
