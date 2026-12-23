import sys,time;from rig import *
from PIL import Image
sc=fresh();b=Boy(hair=.4);cycles(sc,300,400,20)
area('k',(-1.2,-1.6,1.6),(0,0,.45),.8,45,(1,.88,.7));area('f',(1.5,-1.5,.8),(0,0,.5),1.5,18,(.8,.85,1))
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.3,.27,.25,1)
relax={1:(.15,0),2:(.25,.05),3:(.35,0),4:(.42,-.03),5:(.5,-.08)};fist={1:(.6,0),2:(1.3,0),3:(1.35,0),4:(1.4,0),5:(1.4,0)};opn={1:(-.25,.0),2:(-.05,.22),3:(-.08,.03),4:(-.05,-.14),5:(0,-.32)}
hold=lambda s,x:dict(M=handM(s,(-.25 if s=='L' else .25,-.25,.95),(.5 if s=='L' else -.5,-.75,-.1)),p=(x,-.33,.28),pole=(np.sign(x),.3,-1),fing=relax)
P=[dict(hands={'L':hold('L',.1),'R':hold('R',-.1)}),
 dict(hands={'L':dict(M=handM('L',(0,-1,.0),(0,0,1)),p=(.15,-.45,.2),pole=(1,.2,-.6),fing=opn),'R':dict(M=handM('R',(0,-1,.0),(0,0,1)),p=(-.15,-.45,.2),pole=(-1,.2,-.6),fing=fist)}),
 dict(hands={'L':hold('L',.08),'R':dict(M=handM('R',(-.3,-.9,-.25),(0,-.3,1)),p=(-.5,-.95,.62),curve=[(-.35,-.1,.62),(-.62,-.45,.85)],fing=opn,sc=1.25)})]
o=[]
for i,p in enumerate(P):
    b.set(gaze=(0,-3,.68),face={'openL':.4,'openR':.4},**p);cam(sc,(0 if i<2 else -.4,-2.6,.75),(0 if i<2 else -.25,0,.48),75);sc.render.filepath=f'{TMP}/a.png';bpy.ops.render.render(write_still=True);o.append(Image.open(sc.render.filepath).convert('RGB'))
W=Image.new('RGB',(900,400));[W.paste(i,(300*k,0)) for k,i in enumerate(o)];W.save(TMP+'/arm.png')
