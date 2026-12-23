import sys,time;from rig import *
t0=time.time();sc=fresh();b=Boy(hair=.5);print('build',time.time()-t0,b.info);cycles(sc,270,360,24)
area('k',(-1.2,-1.6,1.6),(0,0,.65),.8,40,(1,.85,.65));area('f',(1.5,-1.5,.8),(0,0,.65),1.5,14,(.7,.8,1));area('r',(.9,1.2,1.4),(0,0,.65),.6,40,(1,.7,.45))
w=bpy.data.worlds.new('w');sc.world=w;w.color=(.2,.2,.22);w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.25,.22,.2,1)
two=lambda n,w:{'Left'+n:w,'Right'+n:w}
B=lambda n,w:{n+'L':w,n+'R':w}
E={'neutral':{},'smile':{'smile':1.,**two('CheekUp',.5),**two('LowerLidUp',.3)},
'bliss':{'smile':1.3,**two('UpperLidClosed',1.),**two('LowerLidUp',.6),**two('CheekUp',.6),**B('inner',.8)},
'shock':{**B('browUp',1.),**two('UpperLidOpen',1),**two('InnerBrowUp',1),**two('OuterBrowUp',1),'JawDrop':.35,'LipsKiss':.6},
'scream':{'JawDropStretched':1.,'JawDrop':.6,**two('InnerBrowUp',1),**two('BrowDown',.5),**two('LowerLidUp',.6)},'side':{}}
from PIL import Image
o=[]
for n in(sys.argv[1:] or E):
    b.set(gaze=(0,-3,.68) ,face=E[n],rot={'neck01':(0,0,.6)} if n=='side' else {});cam(sc,(0,-1.9,.72),(0,0,.66),95);sc.render.filepath=f'{TMP}/t_{n}.png';t=time.time();bpy.ops.render.render(write_still=True);print(n,time.time()-t);o.append(Image.open(sc.render.filepath).convert('RGB'))
W=Image.new('RGB',(270*3,360*((len(o)+2)//3)));[W.paste(i,(270*(k%3),360*(k//3))) for k,i in enumerate(o)];W.save(TMP+'/face.png')
