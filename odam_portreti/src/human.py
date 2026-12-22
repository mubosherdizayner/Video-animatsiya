"""Photoreal-style portrait of a fictional man. MakeHuman CC0 base mesh/skin; hair, eyes, brows,
lashes, stubble, knitwear, shading and light are generated here. Rendered with Cycles.
usage: python human.py out.png [scale%] [samples]"""
import bpy,sys,os,numpy as np
from mathutils import Vector,Matrix
from scipy.spatial import cKDTree
OUT=sys.argv[1];SC=int(sys.argv[2]) if len(sys.argv)>2 else 40;SPP=int(sys.argv[3]) if len(sys.argv)>3 else 48
MH=os.environ.get('MH','/home/user/makehumancommunity/makehuman/makehuman/data');HF=os.environ.get('HF','/home/user/abdulrehman043/humanforge/assets/human')
TMP=os.environ.get('TMPDIR','/tmp');rs=np.random.default_rng(12)
ss=lambda a,b,x:(lambda k:k*k*(3-2*k))(np.clip((x-a)/(b-a),0,1))
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
# ------------------------------------------------ mesh + morphs
V=[];VT=[];G={};g=None
for l in open(MH+'/3dobjs/base.obj'):
    p=l.split()
    if not p:continue
    if p[0]=='v':V.append(list(map(float,p[1:4])))
    elif p[0]=='vt':VT.append(list(map(float,p[1:3])))
    elif p[0]=='g':g=p[1]
    elif p[0]=='f':G.setdefault(g,[]).append([tuple(int(q)-1 for q in s.split('/')[:2]) for s in p[1:]])
V=np.array(V);VT=np.array(VT)
def T(name,w=1.):
    f=f'{MH}/targets/{name}.target'
    if not os.path.exists(f):print('missing',name);return
    for l in open(f):
        p=l.split()
        if len(p)==4 and p[0][0]!='#':V[int(p[0])]+=w*np.array(list(map(float,p[1:])))
def LR(n,w):T(n.replace('@','l'),w);T(n.replace('@','r'),w)
T('macrodetails/caucasian-male-young',.72);T('macrodetails/asian-male-young',.28)
T('macrodetails/universal-male-young-averagemuscle-averageweight',.8);T('macrodetails/universal-male-young-maxmuscle-averageweight',.2)
T('macrodetails/proportions/male-young-averagemuscle-averageweight-idealproportions',.5)
T('head/head-oval',.35);T('head/head-rectangular',.25);T('head/head-age-incr',.12)
LR('cheek/@-cheek-bones-incr',.3);LR('cheek/@-cheek-volume-decr',.3)
T('chin/chin-width-incr',.25);T('chin/chin-prominent-incr',.2);T('chin/chin-bones-incr',.3)
T('nose/nose-hump-incr',.22);T('nose/nose-scale-horiz-decr',.12);T('nose/nose-width1-decr',.2);T('nose/nose-point-width-decr',.15)
T('mouth/mouth-lowerlip-volume-incr',.12);T('mouth/mouth-scale-horiz-incr',.12);T('mouth/mouth-philtrum-volume-incr',.3)
T('neck/neck-scale-horiz-incr',.2)
LR('eyes/@-eye-bag-incr',.18);LR('eyes/@-eye-height2-incr',.25)
for n,w in(('asym/asym-brown-1-l',.25),('asym/asym-cheek-1-r',.25),('asym/asym-jaw-1-l',.25),('asym/asym-mouth-1-r',.25),('asym/asym-nose-1-l',.22),('asym/asym-eye-2-r',.15)):T(n,w)
X='expression/units/caucasian/'
T(X+'mouth-corner-puller',.34);T('mouth/mouth-upperlip-volume-decr',.25);T(X+'eye-left-opened-up',.42);T(X+'eye-right-opened-up',.38);T(X+'eyebrows-left-inner-up',.12);T(X+'eyebrows-right-inner-up',.1)
V=np.stack([V[:,0],-V[:,2],V[:,1]],1)*.1            # metres, z up, face toward -y
used=lambda n:np.unique([c[0] for f in G[n] for c in f])
eyeC=[V[used(f'helper-{s}-eye')] for s in'lr'];eyeC=[((e.max(0)+e.min(0))/2,(e.max(0)-e.min(0)).max()/2) for e in eyeC]
V-=np.array([0,0,(eyeC[0][0][2])]);eyeC=[(c-np.array([0,0,eyeC[0][0][2]]) if i==0 else c,r) for i,(c,r) in enumerate(eyeC)]
E0=V[used('helper-l-eye')];E1=V[used('helper-r-eye')];eyes=[(((e.max(0)+e.min(0))/2),(e[:,0].max()-e[:,0].min())/2) for e in(E0,E1)]
print('eyes',eyes)
for i,(c,R) in enumerate(eyes):
    d=np.linalg.norm(V[:13380]-c,axis=1);print('lid dist',np.sort(d)[:12].round(4),'R',R)
body=G['body']
# ------------------------------------------------ blender setup
bpy.ops.wm.read_factory_settings(use_empty=True);sc=bpy.context.scene;col=sc.collection
def link(o):col.objects.link(o);return o
def mkmesh(name,verts,faces,uv=None,mat=None,sub=0):
    ids=np.unique([i for f in faces for i in f]);mp=-np.ones(len(verts),int);mp[ids]=np.arange(len(ids))
    m=bpy.data.meshes.new(name);m.from_pydata(verts[ids].tolist(),[],[[int(mp[i]) for i in f] for f in faces]);
    if uv is not None:
        l=m.uv_layers.new(name='UV');l.data.foreach_set('uv',np.array(uv,np.float32).ravel())
    m.polygons.foreach_set('use_smooth',[True]*len(m.polygons));o=link(bpy.data.objects.new(name,m))
    if mat:m.materials.append(mat)
    if sub:s=o.modifiers.new('s','SUBSURF');s.levels=s.render_levels=sub
    return o,ids
class N: # tiny node helper
    def __init__(s,name):s.m=bpy.data.materials.new(name);s.m.use_nodes=True;s.t=s.m.node_tree;s.t.nodes.clear();s.out=s.t.nodes.new('ShaderNodeOutputMaterial')
    def __call__(s,typ,props={},**inp):
        n=s.t.nodes.new('ShaderNode'+typ)
        for k,v in props.items():setattr(n,k,v)
        for k,v in inp.items():
            k=k.replace('_',' ');q=n.inputs[int(k[1:])] if k[0]=='i' and k[1:].isdigit() else n.inputs[k]
            if isinstance(v,bpy.types.NodeSocket):s.t.links.new(v,q)
            else:q.default_value=v
        return n
    def mix(s,a,b,f,mode='MIX'):
        n=s.t.nodes.new('ShaderNodeMix');n.data_type='RGBA';n.blend_type=mode
        for q,v in((n.inputs[0],f),(n.inputs[6],a),(n.inputs[7],b)):
            if isinstance(v,bpy.types.NodeSocket):s.t.links.new(v,q)
            else:q.default_value=v
        return n.outputs[2]
    def ramp(s,x,a,b,c=0.,d=1.):return s('MapRange',{'interpolation_type':'SMOOTHSTEP'},Value=x,From_Min=a,From_Max=b,To_Min=c,To_Max=d).outputs[0]
    def math(s,op,a,b=0.):return s('Math',{'operation':op},i0=a,i1=b).outputs[0]
def hexc(h,a=1):c=[int(h[i:i+2],16)/255 for i in(1,3,5)];return tuple(x/12.92 if x<.04045 else((x+.055)/1.055)**2.4 for x in c)+(a,)
from PIL import Image
def npimg(name,arr,data=False):
    p=f'{TMP}/{name}.png';Image.fromarray((np.clip(arr,0,1)*255).astype('u1')).save(p);i=bpy.data.images.load(p)
    if data:i.colorspace_settings.name='Non-Color'
    return i
# ------------------------------------------------ painted masks in UV space (face crop: x+1300,y+350 of 2048)
HL=np.array([[0,560],[150,555],[250,530],[320,455],[365,378],[430,362],[470,395],[490,440],[522,436],[534,385],[548,300],[585,284],[640,278],[705,270],[770,279],[825,286],[862,300],[876,385],[888,436],[920,440],[945,395],[985,362],[1045,378],[1090,455],[1160,530],[1260,555],[1400,560]],float)
yy,xx=np.mgrid[0:2048,0:2048];cx=xx-1300;cy=yy-350
from scipy.ndimage import gaussian_filter,zoom
def fbm(n,o=5,seed=0):
    r=np.random.default_rng(seed);a=np.zeros((n,n))
    for k in range(o):
        m=8*2**k;a+=zoom(r.random((m+2,m+2)),n/(m)*1.0,order=3)[:n,:n]*.5**k
    a-=a.min();return a/a.max()
hl=np.interp(cy,HL[:,0],HL[:,1])+(fbm(2048,7,1)-.5)*46
scalp=np.where((cx>-20)&(cy>-5)&(cy<1405),ss(20,-20,cx-hl),0)
def blob(x,y,rx,ry,p=1.):return np.exp(-(((cx-x)/rx)**2+((cy-y)/ry)**2)**p)
jaw=np.interp(cy,[440,500,560,620,705,790,850,910,970],[455,520,560,585,560,585,560,520,455])   # upper beard edge
beard=ss(-22,22,cx-jaw)*ss(735,655,cx+.0016*(cy-705)**2)*ss(425,500,cy)*ss(985,910,cy)
must=ss(505,518,cx)*ss(548,535,cx)*ss(615,640,cy)*ss(795,770,cy)*(1-.55*np.exp(-((cy-705)/9)**2))
lips=blob(566,707,37,54,3);beard=np.clip(np.maximum(beard,must*.95)-1.4*lips,0,1)*(.75+.5*(fbm(2048,5,4)-.5))
beard*=1-.6*blob(596,707,9,45)*0
sk=np.asarray(Image.open(HF+'/skins/middleage_caucasian_male_2k.webp').convert('RGB'))/255.
old=np.asarray(Image.open(HF+'/skins/old_caucasian_male_2k.webp').convert('RGB'))/255.
hp=lambda a,s:a-gaussian_filter(a,(s,s,0))
sk=sk+.45*hp(old,7)*(1-scalp[...,None])                       # borrow fine pore/crease detail
lum=lambda a:a@np.array([.3,.6,.1])
detail=np.clip(.5+2.2*(lum(hp(sk,5))),0,1)*(1-scalp)+.5*scalp
red=np.clip(.3*blob(495,705,28,36)+.5*blob(500,575,60,55)+.5*blob(500,835,60,55)+.22*blob(425,420,60,70)+.22*blob(425,995,60,70)+.25*blob(610,705,35,50),0,1)*(.7+.6*fbm(2048,6,8))
sk=sk*(1+(fbm(2048,6,2)[...,None]-.5)*np.array([.10,.13,.15]))
sk=sk*(1-red[...,None]*np.array([.02,.16,.17]))
sk=sk*(1-beard[...,None]*np.array([.20,.15,.11]))                 # five-o'clock shadow
sk=sk*(1-scalp[...,None]*np.array([.62,.66,.68]))
r=np.random.default_rng(3)                                       # moles / freckles
for x,y,s,a in[(470,612,2.6,.55),(628,800,2.2,.5),(330,820,1.8,.4)]+[(r.uniform(300,680),r.uniform(480,930),r.uniform(1.,1.7),r.uniform(.08,.2)) for _ in range(60)]:
    sk=sk*(1-(a*blob(x,y,s,s,1.5))[...,None]*np.array([.6,.8,.9]))
skinI=npimg('skin',sk);detI=npimg('detail',detail,1);mskI=npimg('mask',np.stack([scalp,beard,lips],-1),1)
def sample(img,uv):
    x=np.clip((uv[:,0]*2047).astype(int),0,2047);y=np.clip(((1-uv[:,1])*2047).astype(int),0,2047);return img[y,x]
# ------------------------------------------------ skin
n=N('skin');uv=n('UVMap',{'uv_map':'UV'}).outputs[0]
tex=lambda i:n('TexImage',{'image':i,'interpolation':'Cubic'},Vector=uv).outputs
obj=n('TexCoord').outputs['Object']
nz=lambda s,d=6.,r=.55:n('TexNoise',Vector=obj,Scale=s,Detail=d,Roughness=r).outputs[0]
pores=n('TexVoronoi',{'feature':'F1'},Vector=obj,Scale=1150.,Randomness=1.).outputs[0];lines=n('TexVoronoi',{'feature':'DISTANCE_TO_EDGE'},Vector=obj,Scale=620.).outputs[0]
mk=n('SeparateColor',Color=tex(mskI)[0]).outputs
h=n.math('ADD',n.math('MULTIPLY',n.ramp(pores,.0,.42),.55),n.math('MULTIPLY',n.ramp(lines,0.,.16),.2));h=n.math('ADD',h,n.math('MULTIPLY',nz(260.),.9))
b1=n('Bump',Strength=.42,Distance=.00038,Height=h).outputs[0];b2=n('Bump',Strength=.55,Distance=.0007,Height=tex(detI)[0],Normal=b1).outputs[0]
colr=n.mix(tex(skinI)[0],(.93,.80,.72,1),1.,'MULTIPLY');colr=n.mix(colr,(.93,.74,.70,1),n.math('MULTIPLY',mk[2],.35),'MULTIPLY')
rough=n.math('ADD',n.ramp(nz(45.),.3,.7,.40,.54),n.math('MULTIPLY',mk[2],-.10))
sp=n('BsdfPrincipled',{'subsurface_method':'RANDOM_WALK_SKIN'},Base_Color=colr,Roughness=rough,IOR=1.42,Subsurface_Weight=1.,Subsurface_Radius=(1.,.34,.19),Subsurface_Scale=.0032,Specular_IOR_Level=.46,Coat_Weight=.06,Coat_Roughness=.28,Normal=b2)
n.t.links.new(sp.outputs[0],n.out.inputs[0]);skin=n.m
bf=[[c[0] for c in f] for f in body];buv=[VT[c[1]] for f in body for c in f]
hd,ids=mkmesh('body',V,bf,buv,skin,3)
# evaluated surface for rooting hair
dg=bpy.context.evaluated_depsgraph_get();hd.modifiers['s'].levels=2;dg.update();ev=hd.evaluated_get(dg).to_mesh();ev.calc_loop_triangles()
P=np.empty(len(ev.vertices)*3,np.float32);ev.vertices.foreach_get('co',P);P=P.reshape(-1,3).astype(float)
NV=np.empty(len(ev.vertices)*3,np.float32);ev.vertices.foreach_get('normal',NV);NV=NV.reshape(-1,3).astype(float)
tl=np.empty(len(ev.loop_triangles)*3,int);ev.loop_triangles.foreach_get('loops',tl);tl=tl.reshape(-1,3);tv=np.empty(len(tl)*3,int);ev.loop_triangles.foreach_get('vertices',tv);tv=tv.reshape(-1,3)
UV=np.empty(len(ev.loops)*2,np.float32);ev.uv_layers['UV'].data.foreach_get('uv',UV);UV=UV.reshape(-1,2).astype(float);hd.modifiers['s'].levels=3
top=P[tv].mean(1)[:,2]>-.2;tu=UV[tl].mean(1);tri=np.where(top&(tu[:,0]>.63)&(np.abs(tu[:,1]-.485)<.345))[0]
area=np.linalg.norm(np.cross(P[tv[tri,1]]-P[tv[tri,0]],P[tv[tri,2]]-P[tv[tri,0]]),axis=1);print('head area',area.sum())
def roots(m,mask,seed=0,pw=1.):
    r=np.random.default_rng(seed);t=tri[r.choice(len(tri),m,p=area/area.sum())];a=np.sqrt(r.random((m,1)));b=r.random((m,1));w=np.hstack([1-a,a*(1-b),a*b])
    u=(UV[tl[t]]*w[...,None]).sum(1);k=sample(mask,u)**pw>r.random(m)
    return((P[tv[t]]*w[...,None]).sum(1)[k],nrm((NV[tv[t]]*w[...,None]).sum(1))[k],u[k])
sel=P[:,2]>-.16;tree=cKDTree(P[sel]);PS=P[sel];NS=NV[sel]
def pushout(p,off):
    d,i=tree.query(p);s=((p-PS[i])*NS[i]).sum(-1);return p+NS[i]*np.maximum(0,off-s)[:,None]
def strands(name,pts,r0,r1,mat,taper=1.):  # pts (n,k,3)
    m,k=pts.shape[:2];c=bpy.data.hair_curves.new(name);c.add_curves([k]*m);c.attributes['position'].data.foreach_set('vector',pts.astype(np.float32).ravel())
    t=np.linspace(0,1,k);rad=np.broadcast_to(r0*(1-t**1.6)+r1*t**1.6,(m,k))*rs.uniform(.75,1.2,(m,1))
    a=c.attributes.get('radius') or c.attributes.new('radius','FLOAT','POINT');a.data.foreach_set('value',rad.astype(np.float32).ravel());c.materials.append(mat);return link(bpy.data.objects.new(name,c))
def hairmat(name,mel,red=.6,rough=.28,rr=.12):
    n=N(name);b=n('BsdfHairPrincipled',{'model':'CHIANG','parametrization':'MELANIN'},Melanin=mel,Melanin_Redness=red,Roughness=rough,Radial_Roughness=.35,Random_Color=.25,Random_Roughness=.2,IOR=1.55,Coat=0.)
    n.t.links.new(b.outputs[0],n.out.inputs[0]);n.t.links.new(n('HairInfo').outputs['Random'],b.inputs['Random']);return n.m
dark=hairmat('hair',.80,.45,.32)
# ------------------------------------------------ head hair: short tapered sides, textured swept top
hc=np.array([0,eyes[0][0][1]+.085,.045]);
def comb(p):
    q=p-hc;d=np.stack([.55+0*q[:,0]+q[:,0]*2,np.full(len(p),.95),np.full(len(p),.10)],1)
    side=ss(.052,.076,np.abs(q[:,0]));back=ss(.03,.085,q[:,1])
    ds=np.stack([np.sign(q[:,0])*.1,np.full(len(p),.42),np.full(len(p),-1.)],1);db=np.stack([q[:,0]*1.5,np.full(len(p),.2),np.full(len(p),-1.)],1)
    d=d*(1-side)[:,None]+ds*side[:,None];return nrm(d*(1-back)[:,None]+db*back[:,None])
def grow(p,nm,L,K,lift,seed,wild=.12):
    r=np.random.default_rng(seed);pts=[p-nm*.0006];d=nrm(nm*lift[:,None]+comb(p)*.55+r.normal(size=p.shape)*wild);q=p.copy();jit=r.normal(size=p.shape)*wild*.6
    for k in range(1,K):
        t=k/(K-1);_,i=tree.query(q);nn=NS[i];c=comb(q);c=nrm(c-nn*(c*nn).sum(1,keepdims=True)*.9)
        d=nrm(d*.60+(c+nn*(lift*(.55-.95*t))[:,None]+jit+np.array([0,0,-.10*t]))*.40);q=q+d*(L/(K-1))[:,None];q=pushout(q,.0008+.0025*t*np.minimum(1,L/.03));pts.append(q.copy())
    return np.stack(pts,1)
p,nm,u=roots(260000,scalp,21,1.3);z=p[:,2]
el=ss(.045,.092,z)*(1-.5*ss(.05,.10,p[:,1]-hc[1]));el=el*(1-.72*ss(.040,.066,np.abs(p[:,0])));front=ss(-.03,-.085,p[:,1]-hc[1])
L=(.0038+.052*el**1.35+.010*front*el)*rs.uniform(.5,1.18,len(p));lift=.55+.95*front*el+.25*el
print('strands',len(p));K=13
H=grow(p,nm,L,K,lift,5)
# clumping toward guide strands
gi=rs.choice(len(p),1500,replace=False);gt=cKDTree(p[gi]);dd,ii=gt.query(p,k=2);w=rs.random(len(p))<.8;ii=np.where(w,ii[:,0],ii[:,1]);gs=gi[ii]
t=np.linspace(0,1,K)[None,:,None];amt=(rs.uniform(.5,.98,len(p))*np.minimum(1,L/.025))[:,None,None]
off=(p-p[gs])[:,None,:];tgt=H[gs]+off*(1-.75*t);H=H*(1-amt*t**1.1)+tgt*(amt*t**1.1)
fly=rs.random(len(p))<.035;H[fly]+=rs.normal(size=(fly.sum(),1,3))*.0035*(t**1.5)
sh=H.shape;long=L>.012;q=H[long][:,1:];H[np.ix_(np.where(long)[0],range(1,K))]=pushout(q.reshape(-1,3),.0007).reshape(q.shape)
strands('hair',H,.000046,.000016,dark)
# ------------------------------------------------ beard stubble, vellus fuzz
def shortfur(name,mask,cnt,seed,L,r0,mat,dirv,lean,pw=1.):
    p,nm,u=roots(cnt,mask,seed,pw);r=np.random.default_rng(seed+1);d0=np.array(dirv)[None]+np.stack([np.sign(p[:,0])*.3,0*p[:,0],0*p[:,0]],1);d=nrm(nm*(1-lean)+d0*lean+r.normal(size=p.shape)*.22)
    l=(L*r.uniform(.5,1.3,len(p)))[:,None];pts=np.stack([p-nm*.0004+d*l*s+np.array([0,0,-.18])*l*s*s for s in(0,.5,1)],1);strands(name,pts,r0,r0*.45,mat)
shortfur('stubble',beard,150000,31,.0021,.000037,hairmat('st',.9,.6,.35),[0,-.1,-1],.55,1.3)
face=((1-scalp)*(1-lips)*(cx>200)*(cx<745)).astype(float)
for e in(630,780):face*=1-blob(412,e,22,48,3)
shortfur('vellus',face,60000,41,.0018,.0000085,hairmat('ve',.12,.3,.4),[0,.1,-1],.62)
# ------------------------------------------------ brows (drawn in UV, projected to 3D)
BRX=[379,376,371,372,384];br=np.zeros((2048,2048))
def browshape(sgn):
    yc=705+sgn*(cy-705);d=yc-705           # d: distance from midline
    mid=np.interp(d,[22,50,90,125,160],BRX);hw=np.interp(d,[20,30,60,100,130,160],[5,8,8.2,6.6,4.2,1.8])
    return ss(hw+2.5,hw-3.5,np.abs(cx-mid))*ss(20,34,d)*ss(164,146,d)
for s in(1,-1):br=np.maximum(br,browshape(s))
p,nm,u=roots(330000,br,51,1.2);cu=u[:,0]*2047-1300;cd=np.abs((1-u[:,1])*2047-350-705);sg=np.sign(p[:,0])
kk=ss(28,60,cd);mid=np.interp(cd,[22,50,90,125,160],BRX);vert=np.clip((cu-mid)/10,-1,1)
dz=(1-kk)*1.0+kk*(.28+.45*vert)-.35*ss(100,150,cd);d=nrm(np.stack([sg*(.35+.75*kk),.25*kk,dz],1)+rs.normal(size=p.shape)*.13);d=nrm(d-nm*(d*nm).sum(1,keepdims=True)*.95+nm*.30)
keep=rs.random(len(p))<.85;p,nm,d=p[keep],nm[keep],d[keep];l=(.0072*rs.uniform(.55,1.15,len(p)))[:,None]
strands('brows',np.stack([p-nm*.0004+d*l*s-nm*l*.28*s*s+np.array([0,0,-.12])*l*s*s for s in np.linspace(0,1,5)],1),.000046,.000016,hairmat('br',.95,.3,.35));print('brow',len(p))
# ------------------------------------------------ lashes from MakeHuman lash strips
LP=[]
for si,s in enumerate('lr'):
    c,R=eyes[si]
    for k,cnt in(('1',9),('2',9)):
        for f in G[f'helper-{s}-eyelashes-{k}']:
            q=V[[a[0] for a in f]];dist=np.linalg.norm(q-c,axis=1);e=[(i,(i+1)%4) for i in range(4)];b=min(e,key=lambda i:dist[i[0]]+dist[i[1]]);o=[(b[1]+1)%4,(b[1]+2)%4]
            a0,a1=q[b[0]],q[b[1]];t1,t0=q[o[0]],q[o[1]];up=(t0+t1-a0-a1)[2]>0
            for _ in range(cnt if up else 5):
                w=rs.random();a=a0+(a1-a0)*w;tp=t0+(t1-t0)*w;v=tp-a;v=v*(rs.uniform(.55,.95) if up else rs.uniform(.35,.6))+rs.normal(size=3)*.0006
                LP.append([a+v*s_+np.array([0,0,(.0016 if up else -.0006)])*(s_*s_-s_*.55) for s_ in np.linspace(0,1,6)])
strands('lashes',np.array(LP),.000042,.00001,hairmat('la',1.,.3,.3))
# ------------------------------------------------ eyes
m=1024;yy2,xx2=np.mgrid[0:m,0:m];X_=(xx2/(m-1)-.5)*2;Y_=(yy2/(m-1)-.5)*2;rr=np.hypot(X_,Y_);an=np.arctan2(Y_,X_)
IR=.455;q=rr/IR;fb=np.zeros_like(rr)      # iris radius as fraction of ball radius
r=np.random.default_rng(9)
for k in range(5):
    na=70*2**k;tab=r.random((14,na));A=((an/(2*np.pi)+.5)*na);R0=np.clip(q,0,1)*12;i=A.astype(int);f=A-i;j=R0.astype(int);g_=R0-j
    a=tab[j,i%na]*(1-f)+tab[j,(i+1)%na]*f;b=tab[j+1,i%na]*(1-f)+tab[j+1,(i+1)%na]*f;fb+=(a*(1-g_)+b*g_)*.62**k
fb=(fb-fb.min())/(fb.max()-fb.min());fb=ss(.2,.8,fb)
c1=np.array([.075,.026,.009]);c2=np.array([.40,.165,.045]);ir=c1+(c2-c1)*(fb*(.45+.65*np.exp(-((q-.52)/.22)**2)))[...,None]
ir*=(1-.85*ss(.74,1.0,q))[...,None];ir*=ss(.30,.35,q+.012*(fb-.5))[...,None]
scl=np.array([.83,.78,.74])*np.ones((m,m,3));vn=fbm(m,6,6);ve=np.exp(-(np.abs(vn-.5)/.012)**2)*ss(.55,.95,rr);scl=scl*(1-ve[...,None]*np.array([.06,.30,.30]))*(1-(ss(.6,1.,rr)*.22)[...,None]*np.array([.4,1,1]))
eye=scl+(ir-scl)*ss(1.05,.95,q)[...,None];irisI=npimg('iris',np.where(eye<=.0031308,eye*12.92,1.055*np.clip(eye,0,1)**(1/2.4)-.055))
n=N('eye');oc=n('TexCoord').outputs['Object'];mp=n('Mapping',Vector=oc,Location=(.5,.5,0),Scale=(.5,.5,.5)).outputs[0]
t=n('TexImage',{'image':irisI,'extension':'EXTEND'},Vector=mp).outputs[0]
b=n('BsdfPrincipled',Base_Color=t,Roughness=.45,Subsurface_Weight=.25,Subsurface_Radius=(1,.5,.35),Subsurface_Scale=.0012);n.t.links.new(b.outputs[0],n.out.inputs[0]);eyeM=n.m
n=N('cornea');gl=n('BsdfGlass',Roughness=.0,IOR=1.34,Color=(1,1,1,1));tr=n('BsdfTransparent');lp=n('LightPath');ms=n('MixShader',i0=n.math('MAXIMUM',lp.outputs['Is Shadow Ray'],lp.outputs['Is Diffuse Ray']),i1=gl.outputs[0],i2=tr.outputs[0]);n.t.links.new(ms.outputs[0],n.out.inputs[0]);corM=n.m
def ball(prof,nr=72,na=96):   # surface of revolution; +Z is gaze
    th=np.linspace(0,np.pi,nr);v=[];f=[]
    for a in th:
        r_,z_=prof(a);v+=[(r_*np.cos(b),r_*np.sin(b),z_) for b in np.linspace(0,2*np.pi,na,endpoint=False)]
    for i in range(nr-1):
        for j in range(na):f.append((i*na+j,(i+1)*na+j,(i+1)*na+(j+1)%na,i*na+(j+1)%na))
    return np.array(v),f
thI=np.arcsin(IR)
def inner(a):
    if a>=thI:return .985*np.sin(a),.985*np.cos(a)
    k=a/thI;return .985*IR*k,.985*np.cos(thI)-.035*(1-k*k)
def outer(a):b=.155*np.exp(-(a/(thI*.80))**4);return np.sin(a)*(1+b*.15),np.cos(a)+b*.92
CAM=Vector((-.21,-1.36,.0));AIM=Vector((.004,eyes[0][0][1]+.055,-.034))
for i,(c,R) in enumerate(eyes):
    gz=(CAM-Vector(c)).normalized();rot=gz.to_track_quat('Z','Y').to_matrix().to_4x4()
    for nm_,pf,mt in(('ball',inner,eyeM),('cornea',outer,corM)):
        v,f=ball(pf);o,_=mkmesh(f'{nm_}{i}',v,f,None,mt);o.matrix_world=Matrix.Translation(Vector(c))@rot@Matrix.Scale(R*.995,4)
# ------------------------------------------------ crew-neck jumper grown from the torso
nk=V[ids][(np.abs(V[ids][:,0])<.02)&(V[ids][:,2]<-.12)&(V[ids][:,2]>-.2)]
NY=eyes[0][0][1]+.105
def cut(v):
    rad=np.hypot(v[:,0]/.074,np.maximum(0,v[:,1]-NY)/.085);return np.minimum(-.115,-.168+.40*(v[:,1]-NY)+.16*np.maximum(0,rad-1.))        # neckline plane, higher at the back
low=(V[:,2]<cut(V))&(V[:,2]>-.75)&(np.abs(V[:,0])<.52)
sf=[f for f in bf if all(low[i] for i in f)]
nor=np.zeros_like(V)
for f in bf:a=np.cross(V[f[1]]-V[f[0]],V[f[2]]-V[f[0]]);nor[f]+=a
nor=nrm(nor);W=V.copy();dn=np.clip((cut(V)-V[:,2])/.09,0,1);W+=nor*(.005+.013*dn)[:,None]
adj={}
for f in sf:
    for a,b in zip(f,f[1:]+f[:1]):adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
ec={}
for f in sf:
    for a,b in zip(f,f[1:]+f[:1]):ec[frozenset((a,b))]=ec.get(frozenset((a,b)),0)+1
bd={i for e,c in ec.items() if c==1 for i in e}
for it in range(14):
    W2=W.copy()
    for a,s in adj.items():
        if a in bd:continue
        W2[a]=W[a]*.45+W[list(s)].mean(0)*.55
    W=W2
n=N('knit');obj=n('TexCoord').outputs['Object'];sx=n('SeparateXYZ',Vector=obj).outputs
wob=n('TexNoise',Vector=obj,Scale=9.,Detail=3.).outputs[0]
ax=n.math('ADD',n.math('MULTIPLY',sx[0],430.*6.283/2),n.math('MULTIPLY',wob,3.));az=n.math('ADD',n.math('MULTIPLY',sx[2],340.*6.283),n.math('MULTIPLY',wob,3.))
s1=n.math('ABSOLUTE',n.math('SINE',ax));vv=n.math('SINE',n.math('ADD',az,n.math('MULTIPLY',s1,2.6)));hh=n.math('ADD',n.math('MULTIPLY',n.math('ADD',vv,1.),.32),n.math('MULTIPLY',n.math('POWER',s1,.5),.6))
fz=n('TexNoise',Vector=obj,Scale=900.,Detail=5.,Roughness=.7).outputs[0];hh=n.math('ADD',hh,n.math('MULTIPLY',fz,.5))
fold=n('TexNoise',Vector=n('Mapping',Vector=obj,Scale=(1.,1.,.45)).outputs[0],Scale=13.,Detail=2.,Distortion=.6).outputs[0]
bb=n('Bump',Strength=.5,Distance=.03,Height=fold).outputs[0];bb=n('Bump',Strength=.85,Distance=.0011,Height=hh,Normal=bb).outputs[0]
cl=n.mix(hexc('#14263a'),hexc('#2f4d68'),n.ramp(hh,.3,1.3));b=n('BsdfPrincipled',Base_Color=cl,Roughness=.92,Sheen_Weight=.35,Sheen_Roughness=.45,Sheen_Tint=(.6,.75,.95,1),Specular_IOR_Level=.2,Normal=bb);n.t.links.new(b.outputs[0],n.out.inputs[0]);knit=n.m
# collar tube along the neck boundary
bl=np.array([i for i in bd if np.abs(V[i,0])<.16 and V[i,2]>-.30]);cen=W[bl].mean(0);ang=np.arctan2(W[bl][:,1]-cen[1],W[bl][:,0]-cen[0]);od=np.argsort(ang);A=ang[od];Bp=W[bl][od];A=np.r_[A-2*np.pi,A,A+2*np.pi];Bp=np.r_[Bp,Bp,Bp]
th=np.linspace(-np.pi,np.pi,1200,endpoint=False);ring=np.stack([np.interp(th,A,Bp[:,k]) for k in range(3)],1)
F=np.fft.rfft(ring,axis=0);F[4:]=0;ring=np.fft.irfft(F,1200,axis=0);W[bl]=np.stack([np.interp(ang,th,ring[:,k]) for k in range(3)],1)+np.array([0,0,-.003])
for _ in range(4):
    W2=W.copy()
    for a,q_ in adj.items():
        if a not in bd:W2[a]=W[a]*.5+W[list(q_)].mean(0)*.5
    W=W2
mkmesh('jumper',W,sf,None,knit,3)
rad=nrm((ring-ring.mean(0))*np.array([1,1,0]));cv=[];cf=[];M=28
for i in range(1200):
    rib=1+.05*np.sin(i/1200*2*np.pi*120)
    for j in range(M):
        a=j/M*2*np.pi;cv.append(ring[i]+rad[i]*(.0005+.0052*np.cos(a)*rib)+np.array([0,0,.003+.0115*np.sin(a)])+rad[i]*(-.0035*np.sin(a)))
        cf.append((i*M+j,((i+1)%1200)*M+j,((i+1)%1200)*M+(j+1)%M,i*M+(j+1)%M))
mkmesh('collar',np.array(cv),cf,None,knit)
# ------------------------------------------------ light, background, camera
def area(name,loc,tgt,size,power,colr):
    l=bpy.data.lights.new(name,'AREA');l.size=size;l.energy=power;l.color=colr;o=link(bpy.data.objects.new(name,l));o.location=loc;o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler();o.visible_camera=False;return o
fc=(0,-.05,-.02)
area('key',(-1.05,-1.05,.75),fc,.55,16,(1,.93,.85));area('eyel',(-.32,-1.5,.42),fc,.28,2.6,(1,.95,.9));area('fill',(1.5,-1.3,.1),fc,1.8,4.2,(.72,.84,1));area('rim',(1.0,1.0,.65),fc,.5,21,(1,.78,.55));area('rim2',(-1.1,1.0,.5),fc,.6,8,(.6,.78,1))
w=bpy.data.worlds.new('w');sc.world=w;w.use_nodes=True;w.node_tree.nodes['Background'].inputs[0].default_value=(.10,.12,.15,1);w.node_tree.nodes['Background'].inputs[1].default_value=.55
n=N('bg');oc=n('TexCoord').outputs['Object'];sx=n('SeparateXYZ',Vector=oc).outputs;c=n.mix(hexc('#1b242c'),hexc('#4b4a46'),n.ramp(sx[1],-1.6,1.4));c=n.mix(c,hexc('#a9764a'),n.math('MULTIPLY',n.ramp(n('VectorMath',{'operation':'LENGTH'},i0=n('Mapping',Vector=oc,Location=(-.9,-.3,0)).outputs[0]).outputs['Value'],2.,.0),.55));e=n('Emission',Color=c,Strength=.8);n.t.links.new(e.outputs[0],n.out.inputs[0])
bg,_=mkmesh('bg',np.array([[-4,-4,0],[4,-4,0],[4,4,0],[-4,4,0]],float),[(0,1,2,3)],None,n.m);bg.location=(.9,3.6,0);bg.rotation_euler=(np.pi/2,0,0);bg.visible_diffuse=False;bg.visible_glossy=False
r=np.random.default_rng(6)
for i in range(16):
    n=N(f'bk{i}');cc=[(1,.62,.28,1),(1,.78,.5,1),(1,.7,.4,1)][r.integers(3)];n.t.links.new(n('Emission',Color=cc,Strength=float(r.uniform(.5,1.3))).outputs[0],n.out.inputs[0]);v,f=ball(lambda a:(np.sin(a),np.cos(a)),12,16);o,_=mkmesh(f'bk{i}',v,f,None,n.m);o.location=(r.uniform(-.2,1.9),3.3,r.uniform(-.7,1.2));o.scale=[.05]*3;o.visible_diffuse=False;o.visible_glossy=False
ca=bpy.data.cameras.new('c');co=link(bpy.data.objects.new('c',ca));co.location=CAM;co.rotation_euler=(AIM-CAM).to_track_quat('-Z','Y').to_euler();ca.sensor_fit='VERTICAL';ca.sensor_height=36;ca.lens=108;ca.clip_start=.01
ca.dof.use_dof=True;ca.dof.focus_distance=(CAM-Vector(eyes[1][0])).length-.008;ca.dof.aperture_fstop=8.0
sc.camera=co;rd=sc.render;rd.engine='CYCLES';rd.resolution_x=1080;rd.resolution_y=1920;rd.resolution_percentage=SC;c=sc.cycles;c.device='CPU';c.samples=SPP;c.use_adaptive_sampling=True;c.adaptive_threshold=.012;c.use_denoising=True;c.denoiser='OPENIMAGEDENOISE';c.max_bounces=10;c.transparent_max_bounces=16;c.sample_clamp_indirect=4;c.caustics_reflective=c.caustics_refractive=False
sc.cycles_curves.shape='RIBBONS';sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Medium High Contrast';sc.view_settings.exposure=float(os.environ.get('EV','0'))
crop=os.environ.get('CROP')
if crop:rd.use_border=rd.use_crop_to_border=True;rd.border_min_x,rd.border_max_x,rd.border_min_y,rd.border_max_y=map(float,crop.split(','))
rd.image_settings.file_format='PNG';rd.filepath=os.path.abspath(OUT);bpy.ops.render.render(write_still=True)
