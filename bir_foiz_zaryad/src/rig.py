"""Blender side of the boy: materials, hair, brows, lashes, eyes, sweater and per-frame update."""
import bpy,os,numpy as np
from mathutils import Vector,Matrix
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,zoom
from PIL import Image
import char as ch
from char import ss,nrm,ID,HD
TMP=os.environ.get('TMPDIR','/tmp');rs=np.random.default_rng(12)
def link(o):bpy.context.scene.collection.objects.link(o);return o
def hexc(h,a=1):c=[int(h[i:i+2],16)/255 for i in(1,3,5)];return tuple(x/12.92 if x<.04045 else((x+.055)/1.055)**2.4 for x in c)+(a,)
class N:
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
    def done(s,sh):s.t.links.new(sh.outputs[0],s.out.inputs[0]);return s.m
def npimg(name,arr,data=False):
    p=f'{TMP}/{name}_{os.getpid()}.png';Image.fromarray((np.clip(arr,0,1)*255).astype('u1')).save(p);i=bpy.data.images.load(p);i.pack();os.remove(p)
    if data:i.colorspace_settings.name='Non-Color'
    return i
def mkmesh(name,v,f,uv=None,mat=None,sub=0,smooth=True):
    m=bpy.data.meshes.new(name);m.from_pydata(np.asarray(v).tolist(),[],[list(map(int,q)) for q in f])
    if uv is not None:m.uv_layers.new(name='UV').data.foreach_set('uv',np.array(uv,np.float32).ravel())
    if smooth:m.polygons.foreach_set('use_smooth',[True]*len(m.polygons))
    o=link(bpy.data.objects.new(name,m))
    if mat:m.materials.append(mat)
    if sub:s=o.modifiers.new('s','SUBSURF');s.levels=s.render_levels=sub
    return o
def setv(o,v):o.data.vertices.foreach_set('co',np.asarray(v,np.float32).ravel());o.data.update()
class Part:                                         # subset of body-mesh vertices
    def __init__(s,name,faces,uv,mat,sub):
        s.ids=np.unique([i for f in faces for i in f]);mp=-np.ones(len(ch.V),int);mp[s.ids]=np.arange(len(s.ids));s.o=mkmesh(name,ch.V[s.ids],[[mp[i] for i in f] for f in faces],uv,mat,sub)
    def set(s,Y):setv(s.o,Y[s.ids])
def strands(name,m,k,r0,r1,mat,seed=1):
    c=bpy.data.hair_curves.new(name);c.add_curves([k]*m);t=np.linspace(0,1,k);r=np.random.default_rng(seed)
    rad=np.broadcast_to(r0*(1-t**1.6)+r1*t**1.6,(m,k))*r.uniform(.75,1.2,(m,1));a=c.attributes.get('radius') or c.attributes.new('radius','FLOAT','POINT');a.data.foreach_set('value',rad.astype(np.float32).ravel());c.materials.append(mat);return link(bpy.data.objects.new(name,c))
def setc(o,p):o.data.attributes['position'].data.foreach_set('vector',np.asarray(p,np.float32).ravel());o.data.update_tag()
def hairmat(name,mel,red,rough):
    n=N(name);b=n('BsdfHairPrincipled',{'model':'CHIANG','parametrization':'MELANIN'},Melanin=mel,Melanin_Redness=red,Roughness=rough,Radial_Roughness=.4,Random_Color=.25,Random_Roughness=.2,IOR=1.55);n.t.links.new(n('HairInfo').outputs['Random'],b.inputs['Random']);return n.done(b)
def plainlash():n=N('la');return n.done(n('BsdfPrincipled',Base_Color=(.012,.007,.005,1),Roughness=.5))
yy,xx=np.mgrid[0:2048,0:2048];cx=xx-1300;cy=yy-350
def fbm(n,o=5,seed=0):
    r=np.random.default_rng(seed);a=np.zeros((n,n))
    for k in range(o):m=8*2**k;a+=zoom(r.random((m+2,m+2)),n/m,order=3)[:n,:n]*.5**k
    a-=a.min();return a/a.max()
HL=np.array([[0,560],[150,555],[250,530],[320,455],[365,372],[430,345],[470,350],[490,372],[522,360],[548,322],[585,304],[640,292],[705,288],[770,292],[825,304],[862,322],[888,360],[920,372],[945,350],[985,345],[1045,372],[1090,455],[1160,530],[1260,555],[1400,560]],float)
blob=lambda x,y,rx,ry,p=1.:np.exp(-(((cx-x)/rx)**2+((cy-y)/ry)**2)**p)
def sample(img,uv):return img[np.clip(((1-uv[:,1])*2047).astype(int),0,2047),np.clip((uv[:,0]*2047).astype(int),0,2047)]
class Boy:
    def __init__(b,hair=1.,sweater=('#c8862a','#e0a645')):
        V,G=ch.V,ch.G;body=G['body'];bf=[[c[0] for c in f] for f in body]
        hl=np.interp(cy,HL[:,0],HL[:,1])+(fbm(2048,6,1)-.5)*40;scalp=np.where((cx>-20)&(cy>-5)&(cy<1405),ss(20,-20,cx-hl),0)
        lips=blob(566,707,34,52,3)
        base=np.ones((2048,2048,3))*np.array([.90,.66,.53])            # sRGB peach
        red=np.clip(.75*blob(500,560,75,62)+.75*blob(500,850,75,62)+.55*blob(497,705,30,40)+.45*blob(425,420,80,90)+.45*blob(425,995,80,90)+.25*blob(640,705,45,60)+.18*blob(385,570,60,75)+.18*blob(385,840,60,75),0,1)
        hands=(cx<-300)*0.
        base=base*(1+(fbm(2048,4,2)[...,None]-.5)*np.array([.05,.07,.08]));base=base*(1-red[...,None]*np.array([.02,.25,.27]));base=base*(1-lips[...,None]*np.array([.16,.44,.40]));base=base*(1-.82*scalp[...,None]*np.array([.85,.9,.93]))
        for x,y,s in((470,580,3.2),(520,545,2.6),(485,535,2.4),(505,600,2.4),(472,828,3.),(515,862,2.6),(490,880,2.4),(505,812,2.4)):base=base*(1-(.33*blob(x,y,s,s,1.5))[...,None]*np.array([.5,.8,.9]))
        n=N('skin');tx=n('TexImage',{'image':npimg('skin',base)},Vector=n('UVMap',{'uv_map':'UV'}).outputs[0]).outputs[0]
        # soft warm rim like a painted outline
        lw=n('LayerWeight',Blend=.35).outputs['Facing'];tx=n.mix(tx,hexc('#d9653f'),n.ramp(lw,.55,1.,0,.55))
        nb=n('TexNoise',Vector=n('TexCoord').outputs['UV'],Scale=260.,Detail=3.).outputs[0]
        b.skinm=n.done(n('BsdfPrincipled',{'subsurface_method':'RANDOM_WALK'},Base_Color=tx,Roughness=.47,Subsurface_Weight=.8,Subsurface_Radius=(1.,.36,.2),Subsurface_Scale=.006,Specular_IOR_Level=.4,Normal=n('Bump',Strength=.08,Distance=.0006,Height=nb).outputs[0]))
        # ---- sweater from the torso and arms
        aw={s:np.zeros(len(V)) for s in'LR'};asx={s:np.zeros(len(V)) for s in'LR'};
        for s in'LR':aw[s][ch.ARM[s]['idx']]=ch.ARM[s]['wa'];asx[s][ch.ARM[s]['idx']]=ch.ARM[s]['s']
        S_=np.maximum(np.where(aw['L']>.5,asx['L'],0),np.where(aw['R']>.5,asx['R'],0));isarm=np.maximum(aw['L'],aw['R'])>.5
        nz_=HD[ID['neck01']][2];ny=HD[ID['neck02']][1];cut=nz_-.045+.35*(V[:,1]-ny)
        rn=np.hypot(V[:,0]/.082,(V[:,1]-ny-.012)/.088);wear=((V[:,2]<cut)|isarm|((rn>1)&(V[:,2]<nz_+.02)&(ch.W[:,[i for i in ch.sub('head')]].sum(1)<.02)&(V[:,1]>ny-.085)))&(S_<.95)&(isarm|(V[:,2]>-.12));wear[len(V):]=0
        sf=[f for f in bf if all(wear[i] for i in f)]
        nor=np.zeros_like(V)
        for f in bf:a=np.cross(V[f[1]]-V[f[0]],V[f[2]]-V[f[0]]);nor[f]+=a
        nor=nrm(nor);W=V.copy();off=np.where(isarm,.008+.018*ss(.25,.72,S_)*(1-ss(.80,.885,S_))-.0045*ss(.84,.90,S_),.016);near=np.clip(np.maximum((cut-V[:,2])/.06,(rn-1)/.8),0,1);off=np.where(isarm,off,.006+(off-.006)*near);W+=nor*off[:,None]
        adj={};ec={}
        for f in sf:
            for p,q in zip(f,f[1:]+f[:1]):adj.setdefault(p,set()).add(q);adj.setdefault(q,set()).add(p);e=frozenset((p,q));ec[e]=ec.get(e,0)+1
        bd={i for e,c in ec.items() if c==1 for i in e};keys=np.array(list(adj));nb=[np.array(list(adj[k])) for k in keys]
        for it in range(20):
            W2=W.copy()
            for k,q in zip(keys,nb):
                if k not in bd and not(isarm[k] and S_[k]>.84):W2[k]=W[k]*.45+W[q].mean(0)*.55
            W=W2
        b.W=W;b.wearn=np.where(wear)[0]
        n=N('knit');oc=n('TexCoord').outputs['UV'];ge=n('Attribute',{'attribute_name':'rest'}).outputs['Vector'];sx=n('SeparateXYZ',Vector=ge).outputs
        fz=n('TexNoise',Vector=ge,Scale=420.,Detail=3.).outputs[0];fold=n('TexNoise',Vector=n('Mapping',Vector=ge,Scale=(1.,1.,.6)).outputs[0],Scale=17.,Detail=2.,Distortion=.7).outputs[0]
        rib=n.math('MULTIPLY',n.math('SINE',n.math('MULTIPLY',n.math('ADD',sx[0],sx[1]),900.)),n('Attribute',{'attribute_name':'cuff'}).outputs['Fac'])
        hh=n.math('ADD',n.math('MULTIPLY',fz,.35),n.math('MULTIPLY',rib,.8));bb=n('Bump',Strength=.6,Distance=.035,Height=fold).outputs[0];bb=n('Bump',Strength=.55,Distance=.0016,Height=hh,Normal=bb).outputs[0]
        cl=n.mix(hexc(sweater[0]),hexc(sweater[1]),n.ramp(fz,.35,.65));cl=n.mix(cl,hexc('#f3e4c4'),n.math('MULTIPLY',n.ramp(sx[2],.268,.270),n.math('SUBTRACT',1.,n.ramp(sx[2],.310,.312))))
        b.knit=n.done(n('BsdfPrincipled',Base_Color=cl,Roughness=.9,Sheen_Weight=.5,Sheen_Roughness=.4,Sheen_Tint=(1,.85,.6,1),Specular_IOR_Level=.2,Normal=bb))
        b.sw=Part('sweater',sf,None,b.knit,2);m=b.sw.o.data
        a=m.attributes.new('rest','FLOAT_VECTOR','POINT');a.data.foreach_set('vector',V[b.sw.ids].astype(np.float32).ravel());a=m.attributes.new('cuff','FLOAT','POINT');a.data.foreach_set('value',(isarm&(S_>.85))[b.sw.ids].astype(np.float32))
        so=b.sw.o.modifiers.new('t','SOLIDIFY');so.thickness=.005;so.offset=-1;b.sw.o.modifiers.move(1,0)
        # collar
        bl=np.array([i for i in bd if not isarm[i] and V[i,2]>nz_-.2 and abs(V[i,0])<.13]);cen=W[bl].mean(0);an=np.arctan2(W[bl][:,1]-cen[1],W[bl][:,0]-cen[0]);od=np.argsort(an);A=an[od];B=W[bl][od];A=np.r_[A-2*np.pi,A,A+2*np.pi];B=np.r_[B,B,B]
        th=np.linspace(-np.pi,np.pi,240,endpoint=False);ring=np.stack([np.interp(th,A,B[:,k]) for k in range(3)],1);F=np.fft.rfft(ring,axis=0);F[4:]=0;ring=np.fft.irfft(F,240,axis=0);rad=nrm((ring-ring.mean(0))*np.array([1,1,0]));cv=[];cf=[];M=14
        for i in range(240):
            for j in range(M):
                a=j/M*2*np.pi;cv.append(ring[i]+rad[i]*(.002+.008*np.cos(a)-.006*np.sin(a))+np.array([0,0,.006+.017*np.sin(a)]));cf.append((i*M+j,((i+1)%240)*M+j,((i+1)%240)*M+(j+1)%M,i*M+(j+1)%M))
        b.colX=np.array(cv);bw=ch.W.copy();arm=[k for s in'LR' for k in ch.sub('upperarm01.'+s)];bw[:,arm]=0;bw/=np.maximum(bw.sum(1,keepdims=True),1e-9);d,i=cKDTree(W[bl]).query(b.colX,k=8);w=1/(d+.004);w/=w.sum(1,keepdims=True);b.colW=(bw[bl][i]*w[...,None]).sum(1);b.col=mkmesh('collar',cv,cf,None,b.knit);b.col.data.attributes.new('rest','FLOAT_VECTOR','POINT').data.foreach_set('vector',(b.colX+np.array([0,0,.5])).astype(np.float32).ravel());b.col.data.attributes.new('cuff','FLOAT','POINT').data.foreach_set('value',np.ones(len(cv),np.float32))
        # ---- skin mesh: everything not deep under cloth
        hide=wear&((isarm&(S_<.90))|(~isarm&(rn>1.5)))&~np.isin(np.arange(len(V)),list(bd));hide|=(~isarm)&(V[:,2]<nz_-.2)
        kf=[f for f in body if not any(hide[c[0]] for c in f)]
        b.skin=Part('skin',[[c[0] for c in f] for f in kf],[ch.VT[c[1]] for f in kf for c in f],b.skinm,2)
        # ---- mouth
        n=N('teeth');b.t=[Part(k,[[c[0] for c in f] for f in G['helper-'+k]],None,None,2) for k in('upper-teeth','lower-teeth','tongue')]
        tm=n.done(n('BsdfPrincipled',Base_Color=(.86,.83,.76,1),Roughness=.25,Subsurface_Weight=.3,Subsurface_Scale=.004));n=N('tongue');gm=n.done(n('BsdfPrincipled',Base_Color=hexc('#d0605a'),Roughness=.35,Subsurface_Weight=.4,Subsurface_Scale=.008))
        for p,m in zip(b.t,(tm,tm,gm)):p.o.data.materials.append(m)
        # ---- eyes
        m=768;y2,x2=np.mgrid[0:m,0:m];X_=(x2/(m-1)-.5)*2;Y_=(y2/(m-1)-.5)*2;rr=np.hypot(X_,Y_);an=np.arctan2(Y_,X_);IR=.60;q=rr/IR;r=np.random.default_rng(9);f=sum(np.sin(an*k_+r.uniform(0,6))*.5/(1+i*.4) for i,k_ in enumerate((23,37,61,90)))
        ir=np.array([.34,.17,.075])+(np.array([.72,.42,.18])-np.array([.34,.17,.075]))*np.clip(.35+.45*ss(-.2,.9,Y_/IR)+.16*f*(q>.4),0,1)[...,None]
        ir*=(1-.8*ss(.80,1.,q))[...,None];ir*=(.05+.95*ss(.42,.48,q))[...,None];sc=np.array([.95,.93,.90])*np.ones((m,m,3));eye=sc+(ir-sc)*ss(1.04,.97,q)[...,None]
        n=N('eye');mp=n('Mapping',Vector=n('TexCoord').outputs['Object'],Location=(.5,.5,0),Scale=(.5,.5,.5)).outputs[0];t=n('TexImage',{'image':npimg('iris',eye),'extension':'EXTEND'},Vector=mp).outputs[0];em=n.done(n('BsdfPrincipled',Base_Color=t,Roughness=.35,Coat_Weight=1.,Coat_Roughness=.02,Coat_IOR=1.6,Subsurface_Weight=.15,Subsurface_Scale=.003))
        n=N('glint');gl=n.done(n('Emission',Color=(1,.97,.9,1),Strength=2.2));b.eyes=[];b.gl=[]
        for i in(0,1):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=32,radius=1);o=bpy.context.object;o.data.materials.append(em);bpy.ops.object.shade_smooth();b.eyes.append(o)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=10,radius=1);o=bpy.context.object;o.data.materials.append(gl);bpy.ops.object.shade_smooth();b.gl.append(o)
        b.glint=gl
        # ---- hair: evaluate smooth scalp
        skin0=Part('tmp',bf,[ch.VT[c[1]] for f in body for c in f],None,2);dg=bpy.context.evaluated_depsgraph_get();ev=skin0.o.evaluated_get(dg).to_mesh();ev.calc_loop_triangles();gv=lambda a,k,n_,t=np.float32:(lambda z:(a.foreach_get(k,z),z)[1])(np.empty(n_,t))
        P=gv(ev.vertices,'co',len(ev.vertices)*3).reshape(-1,3).astype(float);NV=gv(ev.vertices,'normal',len(ev.vertices)*3).reshape(-1,3).astype(float);tl=gv(ev.loop_triangles,'loops',len(ev.loop_triangles)*3,np.int32).reshape(-1,3);tv=gv(ev.loop_triangles,'vertices',len(tl)*3,np.int32).reshape(-1,3);UV=gv(ev.uv_layers['UV'].data,'uv',len(ev.loops)*2).reshape(-1,2).astype(float)
        bpy.data.objects.remove(skin0.o);hz=HD[ID['head']][2];tu=UV[tl].mean(1);tri=np.where((P[tv].mean(1)[:,2]>hz-.06)&(tu[:,0]>.63)&(np.abs(tu[:,1]-.485)<.345))[0];area=np.linalg.norm(np.cross(P[tv[tri,1]]-P[tv[tri,0]],P[tv[tri,2]]-P[tv[tri,0]]),axis=1)
        def roots(m,mask,seed,pw=1.):
            r=np.random.default_rng(seed);t=tri[r.choice(len(tri),m,p=area/area.sum())];a=np.sqrt(r.random((m,1)));c=r.random((m,1));w=np.hstack([1-a,a*(1-c),a*c]);u=(UV[tl[t]]*w[...,None]).sum(1);k=sample(mask,u)**pw>r.random(m)
            return (P[tv[t]]*w[...,None]).sum(1)[k],nrm((NV[tv[t]]*w[...,None]).sum(1))[k],u[k]
        sel=P[:,2]>hz-.05;PS=P[sel];NS=NV[sel];tree=cKDTree(PS)
        def push(p,off):d,i=tree.query(p);s=((p-PS[i])*NS[i]).sum(-1);return p+NS[i]*np.maximum(0,off-s)[:,None]
        ez=ch.eyC[0][2];top=P[sel][:,2].max();hc=np.array([0,HD[ID['head']][1]+.04,ez+.06]);U=(top-ez)/.115     # U ~ head scale vs. real head
        b.info=dict(ez=ez,top=top,U=U)
        def comb(p):
            q=(p-hc)/U;d=np.stack([.45+q[:,0]*3,np.full(len(p),-.35),np.full(len(p),.35)],1);side=ss(.05,.072,np.abs(q[:,0]));back=ss(.02,.075,q[:,1])
            ds=np.stack([np.sign(q[:,0])*.15,np.full(len(p),.35),np.full(len(p),-1.)],1);db=np.stack([q[:,0]*2,np.full(len(p),.3),np.full(len(p),-1.)],1);d=d*(1-side)[:,None]+ds*side[:,None];return nrm(d*(1-back)[:,None]+db*back[:,None])
        p,nm,u=roots(int(110000*hair),scalp,21,1.3);z=(p[:,2]-ez)/U;x=np.abs(p[:,0])/U;el=ss(.035,.09,z)*(1-.55*ss(.042,.068,x));L=U*(.010+.060*el**1.2)*rs.uniform(.7,1.12,len(p));lift=.5+.75*el;K=10
        # clumps: guides grown first, strands follow
        def grow(p,nm,L,lift,seed,wild):
            r=np.random.default_rng(seed);pts=[p-nm*.001];d=nrm(nm*lift[:,None]+comb(p)*.6+r.normal(size=p.shape)*wild);q=p.copy();jit=r.normal(size=p.shape)*wild*.7
            for k in range(1,K):
                t=k/(K-1);_,i=tree.query(q);nn=NS[i];c=comb(q);c=nrm(c-nn*(c*nn).sum(1,keepdims=True)*.85);d=nrm(d*.62+(c+nn*(lift*(.55-1.1*t))[:,None]+jit+np.array([0,0,-.22*t]))*.38);q=push(q+d*(L/(K-1))[:,None],.002+.006*t);pts.append(q.copy())
            return np.stack(pts,1)
        ng=520;gi=np.random.default_rng(4).choice(len(p),ng,replace=False);Hg=grow(p[gi],nm[gi],L[gi]*1.12,lift[gi],5,.34);dd,ii=cKDTree(p[gi]).query(p,k=2);ii=np.where(rs.random(len(p))<.85,ii[:,0],ii[:,1]);t=np.linspace(0,1,K)[None,:,None];off=(p-p[gi][ii])[:,None,:]
        H=Hg[ii]*1.;H=p[:,None]+(H-H[:,:1])*(L/(L[gi][ii]*1.12))[:,None,None]-off*(t**1.15)*rs.uniform(.62,.93,len(p))[:,None,None];H+=rs.normal(size=(len(p),1,3))*.0011*t;H[:,0]=p-nm*.001;q=H[:,1:];H[:,1:]=push(q.reshape(-1,3),.0015).reshape(q.shape)
        b.H=H;b.hair=strands('hair',len(H),K,.00026/np.sqrt(hair),.00006,hairmat('hair',.86,.55,.33))
        # ---- brows bound to the cage
        cage=np.array([f for f in bf if V[f].mean(0)[2]>hz-.05]);cc=V[cage].mean(1);b.cage=cage
        BRX=[368,361,357,357,366];br=np.zeros((2048,2048))
        for sg in(1,-1):d=sg*(cy-705);mid=np.interp(d,[22,50,90,125,160],BRX);hw=np.interp(d,[20,34,60,100,130,164],[6,10,10.5,9,6,2.2]);br=np.maximum(br,ss(hw+2.5,hw-3.5,np.abs(cx-mid))*ss(22,36,d)*ss(168,150,d))
        p,nm,u=roots(260000,br,51,1.);cu=u[:,0]*2047-1300;cd=np.abs((1-u[:,1])*2047-350-705);sg=np.sign(p[:,0]);kk=ss(28,60,cd);vert=np.clip((cu-np.interp(cd,[22,50,90,125,160],BRX))/14,-1,1);dz=(1-kk)*.9+kk*(.25+.4*vert)-.35*ss(100,150,cd)
        d=nrm(np.stack([sg*(.35+.75*kk),.25*kk,dz],1)+rs.normal(size=p.shape)*.10);d=nrm(d-nm*(d*nm).sum(1,keepdims=True)*.95+nm*.22);l=(.0085*rs.uniform(.7,1.15,len(p)))[:,None]
        B=np.stack([p+nm*.0004+d*l*s-nm*l*.2*s*s for s in np.linspace(0,1,4)],1);_,fi=cKDTree(cc).query(p);b.bf=fi;b.bL=np.einsum('sij,skj->ski',b.frames(V)[1][fi].transpose(0,2,1),B-b.frames(V)[0][fi][:,None]);b.brow=strands('brow',len(B),4,.00020,.00007,hairmat('br',.92,.4,.4));b.nb=len(B)
        # ---- lashes
        b.LS=[]
        for si,s in enumerate('lr'):
            for k in'12':
                fs=G[f'helper-{s}-eyelashes-{k}'];zc=V[ch.used(f'helper-{s}-eyelashes-{k}')][:,2].mean()
                rd=[np.sort(np.linalg.norm(V[[a[0] for a in f]]-ch.eyC[si],axis=1))[:2].mean() for f in fs];md=np.median(rd)
                for f,rq in zip(fs,rd):
                    if rq>md*1.0005:continue
                    q=[a[0] for a in f];ds=np.linalg.norm(V[q]-ch.eyC[si],axis=1);e=[(i,(i+1)%4) for i in range(4)];bb_=min(e,key=lambda i:ds[i[0]]+ds[i[1]]);o=[(bb_[1]+1)%4,(bb_[1]+2)%4];up=zc>ch.eyC[si][2]
                    for _ in range(30 if up else 0):b.LS.append((q[bb_[0]],q[bb_[1]],q[o[1]],q[o[0]],rs.random(),rs.uniform(.4,.62) if up else rs.uniform(.25,.4),1 if up else -1))
        b.LS=np.array(b.LS);b.lash=strands('lash',len(b.LS),5,.00033,.00006,plainlash())
        b.allo=[b.skin.o,b.sw.o,b.col,b.hair,b.brow,b.lash]+b.eyes+b.gl+[p.o for p in b.t]
    def frames(b,Y):
        q=Y[b.cage];c=q.mean(1);x=nrm(q[:,1]+q[:,2]-q[:,0]-q[:,3]);n=nrm(np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1]));return c,np.stack([x,np.cross(n,x),n],2)
    def set(b,gaze=None,glint=1.,eyescale=1.,warp=None,**kw):
        w=warp or(lambda p:p);Y,info=ch.pose(**kw);S,_=ch.pose(X=b.W,**kw);kc={k:v for k,v in kw.items() if k!='hands'};cY,_=ch.pose(X=b.colX,Wx=b.colW,**kc)
        wY=w(Y);b.skin.set(wY);b.sw.set(w(S));setv(b.col,w(cY));[p.set(wY) for p in b.t]
        i=ID['head'];A,t=info['A'][i],info['t'][i];b.A,b.tr=A,t;b.w=w;h=b.H.reshape(-1,3)@A.T+t;setc(b.hair,w(h))
        c,F=b.frames(wY);setc(b.brow,(np.einsum('sij,skj->ski',F[b.bf],b.bL*kw.get('scl',{}).get('head',1.)+np.array([0,0,.0008]))+c[b.bf][:,None]).reshape(-1,3))
        L=b.LS;I=L[:,:4].astype(int);f=L[:,4:5];a=wY[I[:,0]]*(1-f)+wY[I[:,1]]*f;e=wY[I[:,2]]*(1-f)+wY[I[:,3]]*f;v=(e-a)*L[:,5:6];up=nrm(wY[1]*0+A[:,2]);s=np.linspace(0,1,5);setc(b.lash,np.concatenate([(a+v*k+up*(np.linalg.norm(v,axis=1)*L[:,6])[:,None]*.55*(k*k-.25*k))[:,None] for k in s],1).reshape(-1,3))
        for k in(0,1):
            c0=ch.eyC[k]@A.T+t;p=w(c0[None])[0];dx=[(w((c0+A[:,j]*ch.eR)[None])[0]-p) for j in range(3)];sc=float(np.mean([np.linalg.norm(q) for q in dx]))*eyescale*.985
            g=Vector(np.asarray(gaze,float)-p).normalized() if gaze is not None else Vector(-A[:,1]);q=g.to_track_quat('Z','Y');b.eyes[k].matrix_world=Matrix.Translation(Vector(p))@q.to_matrix().to_4x4()@Matrix.Scale(sc,4)
            hd=nrm(-A[:,1]+A[:,2]*.42-A[:,0]*.36);b.gl[k].matrix_world=Matrix.Translation(Vector(p+hd*sc*.985))@Vector(hd).to_track_quat('Z','Y').to_matrix().to_4x4()@Matrix.Diagonal((sc*.15*glint+1e-6,sc*.15*glint+1e-6,sc*.03*glint+1e-6,1))
        b.eyeP=[np.array(e.matrix_world.translation) for e in b.eyes];return info
def fresh():bpy.ops.wm.read_factory_settings(use_empty=True);return bpy.context.scene
def area(name,loc,tgt,size,power,colr,sy=None):
    l=bpy.data.lights.new(name,'AREA');l.size=size;l.energy=power;l.color=colr
    if sy:l.shape='RECTANGLE';l.size_y=sy
    o=link(bpy.data.objects.new(name,l));o.location=loc;o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler();o.visible_camera=False;return o
def cycles(sc,w,h,spp):
    rd=sc.render;rd.engine='CYCLES';rd.resolution_x=w;rd.resolution_y=h;rd.resolution_percentage=100;c=sc.cycles;c.device='CPU';c.samples=spp;c.use_adaptive_sampling=True;c.adaptive_threshold=.05;c.use_denoising=True;c.denoiser='OPENIMAGEDENOISE';c.max_bounces=3;c.diffuse_bounces=2;c.glossy_bounces=2;c.transmission_bounces=2;c.transparent_max_bounces=6;c.denoising_prefilter="FAST";c.denoising_quality="BALANCED";c.sample_clamp_indirect=3;c.sample_clamp_direct=8;c.caustics_reflective=c.caustics_refractive=False;c.blur_glossy=1.;rd.use_persistent_data=True
    sc.cycles_curves.shape='RIBBONS';sc.view_settings.view_transform='AgX';sc.view_settings.look='AgX - Punchy';rd.image_settings.file_format='PNG'
def cam(sc,loc,tgt,lens,roll=0.,fstop=None,focus=None):
    co=sc.camera
    if not co:ca=bpy.data.cameras.new('c');co=link(bpy.data.objects.new('c',ca));ca.sensor_fit='VERTICAL';ca.sensor_height=36;ca.clip_start=.01;sc.camera=co
    q=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y');co.matrix_world=Matrix.Translation(Vector(loc))@q.to_matrix().to_4x4()@Matrix.Rotation(roll,4,'Z');co.data.lens=lens;d=co.data.dof;d.use_dof=bool(fstop)
    if fstop:d.aperture_fstop=fstop;d.focus_distance=focus
def handM(s,f,b):
    f=nrm(np.asarray(f,float));b=np.asarray(b,float);b=nrm(b-f*(b@f));t=np.cross(f,b)*(1 if s=='L' else -1);return np.stack([t,f,b],1)
