"""Cosy Uzbek living room at dusk: everything is generated here."""
from rig import *
from PIL import ImageDraw,ImageFont,ImageFilter
from skimage.measure import marching_cubes
FL=-.12;TT=.17                                   # floor, table top
def box(name,c,s,mat,bev=.006,rot=0):
    x,y,z=[q/2 for q in s];v=[(a*x,b*y,c_*z) for a in(-1,1) for b in(-1,1) for c_ in(-1,1)];f=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    o=mkmesh(name,v,f,None,mat,0,False);o.location=c;o.rotation_euler[2]=rot
    if bev:m=o.modifiers.new('b','BEVEL');m.width=bev;m.segments=3
    return o
def lathe(name,prof,mat,n=56,loc=(0,0,0),uv=True):
    P=np.array(prof,float);k=len(P);v=[(r*np.cos(a),r*np.sin(a),z) for r,z in P for a in np.linspace(0,2*np.pi,n,endpoint=False)];f=[];U=[];L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];L/=L[-1]
    for i in range(k-1):
        for j in range(n):f.append((i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j));U+=[(j/n,L[i]),((j+1)/n,L[i]),((j+1)/n,L[i+1]),(j/n,L[i+1])]
    o=mkmesh(name,v,f,U,mat);o.location=loc;return o
def tube(name,P,r,mat,n=10):
    P=np.asarray(P,float);v,f=tubegeo(P,r,n);return mkmesh(name,v,f,None,mat)
def tubegeo(P,r,n=10):
    t=nrm(np.gradient(P,axis=0));u=np.zeros_like(P);a=np.array([0,0,1.]) if abs(t[0][2])<.9 else np.array([1.,0,0]);u[0]=nrm(a-t[0]*(a@t[0]))
    for i in range(1,len(P)):q=u[i-1]-t[i]*(u[i-1]@t[i]);u[i]=nrm(q)
    b=np.cross(t,u);r=np.broadcast_to(r,(len(P),));an=np.linspace(0,2*np.pi,n,endpoint=False);v=(P[:,None]+(u[:,None]*np.cos(an)[None,:,None]+b[:,None]*np.sin(an)[None,:,None])*r[:,None,None]).reshape(-1,3)
    f=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j) for i in range(len(P)-1) for j in range(n)];return v,f
def plain(name,c,rough=.5,**k):n=N(name);return n.done(n('BsdfPrincipled',Base_Color=hexc(c) if isinstance(c,str) else c,Roughness=rough,**k))
def imgmat(name,arr,rough=.8,bump=0,scale=300,**k):
    n=N(name);u=n('UVMap',{'uv_map':'UV'}).outputs[0];t=n('TexImage',{'image':npimg(name,arr)},Vector=u).outputs[0]
    if bump:k['Normal']=n('Bump',Strength=bump,Distance=.002,Height=n('TexNoise',Vector=u,Scale=scale,Detail=3.).outputs[0]).outputs[0]
    return n.done(n('BsdfPrincipled',Base_Color=t,Roughness=rough,**k))
class Glow:                                       # emissive material with a dimmer
    def __init__(s,name,col,st,tex=None):
        n=N(name);c=col
        if tex is not None:c=n('TexImage',{'image':npimg(name,tex)},Vector=n('UVMap',{'uv_map':'UV'}).outputs[0]).outputs[0]
        s.e=n('Emission',Color=c,Strength=st);s.st=st;s.m=n.done(s.e);s.m.cycles.emission_sampling="NONE"
    def dim(s,k):s.e.inputs['Strength'].default_value=s.st*k
sr=lambda h:np.array([int(h[i:i+2],16)/255 for i in(1,3,5)])
def ikat(w=1024,h=1024,cols=('#b3202c','#f0b13a','#1f6f63','#f4ead2','#20253f'),nx=3,ny=3,seed=1):
    r=np.random.default_rng(seed);y,x=np.mgrid[0:h,0:w].astype(float);X=x/w*nx;Y=y/h*ny
    j=np.repeat(r.normal(size=w//4+1),4)[:w];j2=np.repeat(gaussian_filter(r.normal(size=w//2+1),6)*4,2)[:w];Y=Y+(j*.022+j2*.03)[None,:]
    col=np.floor(X).astype(int);u=np.abs(X-col-.5)*2;v=np.abs(((Y+.5*(col%2))%1)-.5)*2;d=u*.95+v*1.05+.10*np.cos(v*9);C=[sr(c) for c in cols];o=np.ones((h,w,3))*C[0]
    for k,(e,c) in enumerate(((1.12,3),(1.02,4),(.95,1),(.70,0),(.55,3),(.46,2),(.22,1))):o=np.where((d+(r.random((h//2,w)).repeat(2,0)-.5)*.05<e)[...,None],C[c],o)
    st=(np.abs(u-1)<.05);o=np.where(st[...,None],C[2],o);return np.clip(o*(1+(r.random((h,w))-.5)*.10)[...,None],0,1)
def wood(name,a,b,axis=0,sc=1.):
    n=N(name);oc=n('TexCoord').outputs['Object'];s=[7.,7.,7.];s[axis]=.7;g=n('TexNoise',Vector=n('Mapping',Vector=oc,Scale=[q*sc for q in s]).outputs[0],Scale=5.,Detail=5.,Distortion=.8).outputs[0]
    return n.done(n('BsdfPrincipled',Base_Color=n.mix(hexc(a),hexc(b),n.ramp(g,.32,.68)),Roughness=n.ramp(g,.3,.7,.38,.55),Normal=n('Bump',Strength=.15,Distance=.002,Height=g).outputs[0]))
def paxta(w=1024,h=512,rows=1,cob='#173a8f'):
    y,x=np.mgrid[0:h,0:w].astype(float);o=np.ones((h,w,3))*sr(cob);wh=np.array([.96,.96,.95]);go=sr('#d8a742')
    nx=5
    for r_ in range(rows):
        cy0=h*(.5+r_)/rows;dx=((x/w*nx)%1-.5)*w/nx;dy=y-cy0;R=np.hypot(dx,dy);A=np.arctan2(dy,dx);Rm=h*.30/rows
        o=np.where((np.abs(R-Rm*1.18)<h*.012)[...,None],go,o);pet=Rm*(.55+.42*np.abs(np.cos(A*2.5)));o=np.where((R<pet)[...,None],wh,o);o=np.where(((R<pet)&(np.abs(np.sin(A*2.5))<.10)&(R>Rm*.25))[...,None],sr('#7ea4e0'),o);o=np.where((R<Rm*.18)[...,None],go,o)
    for f in(.05,.95):o=np.where((np.abs(y/h-f)<.018)[...,None],go,o)
    return o
def sky(lit,w=900,h=1100):
    y=np.linspace(0,1,h)[:,None];st=[(0,'#1c2a5e'),(.30,'#3d4a8c'),(.52,'#8a6aa0'),(.66,'#e08a78'),(.76,'#f9b46a'),(1,'#ffd590')];a=np.stack([np.interp(y,[s[0] for s in st],[sr(s[1])[k] for s in st]) for k in range(3)],-1)*np.ones((h,w,1));r=np.random.default_rng(4)
    cl=fbm(1100,5,3)[:h,:w];cl=np.repeat(cl[:,:225],4,1)[:,:w];cl=gaussian_filter(cl,(2,8));a=a+(ss(.52,.72,cl)*ss(.1,.4,y)*(1-ss(.7,.8,y)))[...,None]*np.array([.22,.08,.05])
    im=Image.fromarray((np.clip(a,0,1)*255).astype('u1'));d=ImageDraw.Draw(im)
    for _ in range(45):X,Y=r.integers(0,w),r.integers(0,int(h*.35));d.ellipse([X-1,Y-1,X+1,Y+1],fill=(230,225,245))
    d.ellipse([610,120,690,200],fill=(255,248,225));d.ellipse([588,108,668,188],fill=tuple(int(q*255) for q in a[150,600]))
    def dome(x,y,s,c):
        d.rectangle([x-s,y,x+s,h],fill=c);d.pieslice([x-s,y-1.25*s,x+s,y+1.0*s],180,360,fill=c);d.line([x,y-1.25*s,x,y-1.7*s],fill=c,width=4)
    dome(250,int(h*.70),70,(120,86,122));d.rectangle([385,int(h*.55),415,h],fill=(120,86,122));d.polygon([(380,int(h*.55)),(400,int(h*.50)),(420,int(h*.55))],fill=(120,86,122))
    x=-20
    while x<w:                                    # poplars and roofs
        W=int(r.integers(80,150));Y=int(h*r.uniform(.76,.83));d.rectangle([x,Y,x+W,h],fill=(62,46,84));d.polygon([(x-10,Y),(x+W/2,Y-34),(x+W+10,Y)],fill=(74,50,84))
        for k in range(int(W//34)):
            for m in range(2):
                X=x+12+k*34;yy_=Y+16+m*46
                if r.random()<.72:d.rectangle([X,yy_,X+16,yy_+22],fill=(255,206,110) if lit else (40,34,66))
        if r.random()<.55:t=x+W+4;d.ellipse([t-15,Y-120,t+15,Y+40],fill=(46,44,72))
        x+=W+int(r.integers(4,26))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(2.2)))/255.*(1. if lit else np.array([.42,.55,.95]))
def curtain(name,x0,x1,y,z0,z1,mat,nf=6,seed=0):
    r=np.random.default_rng(seed);nx,nz=90,24;v=[];f=[];U=[]
    for k in range(nz):
        t=k/(nz-1);pinch=1-.0*np.sin(np.pi*t)
        for i in range(nx):s=i/(nx-1);a=s*nf*2*np.pi+.5*np.sin(s*9+seed);v.append((x0+(x1-x0)*s*pinch,y+.030*np.sin(a)*(.6+.4*(1-t))+.008*np.sin(a*2+t*3),z0+(z1-z0)*t))
    for k in range(nz-1):
        for i in range(nx-1):f.append((k*nx+i,k*nx+i+1,(k+1)*nx+i+1,(k+1)*nx+i))
    return mkmesh(name,v,f,None,mat)
def leaf(L,W,bend,n=9):
    v=[];f=[]
    for i in range(n):
        t=i/(n-1);w=W*np.sin(np.pi*t**.75)**.9*(1 if i<n-1 else 0)+1e-4;c=np.array([0,L*t,L*bend*(t-t*t*1.6)])
        for s in(-1,-.5,0,.5,1):v.append(c+np.array([s*w,-.10*L*abs(s)*(t<.2),abs(s)*w*.35]))
    for i in range(n-1):
        for j in range(4):a=i*5+j;f.append((a,a+1,a+6,a+5))
    return np.array(v),f
def plant(loc,n,mat,pot,H=.5,Ls=.2,seed=0):
    r=np.random.default_rng(seed);V=[];F=[];k=0;S=[];SF=[];ks=0
    for i in range(n):
        a=i*2.4+r.uniform(-.3,.3);tl=r.uniform(.1,.75);R=np.array([np.cos(a),np.sin(a),0]);h=H*r.uniform(.45,1.);tip=R*tl*H*.75+np.array([0,0,h]);v,f=leaf(Ls*r.uniform(.8,1.2),Ls*.36,.5);el=.35-1.*tl;fd=nrm(R*np.cos(el)+np.array([0,0,np.sin(el)]));up=nrm(np.array([0,0,1.])-fd*fd[2]);M=np.stack([np.cross(fd,up),fd,up],1);v=v@M.T+tip;V.append(v);F+=[tuple(q+k for q in g) for g in f];k+=len(v)
        t=np.linspace(0,1,8)[:,None];v,f=tubegeo(np.array([0,0,0])*(1-t)**2+2*np.array([0,0,h*.8])*t*(1-t)+tip*t*t,.004,6);S.append(v);SF+=[tuple(q+ks for q in g) for g in f];ks+=len(v)
    o=mkmesh('leaves',np.vstack(V),F,None,mat,1);o.location=loc;o2=mkmesh('stems',np.vstack(S),SF,None,mat);o2.location=loc
    lathe('pot',[(0,-.20),(.075,-.20),(.095,-.02),(.103,0),(.09,0),(.085,-.02),(0,-.02)],pot,40,loc);return o,o2
def rounded(name,sx,sy,sz,mat,loc,rot=(0,0,0),e=4,img=False,uvs=1.):      # soft cushion / folded quilt (superellipsoid)
    n,m=28,56;v=[];f=[];U=[];sg=lambda a,p:np.sign(a)*np.abs(a)**p;p=2/e
    for i in range(n):
        ph=-np.pi/2+np.pi*i/(n-1)
        for j in range(m):th=2*np.pi*j/m;v.append((sx*sg(np.cos(ph),.8)*sg(np.cos(th),p),sy*sg(np.cos(ph),.8)*sg(np.sin(th),p),sz*sg(np.sin(ph),.75)))
    v=np.array(v)
    for i in range(n-1):
        for j in range(m):q=(i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j);f.append(q);U+=[((v[k][0]/sx*.5+.5)*uvs,((v[k][1]/sy+v[k][2]/sz)*.25+.5)*uvs) for k in q]
    o=mkmesh(name,v,f,U,mat);o.location=loc;o.rotation_euler=rot;return o
def screen(kind,k=0.):
    im=Image.new('RGB',(720,1480),(12,13,20));d=ImageDraw.Draw(im);F=lambda s,b='Bold':ImageFont.truetype(f'/usr/share/fonts/opentype/inter/Inter-{b}.otf',s)
    if kind=='off':return np.zeros((1480,720,3))+.012
    c=(255,59,48) if kind=='low' else (52,211,100);g=np.asarray(im)/255.;yy_,xx_=np.mgrid[0:1480,0:720];g=g+np.exp(-(((xx_-360)/330)**2+((yy_-640)/420)**2))[...,None]*np.array(c)/255*(.30 if kind=='low' else .34);im=Image.fromarray((np.clip(g,0,1)*255).astype('u1'));d=ImageDraw.Draw(im)
    d.text((360,120),'21:47',font=F(64,'SemiBold'),fill=(235,235,240),anchor='mm');d.rounded_rectangle([130,470,570,690],50,outline=(240,240,245),width=16);d.rounded_rectangle([584,540,612,620],12,fill=(240,240,245))
    d.rounded_rectangle([158,498,158+(34 if kind=='low' else 34+int(60*k)),662],20,fill=c);d.text((360,860),'1%',font=F(250),fill=(250,250,252),anchor='mm')
    if kind=='chg':d.polygon([(385,505),(320,595),(362,595),(338,660),(408,565),(365,565)],fill=(250,250,252))
    d.text((360,1050),'Zaryad oldi!' if kind=='chg' else 'Quvvat tugayapti',font=F(62,'SemiBold'),fill=c,anchor='mm');d.rounded_rectangle([250,1430,470,1440],5,fill=(200,200,205));return np.asarray(im)/255.
class Phone:
    W,H,D=.078,.160,.0085
    def __init__(s):
        w,h,d=s.W/2,s.H/2,s.D/2;k=16;rr=.012;c=[];
        for q,(a,b) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
            for i in range(k):t=np.pi/2*(q+i/(k-1));c.append((a*(w-rr)+rr*np.cos(t),b*(h-rr)+rr*np.sin(t)))
        c=np.array(c);m=len(c);V_=[];F=[]
        for z,s_ in((-d,.965),(-d+.0016,1),(d-.0016,1),(d,.965)):V_+=[(x*s_,y*s_,z) for x,y in c]
        for i in range(3):
            for j in range(m):F.append((i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j))
        F+=[tuple(range(m))[::-1],tuple(range(3*m,4*m))];s.b=mkmesh('phone',V_,F,None,plain('phoneb','#2b3f63',.3,Metallic=.5,Coat_Weight=.6),0,False)
        sc=np.array([(x*.93,y*.965,d+.0002) for x,y in c]);s.s=mkmesh('scr',sc,[tuple(range(m))],[(x/(s.W*.93)+.5,y/(s.H*.965)+.5) for x,y,_ in sc],None,0,False);s.s.parent=s.b;s.imgs={}
        n=N('screen');s.tx=n('TexImage',{},Vector=n('UVMap',{'uv_map':'UV'}).outputs[0]);em=n('Emission',Color=s.tx.outputs[0],Strength=2.2);gl=n('BsdfGlossy',Color=(.05,.05,.05,1),Roughness=.08);ad=n('AddShader',i0=em.outputs[0],i1=gl.outputs[0]);s.em=em;s.s.data.materials.append(n.done(ad))
        for k_ in('low','chg','off'):s.imgs[k_]=npimg('s_'+k_,screen(k_))
        cm=plain('camb','#1a2233',.25,Coat_Weight=1.)
        for i,(x,y) in enumerate(((-.02,.06),(-.02,.038))):o=lathe(f'cam{i}',[(0,-.0018),(.0085,-.0018),(.009,0),(.009,.002)],cm,28,(x,y,-d));o.parent=s.b
        s.mode('low')
    def mode(s,k,br=1.):s.tx.image=s.imgs[k];s.em.inputs['Strength'].default_value=2.2*br
    def place(s,p,M):q=np.eye(4);q[:3,:3]=M;q[:3,3]=p;s.b.matrix_world=Matrix(q.tolist())
class Plug:                                      # USB-C connector + soft cable
    def __init__(s,n=60):
        wm=plain('plugw','#f4f1ea',.35,Coat_Weight=.3);mt=plain('plugm','#c9ccd2',.25,Metallic=1.);s.o=rounded('plug',.0062,.0125,.0042,wm,(0,0,0),e=5);t=rounded('tip',.0040,.0075,.0014,mt,(0,.0175,0),e=5);t.parent=s.o;nk_=lathe('nk',[(0,-.024),(.0022,-.024),(.0032,-.010),(0,-.008)],wm,16);nk_.rotation_euler=(-np.pi/2,0,0);nk_.location=(0,-.022,0);nk_.parent=s.o;nk_.rotation_euler=(-np.pi/2,0,0);s.n=n;v,f=tubegeo(np.stack([np.linspace(0,1,n),np.zeros(n),np.zeros(n)],1),.0021,8);s.c=mkmesh('cable',v,f,None,wm)
    def place(s,p,M,sc=1.):q=np.eye(4);q[:3,:3]=np.asarray(M)*sc;q[:3,3]=p;s.o.matrix_world=Matrix(q.tolist())
    def cable(s,P,r=.0021):P=np.asarray(P);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];t=np.linspace(0,d[-1],s.n);setv(s.c,tubegeo(np.stack([np.interp(t,d,P[:,k]) for k in range(3)],1),r,8)[0])
class Cat:
    def __init__(s,loc,rot=0.,fur=1.):
        g=np.mgrid[-.30:.30:76j,-.24:.24:62j,-.02:.40:56j];x,y,z=g;E=lambda c,r:(np.sqrt(((x-c[0])/r[0])**2+((y-c[1])/r[1])**2+((z-c[2])/r[2])**2)-1)*min(r)
        def sm(a,b,k=.035):h=np.clip(.5+.5*(b-a)/k,0,1);return b*(1-h)+a*h-k*h*(1-h)
        d=E((.04,0,.095),(.19,.125,.105));d=sm(d,E((-.10,0,.11),(.10,.10,.10)));d=sm(d,E((-.185,0,.235),(.088,.092,.078)),.03);d=sm(d,E((-.255,0,.212),(.032,.040,.028)),.02)
        for q in(-1,1):d=sm(d,E((-.21,q*.055,.02),(.06,.032,.026)),.015);a=np.maximum(np.abs(x+.180)*1.7+ (z-.285)*.35,np.abs(y-q*.052)*1.25+(z-.285)*.62)-.030;d=sm(d,np.maximum(a,.27-z),.010)
        v,f,_,_=marching_cubes(d,0.);v=v*np.array([.60/75,.48/61,.42/55])+np.array([-.30,-.24,-.02]);f=f[:,::-1];r=np.random.default_rng(3);a=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]);ar=np.linalg.norm(a,axis=1);fn=nrm(a)
        if (fn*(v[f].mean(1)-np.array([0,0,.12]))).sum()<0:f=f[:,::-1];fn=-fn
        n=N('catskin');s.b=mkmesh('cat',v,f,None,n.done(n('BsdfPrincipled',Base_Color=hexc('#c07a3a'),Roughness=.9)));m=int(42000*fur);t=r.choice(len(f),m,p=ar/ar.sum());w=r.dirichlet((1,1,1),m);p=(v[f[t]]*w[...,None]).sum(1);nn=fn[t];hd=ss(-.10,-.15,p[:,0])*ss(.15,.19,p[:,2]);fl=np.stack([.8*(1-hd)+.25*hd,0*p[:,0]+np.sign(p[:,1])*.35*hd,-.45+0*hd],1);d_=nrm(nn*.62+fl*.7+r.normal(size=p.shape)*.18);L=(.020*(1-.55*hd)*r.uniform(.6,1.2,m)*(1-.6*ss(.29,.31,p[:,2])))[:,None]
        H=np.stack([p-nn*.001+d_*L*k+np.array([0,0,-.25])*L*k*k for k in(0,.4,.75,1)],1);str_=np.where(hd>.5,np.sin(p[:,1]*150)*ss(.24,.27,p[:,2]),np.sin(p[:,0]*75+np.abs(p[:,1])*12+1.2*np.sin(p[:,2]*30)));wh=np.maximum(ss(.06,.03,p[:,2]),ss(-.215,-.245,p[:,0]));wh=np.maximum(wh,ss(.13,.08,p[:,2])*ss(-.10,-.16,p[:,0]))
        C=(np.array(hexc('#d98a45')[:3])+(np.array(hexc('#8a4218')[:3])-np.array(hexc('#d98a45')[:3]))*(ss(.35,.75,str_))[:,None]);C=C*(1-wh[:,None])+np.array([.85,.80,.72])*wh[:,None]
        n=N('fur');at=n('Attribute',{'attribute_name':'col'}).outputs['Color'];bs=n('BsdfHairPrincipled',{'model':'CHIANG','parametrization':'COLOR'},Color=at,Roughness=.45,Radial_Roughness=.5);s.f=strands('fur',m,4,.00055/np.sqrt(fur),.00012,n.done(bs));setc(s.f,H);aa=s.f.data.attributes.new('col','FLOAT_COLOR','CURVE');aa.data.foreach_set('color',np.c_[C,np.ones(m)].astype(np.float32).ravel())
        s.f.parent=s.b;s.b.location=loc;s.b.rotation_euler[2]=rot;s.eg=Glow('catg',(.75,1.,.35,1),3.);s.em=plain('cate','#c9d24a',.2,Coat_Weight=1.);pm=plain('catp','#0a0a0a',.1,Coat_Weight=1.);nm=plain('catn','#d5706c',.4);s.eyes=[]
        for q in(-1,1):
            o=rounded('ce',.0165,.0165,.0165,s.em,(-.256,q*.036,.250),e=2);o.parent=s.b;s.eyes.append(o);o=rounded('cp',.004,.0055,.0115,pm,(-.2712,q*.039,.251),e=2);o.parent=s.b;s.eyes.append(o)
        o=rounded('cn',.006,.008,.005,nm,(-.287,0,.226),e=2);o.parent=s.b
        T=ch.catmull([(.20,.05,.06),(.25,-.02,.04),(.20,-.11,.035),(.05,-.15,.035),(-.08,-.145,.03)],16);o=tube('tail',T,np.r_[np.linspace(.028,.026,len(T)-6),.024,.021,.017,.012,.006,.001],plain('tailm','#c57a3c',.95,Sheen_Weight=.6),12);o.parent=s.b
        s.lid=1.
    def dark(s,k,blink=0.):
        for i,o in enumerate(s.eyes):o.scale=(1,1,max(1-blink,.06))
        for i in(0,2):s.eyes[i].data.materials[0]=s.eg.m if k>0 else s.em
        s.eg.dim(k)
class Room:
    def __init__(R,cat=True,fur=1.):
        R.hide_in={};wl=wood('oak','#b9793f','#8e5427',0);wv=wood('oakv','#a96a35','#7d4822',2);dk=wood('dk','#6e3b1e','#4e2712',0)
        n=N('wall');oc=n('TexCoord').outputs['Object'];q=n('TexNoise',Vector=oc,Scale=3.,Detail=5.).outputs[0];q2=n('TexNoise',Vector=oc,Scale=60.,Detail=4.).outputs[0];wm=n.done(n('BsdfPrincipled',Base_Color=n.mix(hexc('#e8c9a0'),hexc('#d9b184'),n.ramp(q,.3,.7)),Roughness=.92,Normal=n('Bump',Strength=.25,Distance=.004,Height=q2).outputs[0]))
        Y=1.5;x0,x1,z0,z1=-.98,.10,.42,1.62;top=2.35
        for i,(c,s_) in enumerate((((-1.9,Y+.06,1.1),(1.84,.12,2.6)),((1.35,Y+.06,1.1),(2.5,.12,2.6)),(((x0+x1)/2,Y+.06,(FL+z0)/2),(x1-x0,.12,z0-FL)),(((x0+x1)/2,Y+.06,(z1+top)/2),(x1-x0,.12,top-z1)))):box(f'w{i}',c,s_,wm,0)
        box('wl',(-2.2,-.6,1.1),(.1,4.4,2.6),wm,0);box('wr',(2.0,-.6,1.1),(.1,4.4,2.6),wm,0);box('ce',(0,-.6,top+.03),(4.4,4.4,.06),wood('ceil','#c98f55','#a86f3b',0),0)
        for x in np.linspace(-1.6,1.6,6):box('bm',(x,-.6,top-.05),(.10,4.4,.11),dk)
        n=N('floor');oc=n('TexCoord').outputs['Object'];bk=n('TexBrick',Vector=oc,Color1=hexc('#a8703c'),Color2=hexc('#8f5a2c'),Mortar=hexc('#4a2a14'),Scale=1.,Mortar_Size=.004,Brick_Width=1.1,Row_Height=.13);box('fl',(0,-.6,FL-.03),(4.4,4.6,.06),n.done(n('BsdfPrincipled',Base_Color=bk.outputs[0],Roughness=.42)),0)
        # rug
        ik=ikat(cols=('#9c1f2b','#e9a93a','#1d5f5a','#f1e4c8','#27264a'),nx=4,ny=4,seed=5);rug=mkmesh('rug',[(-1.5,-2.5,FL+.008),(1.5,-2.5,FL+.008),(1.5,.9,FL+.008),(-1.5,.9,FL+.008)],[(0,1,2,3)],[(0,0),(1.3,0),(1.3,1.5),(0,1.5)],imgmat('rugm',ik,.95,.5,500,Sheen_Weight=.3))
        # window, sky, curtains, garland
        fr=[((x0+x1)/2,z0,x1-x0+.12,.07),((x0+x1)/2,z1,x1-x0+.12,.07),(x0,(z0+z1)/2,.07,z1-z0),(x1,(z0+z1)/2,.07,z1-z0),((x0+x1)/2,(z0+z1)/2,.05,z1-z0),((x0+x1)/2,z0+.80*(z1-z0),x1-x0,.035)]
        wt=wood('winw','#c78a4e','#a4682f',2)
        for i,(a,b,c,d) in enumerate(fr):box(f'f{i}',(a,Y-.005,b),(c,.07,d),wt,.008)
        box('sill',((x0+x1)/2,Y-.09,z0-.04),(x1-x0+.26,.22,.035),wt,.01)
        R.sky=[Glow('skyL',None,1.15,sky(True)),Glow('skyD',None,1.15,sky(False))];cx_=(x0+x1)/2;R.skyo=[]
        for i,g in enumerate(R.sky):R.skyo.append(mkmesh(f'sky{i}',[(cx_-1.05,2.3,-.05),(cx_+1.05,2.3,-.05),(cx_+1.05,2.3,2.4),(cx_-1.05,2.3,2.4)],[(0,1,2,3)],[(0,0),(1,0),(1,1),(0,1)],g.m,0,False))
        n=N('curt');df=n('BsdfDiffuse',Color=hexc('#f0d9b0'));tl=n('BsdfTranslucent',Color=hexc('#f6d8a4'));cm=n.done(n('MixShader',i0=.35,i1=df.outputs[0],i2=tl.outputs[0]))
        curtain('c1',x0-.26,x0+.13,Y-.13,FL+.05,1.80,cm,5,1);curtain('c2',x1-.10,x1+.22,Y-.13,FL+.05,1.80,cm,5,2);tube('rod',[(x0-.34,Y-.13,1.83),(0,Y-.13,1.83),(x1+.30,Y-.13,1.83)],.012,dk)
        R.bulb=[];gp=[]
        for k in range(3):
            a,b=x0+.02+k*(x1-x0-.04)/3,x0+.02+(k+1)*(x1-x0-.04)/3
            for t in np.linspace(0,1,8,endpoint=False):gp.append((a+(b-a)*t,Y-.175,z1+.10-.20*4*t*(1-t)*.6))
        gp=np.array(gp);tube('gwire',gp,.0018,plain('gw','#2c3a2c',.6),6);R.gar=[Glow(f'gar{i}',hexc(c),7.) for i,c in enumerate(('#ffb347','#ff7a4a','#ffd97a'))]
        for i,p in enumerate(gp):rounded(f'g{i}',.0105,.0105,.015,R.gar[i%3].m,(p[0],p[1],p[2]-.018),e=2)
        # shelf with books, plates and a LED strip
        sx=.98;R.led=Glow('led',hexc('#ffb765'),9.);r=np.random.default_rng(8);pc=['#8c2f2b','#d79a3c','#27545a','#e9d9b6','#5c7a4a','#3c3f6b','#b85c38','#c9b48a'];bm=[plain(f'bk{i}',c,.6) for i,c in enumerate(pc)]
        px=imgmat('plate',paxta(1024,512),.18,Coat_Weight=.6)
        for z in(1.02,1.42):
            box('sh',(sx,Y-.12,z),(1.10,.24,.032),wl);box('ledb',(sx,Y-.225,z-.022),(1.06,.008,.006),R.led.m,0)
        x=sx-.52
        for z,xe in((1.036,sx+.10),(1.436,sx+.5)):
            x=sx-(.52 if z<1.2 else .10)
            while x<xe:w=r.uniform(.02,.042);h=r.uniform(.17,.26);box('bk',(x+w/2,Y-.115,z+h/2),(w*.95,r.uniform(.14,.17),h),bm[r.integers(8)],.003);x+=w
        def plate(loc,rad,tilt):o=lathe('pl',[(0,0),(rad*.55,0),(rad*.8,.018),(rad,.030),(rad*1.01,.034),(rad*.97,.034),(rad*.78,.022),(rad*.55,.008),(0,.008)],px,64,loc);o.rotation_euler=(tilt,0,0);return o
        plate((sx+.33,Y-.07,1.036+.125),.125,1.35);plate((sx-.35,Y-.07,1.436+.14),.14,1.35)
        G_=plain('leaf','#3f7d3a',.45,Subsurface_Weight=.0,Sheen_Weight=.2);pot=plain('pot','#b5623a',.7);plant((sx-.36,Y-.12,1.036+.20),0 or 1,G_,pot,.05,.02,9) if 0 else None
        plant((-1.02,1.02,FL+.20),22,G_,pot,.72,.24,2);plant((x0+.24,Y-.11,z0+.105),12,G_,plain('pot2','#e8dcc4',.5),.20,.10,6).__class__
        # chest with stacked quilts (juk) and the cat on top
        box('chest',(.86,1.16,FL+.17),(.95,.52,.34),dk,.012);br=plain('brass','#d6a243',.3,Metallic=1.)
        for x in(.55,.86,1.17):box('br',(x,.895,FL+.17),(.05,.006,.34),br,.002)
        z=FL+.34;pal=[('#b3202c','#f0b13a','#1f6f63','#f4ead2','#20253f'),('#1f6f63','#f4ead2','#b3202c','#f0b13a','#20253f'),('#e0a22e','#b3202c','#f4ead2','#1f6f63','#3a1f4a'),('#26437f','#f4ead2','#e0a22e','#b3202c','#1a1a30')]
        for i in range(5):o=rounded(f'qu{i}',.44,.245,.042,imgmat(f'q{i}',ikat(512,512,pal[i%4],3,2,20+i),.9,.4,200,Sheen_Weight=.4),(.86+r.uniform(-.015,.015),1.15,z+.036),(0,0,r.uniform(-.02,.02)),7,uvs=1.4);z+=.070
        R.ztop=z
        R.cat=Cat((.74,1.10,z+.012),.62,fur) if cat else None
        # pendant lamp
        L=np.array([0.02,-.52,1.52]);n=N('shade');sh=n.done(n('MixShader',i0=.55,i1=n('BsdfDiffuse',Color=hexc('#e9b56a')).outputs[0],i2=n('BsdfTranslucent',Color=hexc('#ffc777')).outputs[0]));lathe('shade',[(.05,.17),(.09,.165),(.17,.10),(.215,.02),(.22,0)],sh,56,L);tube('cord',[L+(0,0,.17),L+(0,0,.5),L+(0,0,.85)],.005,dk);R.bulbg=Glow('bulb',hexc('#ffcf8a'),26.);rounded('bulb',.035,.035,.045,R.bulbg.m,L+(0,0,.07),e=2)
        for i in range(24):a=i/24*2*np.pi;tube('rb',[L+np.array([np.cos(a)*q,np.sin(a)*q,h]) for q,h in((.092,.165),(.172,.10),(.217,.02))],.0025,dk,5)
        # table with quilt, tea set, bread, fruit
        qm=imgmat('tq',ikat(1024,1024,('#b3202c','#f0b13a','#1f6f63','#f4ead2','#20253f'),5,5,2),.9,.5,260,Sheen_Weight=.4);tx,ty=.60,.30;tc=np.array([0,-.64]);nn_=120;v=[];f=[];U=[]
        per=[];                                   # drape as rings of a rounded rectangle
        th=np.linspace(0,2*np.pi,160,endpoint=False);sg=lambda a,p:np.sign(a)*np.abs(a)**p
        prof=[(0,.0),(.5,0),(.9,0),(1,-.004),(1.03,-.02),(1.045,-.06),(1.07,-.14),(1.10,-.22),(1.13,-.27),(1.18,-.285)]
        for k,(q,dz) in enumerate(prof):
            fo=.020*min(1,max(0,(k-4)/4));ex=q*(1+0*fo)
            for a in th:w=1+fo*np.sin(a*22)+fo*.6*np.sin(a*9+1);v.append((tc[0]+(tx+ (ex-1)*.45 if ex>1 else tx*ex)*sg(np.cos(a),.28)*w,tc[1]+(ty+(ex-1)*.45 if ex>1 else ty*ex)*sg(np.sin(a),.28)*w,TT-.012+dz))
        m=160
        for i in range(len(prof)-1):
            for j in range(m):
                q=(i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j);f.append(q);U+=[(.5+v[k_][0]*.75,.5+(v[k_][1]-tc[1])*.75+(v[k_][2]-TT)*.75*np.sign(v[k_][1]-tc[1])) for k_ in q]
        mkmesh('quilt',v,f,U,qm);box('ttop',(0,-.64,TT-.004),(1.08,.50,.022),wood('tt','#c98a4c','#a5682f',0),.010)
        pm=imgmat('paxta',paxta(1024,512),.12,Coat_Weight=1.);pp_=np.array([-.30,-.60,TT+.007]);R.pot=pp_
        lathe('teapot',[(0,0),(.040,0),(.043,.006),(.060,.025),(.072,.055),(.070,.080),(.052,.103),(.035,.110),(.033,.113)],pm,64,pp_);lathe('lid',[(.034,.112),(.030,.120),(.015,.127),(.006,.130),(.009,.138),(.007,.145),(0,.147)],pm,40,pp_);tube('spout',ch.catmull([pp_+np.array(q) for q in((.060,-.01,.045),(.090,-.012,.058),(.105,-.015,.085),(.118,-.017,.108))],8),np.linspace(.017,.008,25),pm,14);tube('hand',ch.catmull([pp_+np.array(q) for q in((-.062,0,.088),(-.10,0,.090),(-.108,0,.060),(-.085,0,.030),(-.062,0,.030))],8),.0065,pm,12)
        lathe('piala',[(0,.004),(.020,.004),(.022,0),(.026,.004),(.040,.022),(.049,.050),(.047,.050),(.038,.024),(.022,.010),(0,.009)],pm,56,(.15,-.80,TT+.007));lathe('tea',[(0,.040),(.0445,.040)],plain('teaw','#a8641a',.05,Transmission_Weight=.3),40,(.15,-.80,TT+.007))
        n=N('non');u=n('UVMap',{'uv_map':'UV'}).outputs[0];vv=n('SeparateXYZ',Vector=u).outputs[1];no=n('TexNoise',Vector=n('TexCoord').outputs['Object'],Scale=22.,Detail=4.).outputs[0];nm_=n.done(n('BsdfPrincipled',Base_Color=n.mix(hexc('#f0cf8c'),hexc('#c07a2c'),n.ramp(n.math('ADD',vv,n.math('MULTIPLY',no,.35)),.45,.85)),Roughness=.45,Normal=n('Bump',Strength=.4,Distance=.006,Height=no).outputs[0]))
        for i,(x,y,z) in enumerate(((.36,-.62,0),(.375,-.605,.024))):lathe('non',[(0,.006),(.03,.006),(.045,.012),(.062,.030),(.085,.036),(.102,.026),(.108,.010),(.10,0)][::1],nm_,56,(x,y,TT+.008+z))
        ap=[plain('ap1','#b3231f',.3,Coat_Weight=.5),plain('ap2','#d98a1f',.35,Coat_Weight=.4)]
        lathe('bowl',[(0,.006),(.035,.006),(.038,0),(.07,.022),(.095,.055),(.092,.055),(.066,.026),(0,.014)],pm,56,(-.42,-.80,TT+.007))
        for i,(x,y,z) in enumerate(((-.035,.0,.052),(.035,.02,.054),(.0,-.04,.056),(.0,.012,.092))):rounded('ap',.034,.034,.031,ap[i%2],(-.42+x,-.80+y,TT+.007+z),e=2)
        # cushion behind the boy
        for i,(x,rz) in enumerate(((-.36,.25),(.38,-.2))):rounded(f'cu{i}',.21,.065,.19,imgmat(f'cum{i}',ikat(512,512,pal[1+2*i],2,2,40+i),.9,.4,200,Sheen_Weight=.4),(x,.36,.05),(-.22,0,rz),4)
        rounded('back',1.0,.16,.18,imgmat('bkm',ikat(512,512,pal[3],3,1,60),.9,.4,200,Sheen_Weight=.4),(0,.58,.02),(0,0,0),8,uvs=1.6)
        # foreground stool with extension block and charger
        R.st=[];SP=np.array([-.52,-1.98,.0]);R.stool=SP
        a=lathe('stool',[(0,.0),(.17,.0),(.185,-.012),(.185,-.035),(.17,-.045),(0,-.045)],wood('stw','#c98a4c','#a5682f',0),64,SP);R.st.append(a)
        for q in range(3):t=q*2.094+.5;R.st.append(tube('leg',[SP+np.array([np.cos(t)*.12,np.sin(t)*.12,-.04]),SP+np.array([np.cos(t)*.155,np.sin(t)*.155,FL])],.014,dk))
        wm_=plain('ext','#efe9dc',.4,Coat_Weight=.3);dkp=plain('hole','#2a2622',.6);R.st+=[box('ext',SP+(-.085,.04,.016),(.055,.17,.032),wm_,.006,.15),box('adp',SP+(-.085,.055,.055),(.036,.040,.046),wm_,.006,.15),box('ledx',SP+(-.075,-.03,.0325),(.012,.012,.003),Glow('exl',hexc('#ff5a3a'),5.).m,.001,.15)]
        for k in(-.045,-.005):R.st.append(lathe('ho',[(0,.0326),(.014,.0326)],dkp,24,SP+(-.085+.0*k,.02+k,0)))
        R.adp=SP+np.array([-.082,.033,.050])
        # lights
        R.lamps=[(area('pend',L+(0,0,-.02),L+(0,0,-1),.34,19,(1,.72,.40)),19.)]
        pl=bpy.data.lights.new('pp','POINT');pl.energy=11;pl.color=(1,.70,.38);pl.shadow_soft_size=.06;o=link(bpy.data.objects.new('pp',pl));o.location=L+(0,0,.03);R.lamps.append((o,11.))
        R.lamps.append((area('key',(-1.15,-2.1,1.55),(0,0,.6),.7,20,(1,.80,.56)),20.));R.lamps.append((area('ledl',(sx,Y-.26,.99),(sx,Y-.2,.3),1.0,3.2,(1,.66,.34),.05),3.2));R.lamps.append((area('wallw',(1.55,.2,1.7),(.6,1.4,.9),.5,6,(1,.68,.36)),6.));R.lamps.append((area('fill',(1.3,-2.2,.7),(0,0,.5),1.2,4.5,(1,.78,.62)),4.5))
        R.sun=area('dusk',(-.75,2.1,1.35),(0,-.3,.4),1.0,14,(1,.62,.50));R.moon=area('moon',(-1.0,2.05,1.75),(.05,-.35,.35),.7,0,(.42,.60,1.));R.mfill=area('mf',(-1.1,-1.9,1.2),(0,0,.6),1.2,0,(.35,.50,1.));R.rim=area('rimm',(1.2,.9,1.3),(0,0,.6),.5,0,(.4,.58,1.))
        w=bpy.data.worlds.new('w');bpy.context.scene.world=w;w.use_nodes=True;R.bgn=w.node_tree.nodes['Background'];R.bgn.inputs[0].default_value=(1,.75,.55,1);R.light(1.)
    def light(R,k,moon=None):
        """k: mains 0..1; the moon fades in as the mains die"""
        m=(1-k) if moon is None else moon
        for o,e in R.lamps:o.data.energy=e*k
        for g in R.gar+[R.led,R.bulbg]:g.dim(k)
        R.skyo[0].hide_render=k<.5;R.skyo[1].hide_render=k>=.5;R.sky[0].dim(1.);R.sky[1].dim(.62);R.sun.data.energy=14*k;R.moon.data.energy=60*m;R.mfill.data.energy=9.*m;R.rim.data.energy=12.*m
        R.bgn.inputs[0].default_value=(1*k+.25*(1-k),.72*k+.42*(1-k),.5*k+1.*(1-k),1);R.bgn.inputs[1].default_value=.10*k+.12*(1-k)
        if R.cat:R.cat.dark(0. if k>.5 else 1.)
    def stoolvis(R,v):
        for o in R.st:o.hide_render=not v
