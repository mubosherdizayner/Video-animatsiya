"""Stylised boy: MakeHuman CC0 base mesh + own cartoon warp, face-unit blending, rubber arms. numpy only."""
import json,os,numpy as np
MH=os.environ.get('MH','/home/user/makehumancommunity/makehuman/makehuman/data')
ss=lambda a,b,x:(lambda k:k*k*(3-2*k))(np.clip((x-a)/(b-a),0,1))
nrm=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def rotv(r):
    r=np.asarray(r,float);a=np.linalg.norm(r)
    if a<1e-9:return np.eye(3)
    k=r/a;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]);return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def logm(R):
    a=np.arccos(np.clip((np.trace(R)-1)/2,-1,1))
    return np.zeros(3) if a<1e-7 else a/(2*np.sin(a))*np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])
Z=lambda v:np.stack([v[...,0],-v[...,2],v[...,1]],-1)*.1
C=np.array([[1,0,0],[0,0,-1],[0,1,0]],float)        # MakeHuman axes -> z-up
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
    for l in open(f'{MH}/targets/{name}.target'):
        p=l.split()
        if len(p)==4 and p[0][0]!='#':V[int(p[0])]+=w*np.array(list(map(float,p[1:])))
def LR(n,w):T(n.replace('@','l'),w);T(n.replace('@','r'),w)
YG,CH=.62,.38
T('macrodetails/caucasian-male-young',YG*.6);T('macrodetails/asian-male-young',YG*.4);T('macrodetails/caucasian-male-child',CH*.6);T('macrodetails/asian-male-child',CH*.4)
T('macrodetails/universal-male-young-averagemuscle-averageweight',YG);T('macrodetails/universal-male-child-averagemuscle-averageweight',CH)
T('head/head-oval',.4);T('head/head-age-decr',.5);LR('cheek/@-cheek-volume-incr',.7)
T('nose/nose-scale-vert-decr',.35);T('nose/nose-scale-horiz-incr',.1);T('nose/nose-hump-decr',.5);T('nose/nose-point-up',.5)
T('mouth/mouth-scale-horiz-incr',.35);T('chin/chin-width-incr',.7);T('chin/chin-height-incr',.25);T('head/head-round',.35);T('chin/chin-prominent-incr',.2);T('neck/neck-scale-horiz-decr',.5);T('neck/neck-scale-depth-decr',.5)
LR('eyes/@-eye-height2-incr',.6);LR('eyes/@-eye-height1-incr',.45);LR('eyes/@-eye-bag-decr',.8);LR('eyes/@-eye-bag-in',.5)
TG={}
for k,n in dict(smile='mouth-corner-puller',closeL='eye-left-closure',closeR='eye-right-closure',sad='mouth-depression',wide='mouth-retraction',browUpL='eyebrows-left-up',browUpR='eyebrows-right-up',innerL='eyebrows-left-inner-up',innerR='eyebrows-right-inner-up',browDnL='eyebrows-left-down',browDnR='eyebrows-right-down',slitL='eye-left-slit',slitR='eye-right-slit',openL='eye-left-opened-up',openR='eye-right-opened-up').items():
    D=np.zeros_like(V);sv=V;V=D;T('expression/units/caucasian/'+n);V=sv;TG[k]=Z(D)
V=Z(V)
used=lambda n:np.unique([c[0] for f in G[n] for c in f])
SK=json.load(open(MH+'/rigs/default.mhskel'));BN=SK['bones'];JT=SK['joints']
J=lambda n:V[JT[n]].mean(0)
# ---- cartoon proportions
for n,sc,dy in(('helper-upper-teeth',.86,.0035),('helper-lower-teeth',.84,.0045),('helper-tongue',.88,.002)):i=used(n);c=V[i].mean(0);V[i]=c+(V[i]-c)*sc+np.array([0,dy,.0006 if 'upper' in n else -.0012])
for k in TG:TG[k][used('helper-upper-teeth')]=0
nk=J(BN['neck02']['head']);w=ss(nk[2]-.02,nk[2]+.09,V[:,2])*(np.abs(V[:,0])<.16);SH=1.42
V=V+((V-nk)*np.array([SH,SH,SH]) - (V-nk))*w[:,None]
eyC=[(lambda e:(e.max(0)+e.min(0))/2)(V[used(f'helper-{s}-eye')]) for s in'lr'];eR=np.ptp(V[used('helper-l-eye')][:,0])/2
for c in eyC:
    d=np.linalg.norm((V-c)*np.array([1,.8,1]),axis=1);dm=np.where((V[:,0]-c[0])*np.sign(c[0])<0,d*1.3,d);S=1+.62*(1-ss(eR*1.2,eR*3.3,dm));side=ss(-.012,.004,np.sign(c[0])*V[:,0]);S=1+(S-1)*side
    c2=c+np.array([np.sign(c[0])*.0055,.0085,.0])*1.
    V=V+((c2+(V-c)*S[:,None])-V)*(ss(1.,1.12,S))[:,None]
    for k in TG:TG[k]=TG[k]*S[:,None]
for k in TG:TG[k]*=SH
_ad={}
for f in G['body']:
    q=[c[0] for c in f]
    for a,b_ in zip(q,q[1:]+q[:1]):_ad.setdefault(a,set()).add(b_);_ad.setdefault(b_,set()).add(a)
_m=(np.abs(V[:,0])<.024)&(V[:,2]>eyC[0][2]-.022)&(V[:,2]<eyC[0][2]+.06)&(V[:,1]<eyC[0][1]+.03);_k=[i for i in np.where(_m)[0] if i in _ad]
for _ in range(14):
    V2=V.copy()
    for i in _k:q=.55*(1-ss(.012,.024,abs(V[i,0])));V2[i]=V[i]*(1-q)+V[list(_ad[i])].mean(0)*q
    V=V2
_k=[]
for c in eyC:d=np.linalg.norm(V-c,axis=1);_k+=[(i,.6*ss(eR*1.75,eR*2.1,d[i])*(1-ss(eR*3.6,eR*4.4,d[i]))) for i in np.where((d>eR*1.75)&(d<eR*4.4)&(V[:,1]<c[1]+.03))[0] if i in _ad]
for _ in range(9):
    V2=V.copy()
    for i,q in _k:V2[i]=V[i]*(1-q)+V[list(_ad[i])].mean(0)*q
    V=V2
EY=[used(f'helper-{s}-eye') for s in'lr']
eyC=[(lambda e:(e.max(0)+e.min(0))/2)(V[i]) for i in EY];eR=np.ptp(V[EY[0]][:,0])/2
D=np.zeros_like(V)
for c in eyC:d=np.linalg.norm(V-c,axis=1);D+=((V-c)*(1-ss(eR*1.1,eR*2.1,d))[:,None])*(V[:,0]*c[0]>0)[:,None]
TG['bulge']=D
_mc=V[used('helper-upper-teeth')].mean(0);D=np.zeros_like(V);D[:,0]=V[:,0]*np.exp(-((V[:,2]-_mc[2]+.004)/.022)**2-(V[:,0]/.045)**4)*(V[:,1]<_mc[1]+.05);TG['mwide']=D
# ---- skeleton
names=[];
def add(n):
    if n in names:return
    if BN[n]['parent']:add(BN[n]['parent'])
    names.append(n)
for n in BN:add(n)
ID={n:i for i,n in enumerate(names)};PA=[ID[BN[n]['parent']] if BN[n]['parent'] else -1 for n in names]
HD=np.array([J(BN[n]['head']) for n in names]);TL=np.array([J(BN[n]['tail']) for n in names])
W=np.zeros((len(V),len(names)),np.float32)
for n,l in json.load(open(MH+'/rigs/default_weights.mhw'))['weights'].items():
    for i,x in l:W[i,ID[n]]=x
W/=np.maximum(W.sum(1,keepdims=True),1e-9)
def sub(n):
    r=[ID[n]]
    for i in range(len(names)):
        if PA[i] in r:r.append(i)
    return r
for s,e in((0,'L'),(1,'R')):W[EY[s]]=0;W[EY[s],ID['eye.'+e]]=1
# ---- face units from the BVH
def bvh():
    L=open(MH+'/poseunits/face-poseunits.bvh').read().split('\n');o=[]
    for i,l in enumerate(L):
        p=l.split()
        if p and p[0] in('ROOT','JOINT'):o.append(p[1])
        if p and p[0]=='MOTION':break
    M=np.array([list(map(float,l.split())) for l in L[i+3:] if l.strip()]);fr=json.load(open(MH+'/poseunits/face-poseunits.json'))['framemapping']
    U={}
    for k,n in enumerate(fr):
        R=np.zeros((len(names),3));a=np.radians(M[k,3:].reshape(-1,3))
        for j,b in enumerate(o):
            if b in ID and np.abs(a[j]).max()>1e-4:
                x,y,z=a[j];m=rotv([x,0,0])@rotv([0,y,0])@rotv([0,0,z]);R[ID[b]]=C@logm(m)
        U[n]=R
    return U
UNIT=bvh()
ARM={}
for s in'LR':
    a=sub('upperarm01.'+s);h=sub('wrist.'+s);sg=1 if s=='L' else -1
    sh,el,wr=HD[ID['upperarm01.'+s]],HD[ID['lowerarm01.'+s]],HD[ID['wrist.'+s]]
    mid=HD[ID['finger3-1.'+s]];ix=HD[ID['finger2-1.'+s]];pk=HD[ID['finger5-1.'+s]]
    f=nrm(mid-wr);sd=ix-pk;sd=nrm(sd-f*(sd@f));up=np.cross(f,sd)*1.   # hand frame: x=thumb side, y=fingers, z=back of hand
    if s=='L':up=up
    HF=np.stack([sd,f,np.cross(sd,f)],1)
    if HF[2,2]<0:pass
    # polyline params of arm verts
    L1,L2=np.linalg.norm(el-sh),np.linalg.norm(wr-el);t1,t2=(el-sh)/L1,(wr-el)/L2
    wa=W[:,a].sum(1);wh=W[:,h].sum(1);idx=np.where(wa>1e-4)[0];P=V[idx]
    u1=(P-sh)@t1;u2=(P-el)@t2;k=ss(-.03,.03,((P-el)@nrm(t1+t2)));
    s_=np.where(k<=0,u1,np.where(k>=1,L1+u2,(1-k)*u1+k*(L1+u2)))
    tt=nrm((1-k)[:,None]*t1+k[:,None]*t2);cen=(1-k)[:,None]*(sh+t1*u1[:,None])+k[:,None]*(el+t2*u2[:,None])
    n0=nrm(HF[:,2]-t2*(HF[:,2]@t2));nn=nrm(n0-tt*(tt@n0)[:,None]);bb=np.cross(tt,nn);o=P-cen
    ARM[s]=dict(idx=idx,wa=wa[idx],wh=wh[idx],s=s_/(L1+L2),a=(o*nn).sum(1),b=(o*bb).sum(1),c=(o*tt).sum(1),L1=L1,L2=L2,L=L1+L2,sh=sh,wr=wr,HF=HF,n0=n0,t2=t2,hb=h)
def catmull(P,n=80):
    P=np.asarray(P,float);Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);o=[]
    for i in range(1,len(Q)-2):
        t=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=Q[i-1:i+3];o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.vstack(o+[P[-1:]])
def bez(P,n=160):
    t=np.linspace(0,1,n)[:,None];a,b,c,d=map(np.asarray,P);return a*(1-t)**3+3*b*t*(1-t)**2+3*c*t*t*(1-t)+d*t**3
def pose(face={},rot={},hands={},stretch=0.,offs=np.zeros(3),X=None,headwarp=None,Wx=None,tr={},scl={}):
    """face: unit->weight; rot: bone->rotvec (world axes); hands: side->dict(M=3x3 cols thumb/fingers/back,p=wrist pos,pole=,curve=)"""
    D=sum(w*TG[n] for n,w in face.items() if n in TG and w);X=V if X is None else X
    if len(X)==len(V) and not np.isscalar(D):X=X+D
    Wx=W if Wx is None else Wx
    R=np.zeros((len(names),3))
    for n,w in face.items():
        if w and n in UNIT:R+=UNIT[n]*w
    for n,r in rot.items():R[ID[n]]+=np.asarray(r,float)
    A=np.zeros((len(names),3,3));t=np.zeros((len(names),3))
    for i,p in enumerate(PA):
        r=rotv(R[i])*scl.get(names[i],1.);A0,t0=(np.eye(3),np.array(offs,float)) if p<0 else(A[p],t[p]);A[i]=A0@r;t[i]=A0@(HD[i]-r@HD[i]+np.asarray(tr.get(names[i],(0,0,0)),float))+t0
    Y=np.einsum('vj,jab,vb->va',Wx,A,X,optimize=True)+Wx@t
    info={'A':A,'t':t}
    for s,h in hands.items():
        a=ARM[s];ii=a['idx'];ic=ID['shoulder01.'+s];sh=A[ic]@a['sh']+t[ic];M=np.asarray(h['M'],float);wr=np.asarray(h['p'],float);sc=h.get('sc',1.)
        Rh=M@a['HF'].T                                   # rest->world hand rotation
        fd=Rh@a['t2']                                    # forearm dir at wrist if straight
        if 'curve' in h:path=catmull([sh]+[np.asarray(q,float) for q in h['curve']]+[wr])
        else:
            pole=nrm(np.asarray(h.get('pole',(0,0,-1)),float));d=wr-sh;D=np.linalg.norm(d);u=d/D;l1,l2=a['L1'],a['L2']
            if D>=(l1+l2)*.995:k=D/(l1+l2)*1.003;l1*=k;l2*=k
            x=(D*D+l1*l1-l2*l2)/(2*D);hh=np.sqrt(max(l1*l1-x*x,0));pp=nrm(pole-u*(pole@u));el=sh+u*x+pp*hh
            r=.05;e1=el+nrm(sh-el)*r;e2=el+nrm(wr-el)*r;q=np.linspace(0,1,24)[:,None]
            path=np.vstack([sh+(e1-sh)*np.linspace(0,1,50,endpoint=False)[:,None],e1*(1-q)**2+2*el*q*(1-q)+e2*q*q,e2+(wr-e2)*np.linspace(0,1,50)[1:,None]])
        sg=np.linalg.norm(np.diff(path,axis=0),axis=1);cu=np.r_[0,np.cumsum(sg)];LT=cu[-1];uu=np.linspace(0,1,240);path=np.stack([np.interp(uu*LT,cu,path[:,k]) for k in range(3)],1)
        tg=nrm(np.gradient(path,axis=0))
        n=np.zeros_like(path);c0=Rh@a['n0'];n[-1]=nrm(c0-tg[-1]*(c0@tg[-1]))
        for k in range(len(path)-2,-1,-1):q=n[k+1]-tg[k]*(n[k+1]@tg[k]);n[k]=nrm(q)
        # untwist toward the shoulder's own frame
        r0=A[ic]@a['n0'];r0=nrm(r0-tg[0]*(r0@tg[0]));an=np.arctan2(np.cross(n[0],r0)@tg[0],n[0]@r0);tw=an*(1-ss(.35,1.,uu))
        b=np.cross(tg,n);n2=n*np.cos(tw)[:,None]+b*np.sin(tw)[:,None];b2=np.cross(tg,n2)
        q=np.clip(a['s'],0,1)*(len(path)-1);i0=np.minimum(q.astype(int),len(path)-2);f=(q-i0)[:,None];ip=lambda z:z[i0]*(1-f)+z[i0+1]*f
        Pp,Tt,Nn,Bb=ip(path),nrm(ip(tg)),nrm(ip(n2)),nrm(ip(b2));th=(np.clip(a['L']/LT,.05,1))**.33*np.ones(len(ii));th=th+(1-th)*(1-ss(0,.12,a['s']));th=th+(sc-th)*ss(.88,1.,a['s'])
        dl=X[ii]-V[ii];aa,bbb,cc=a['a'],a['b'],a['c']
        if np.abs(dl).max()>1e-6:                        # clothing offsets expressed in the rest arm frame
            o=dl;rt=a.setdefault('rf',None)
            if rt is None:
                t1=nrm(HD[ID['lowerarm01.'+s]]-a['sh']);k=ss(a['L1']/a['L']-.06,a['L1']/a['L']+.06,a['s'])[:,None];tt=nrm(t1*(1-k)+a['t2']*k);nn=nrm(a['n0']-tt*(tt@a['n0'])[:,None]);rt=a['rf']=(tt,nn,np.cross(tt,nn))
            aa=aa+(o*rt[1]).sum(1);bbb=bbb+(o*rt[2]).sum(1);cc=cc+(o*rt[0]).sum(1)
        ov=np.maximum(a['s']-1,0)*a['L']+np.minimum(a['s'],0)*a['L']
        Pa=Pp+Tt*(cc+ov)[:,None]+(Nn*aa[:,None]+Bb*bbb[:,None])*th[:,None]
        # hand: finger FK in rest space, then rigid
        hb=a['hb'];iw=ID['wrist.'+s];HA={iw:(np.eye(3),np.zeros(3))}
        fr={}
        for bn,(cv,sp) in h.get('fing',{}).items():
            for e in(1,2,3):
                k=f'finger{bn}-{e}.{s}';ax=curlax(s,bn,e);c_=cv[e-1] if hasattr(cv,'__len__') else cv
                fr[ID[k]]=ax*c_+(a['HF'][:,2]*sp*(1 if s=='L' else -1) if e==1 else 0)
        for i in hb[1:]:
            pA,pt=HA[PA[i]];r=rotv(fr.get(i,np.zeros(3)));HA[i]=(pA@r,pA@(HD[i]-r@HD[i])+pt)
        wh=Wx[ii][:,hb];wh=wh/np.maximum(wh.sum(1,keepdims=True),1e-9)
        Hh=sum(wh[:,[k]]*(X[ii]@HA[i][0].T+HA[i][1]) for k,i in enumerate(hb))
        Hw=(Hh-a['wr'])@Rh.T*sc+wr
        kh=a['wh'][:,None];ar=Pa*(1-kh)+Hw*kh;ka=a['wa'][:,None];Y[ii]=Y[ii]*(1-ka)+ar*ka
        info['tip'+s]={bn:(rot_pt(HA,ID[f'finger{bn}-3.{s}'],TL[ID[f'finger{bn}-3.{s}']])-a['wr'])@Rh.T*sc+wr for bn in(1,2,3,4,5)}
    if headwarp is not None:Y=headwarp(Y)
    return Y,info
rot_pt=lambda H,i,p:H[i][0]@p+H[i][1]
def curlax(s,bn,e):
    a=ARM[s];i=ID[f'finger{bn}-{e}.{s}'];d=nrm(TL[i]-HD[i])
    if bn==1:                                            # thumb folds across the palm
        pt=-a['HF'][:,2];ax=np.cross(d,nrm(pt*.6-a['HF'][:,0]*.8));return nrm(ax)
    return nrm(np.cross(d,-PALM[s]))
PALM={}
for s in'LR':                                            # back-of-hand direction: opposite the thumb bend
    a=ARM[s];z=a['HF'][:,2];i=ID[f'finger3-1.{s}'];k=ID[f'finger3-3.{s}'];bend=TL[k]-HD[i];bend=bend-a['HF'][:,1]*(bend@a['HF'][:,1])
    if z@bend>0:                                         # relaxed fingers already lean to the palm
        a['HF'][:,2]*=-1;a['HF'][:,0]*=1;a['flip']=True
    PALM[s]=a['HF'][:,2].copy()
if __name__=='__main__':
    print('height',np.ptp(V[used('body')][:,2]),'eye',eyC,eR);print('unweighted',{n:float((W[used(n)].sum(1)<.5).mean()) for n in G if n.startswith('helper') or n=='body'})
    for s in'LR':print(s,ARM[s]['HF'].round(2).tolist(),np.linalg.det(ARM[s]['HF']),ARM[s]['L'],ARM[s].get('flip'))
    for n in('neck01','head','jaw','upperarm01.L','wrist.L','spine01','spine03','root'):print(n,HD[ID[n]].round(3))
