"""'1% zaryad' - 10 s, 24 fps. python shots.py <w> <h> <spp> <outdir> f1 f2 a-b ..."""
import sys,time;from room import *
FPS=24;CUT=dict(S1=(0,38),S2=(38,62),S3=(62,84),S4=(84,130),S5=(130,152),S6=(152,174),S7=(174,206),S8=(206,240));NF=240
def kf(t,K):
    for (a,x),(b,y) in zip(K,K[1:]):
        if t<=b:x,y=np.asarray(x,float),np.asarray(y,float);return x+(y-x)*ss(a,b,t) if t>a else x
    return np.asarray(K[-1][1],float)
def spring(t,t0,f=3.2,d=7.):                      # 0 -> 1 with overshoot, t in seconds
    x=max(t-t0,0);return 0. if x<=0 else 1-np.exp(-d*x)*np.cos(2*np.pi*f*x)
two=lambda n,w:{'Left'+n:w,'Right'+n:w};B=lambda n,w:{n+'L':w,n+'R':w}
def face(**k):
    o={}
    for n,w in k.items():
        if n in('smile','sad','wide','bulge','mwide') or n in ch.UNIT:o[n]=o.get(n,0)+w
        elif n in('browUp','browDn','inner','slit','open','close'):o.update(B(n,w))
        else:
            for a,c in two(n,w).items():o[a]=o.get(a,0)+c
    return o
def lid(o,c):                                     # c: 0 open .. 1 closed
    o=dict(o)
    for s in('Left','Right'):o[s+'UpperLidClosed']=o.get(s+'UpperLidClosed',0)+c;o[s+'LowerLidUp']=o.get(s+'LowerLidUp',0)+.35*c
    return o
def blink(f,*at):return max([max(0,1-abs(f-a)/2.6) for a in at]+[0])
look=lambda p:np.array([p[0],-.78,.43])   # softened downward gaze so the irises stay visible
EYE0=(ch.eyC[0]+ch.eyC[1])/2
HOLD={1:((.05,.20,.30),0),2:((-.10,.0,.0),.10),3:((-.08,.02,.0),.02),4:((-.04,.06,.05),-.05),5:((.02,.12,.12),-.12)}
OPN={1:((-.25,-.1,-.05),0),2:(-.04,.20),3:(-.08,.03),4:(-.05,-.14),5:(0,-.30)}
PIN={1:((.35,.30,.25),0),2:((.62,.75,.45),.03),3:((.80,.90,.60),0),4:((.95,1.,.7),-.03),5:((1.05,1.05,.7),-.08)}
FIST={1:((.5,.6,.5),0),2:(1.25,0),3:(1.3,0),4:(1.35,0),5:(1.35,0)}
mixf=lambda a,b,k:{i:(np.ones(3)*np.asarray(a[i][0])*(1-k)+np.ones(3)*np.asarray(b[i][0])*k,a[i][1]*(1-k)+b[i][1]*k) for i in a}
def phoneM(p,eye):n=nrm(np.asarray(eye)-p);y=np.array([0,0,1.])-n*n[2];y=nrm(y);return np.stack([np.cross(y,n),y,n],1)
def lhand(p,M,fing=HOLD):return dict(M=handM('L',M@np.array([.46,.88,.02]),M@np.array([.05,.0,-1.])),p=p+M@np.array([-.052,-.098,-.044]),pole=(.8,.15,-1),fing=fing)
_tc={}
def tips(s,M,fing,sc=1.):
    _,i=ch.pose(hands={s:dict(M=M,p=(0,0,0),pole=(0,0,-1),fing=fing,sc=sc)});return (i['tip'+s][1]+i['tip'+s][2])/2
def grip(s,M,tgt,fing,sc=1.,**k):return dict(M=M,p=np.asarray(tgt)-tips(s,M,fing,sc),fing=fing,sc=sc,**k)
class Film:
    def __init__(F,w,h,spp,q=1.):
        F.sc=fresh();F.b=Boy(hair=q);F.R=Room(fur=q);F.ph=Phone();F.pl=Plug();cycles(F.sc,w,h,spp);F.pg=area('pg',(0,0,0),(0,1,0),.07,.3,(1,.2,.15),.14);F.spp=spp
    def phone(F,p,M,mode='low',br=1.,glow=1.):
        F.ph.place(p,M);F.ph.mode(mode,br);n=M[:,2];F.pg.matrix_world=Matrix.Translation(Vector(p+n*.012))@Vector(n).to_track_quat('-Z','Y').to_matrix().to_4x4();F.pg.data.color={'low':(1,.30,.24),'chg':(.30,1,.55),'off':(0,0,0)}[mode];F.pg.data.energy=(0 if mode=='off' else .42)*glow*br
    def plug(F,p,M,path,sc=1.,r=.0021):F.pl.place(p,M,sc);F.pl.cable(path,r)
    def frame(F,f):
        for k,(a,e) in CUT.items():
            if a<=f<e:break
        R=F.R;R.stoolvis(k=='S4');R.light(1.);F.exp=0.;F.pl.o.hide_render=F.pl.c.hide_render=F.pl.o.children[0].hide_render=F.pl.o.children[1].hide_render=False;F.ph.b.hide_render=F.ph.s.hide_render=False
        R.cat and setattr(R.cat.b,'rotation_euler',(0,0,.62+.05*np.sin(f*.05)));getattr(F,k)(f-a,(f-a)/FPS,e-a,f);F.sc.view_settings.exposure=.35+F.exp;F.sc.cycles.seed=f
    def noplug(F):
        for o in(F.pl.o,F.pl.c,*F.pl.o.children):o.hide_render=True
    # ------------------------------------------------ 1: scrolling, cosy evening
    def S1(F,i,t,n,f):
        br=.010*np.sin(f*.22);p=np.array([.012,-.345,.385+br*.5]);M=phoneM(p,EYE0+np.array([0,0,-.02]));nod=.17+.03*np.sin(f*.16);th=.18*max(0,np.sin(f*.55))
        hf=dict(HOLD);hf[1]=((.10+th,.25+th,.35),0)
        rh=dict(M=handM('R',(.62,-.42,.10),(-.1,-.35,.95)),p=(-.165,-.44,TT+.045),pole=(-1,.2,-.4),fing={1:(.2,0),2:(.3,.05),3:(.35,0),4:(.4,-.03),5:(.45,-.08)})
        fc=face(smile=.75+.1*np.sin(f*.12),CheekUp=.35,inner=.25);fc=lid(fc,.12+.88*blink(i,15))
        F.b.set(gaze=look(p)+np.array([0,0,.03*np.sin(f*.5)]),face=fc,hands={'L':lhand(p,M,hf),'R':rh},rot={'neck01':(nod,.03,.03*np.sin(f*.09)),'head':(.10,.04*np.sin(f*.09),0)},offs=np.array([0,0,br]));F.phone(p,M);F.noplug()
        z=ss(0,1,i/n)*.9;cam(F.sc,(-.03+.05*z,-3.05+.42*z,.80-.03*z),(.05,0,.64-.03*z),65,0,4.,2.95-.42*z)
        R=F.R;R.cat and R.cat.dark(0.,blink(i,26))
    # ------------------------------------------------ 2: his view of the phone, 1%
    def S2(F,i,t,n,f):
        sh=.0012*np.sin(i*2.6)*ss(6,10,i);p=np.array([sh,-.40,.42]);eye=np.array([0,-.155,.66]);M=phoneM(p,eye);F.b.set(gaze=p,face=face(),hands={'L':lhand(p,M)},rot={'neck01':(-.3,0,0)},offs=np.array([0,.12,0]));F.phone(p,M,'low',1.+.35*np.sin(i*.9)*ss(5,8,i));F.noplug()
        z=ss(0,1,i/n);c=p+M@np.array([.012,-.02,.335-.075*z]);cam(F.sc,c,p+M@np.array([0,.002,0]),46,.05-.05*z,5.,.335-.075*z)
    # ------------------------------------------------ 3: eyes pop
    def bulge(F,info_k,k,st):
        c=ch.eyC
        def w(P):
            z=np.clip((P[:,2]-.56)/.28,0,1.3);P=P.copy()
            for q in(0,1):
                o=c[q]+F.hoff;d=np.linalg.norm(P-o,axis=1);s=1+k*(1-ss(ch.eR*1.1,ch.eR*2.15,d));s=np.where((P[:,0]-0)*np.sign(o[0])<0,1.,s);P=o+(P-o)*s[:,None]
            P[:,2]+=st*.11*z**1.2;m=1-st*.13*ss(0,.4,z)*(1-ss(.9,1.3,z));P[:,0]*=m;return P
        return w
    def S3(F,i,t,n,f):
        k=spring(t,.10,3.4,7.);p=np.array([.01,-.36,.36]);M=phoneM(p,EYE0);F.hoff=np.zeros(3);sh=.0025*np.sin(i*2.9)*ss(5,8,i)
        fc=face(smile=.7*(1-min(k*1.6,1)),UpperLidOpen=.95*k,browUp=.85*k,InnerBrowUp=.3*k,JawDrop=.38*k,LipsKiss=.35*k,CheekUp=.3*(1-k));fc=lid(fc,.25*(1-min(k,1)))
        F.b.set(gaze=np.array([.0,-1.2,.60])if k>.3 else look(p),glint=1+.5*k,face=fc,warp=F.bulge(0,.30*k,.55*k),hands={'L':lhand(p,M)},rot={'neck01':(.10*(1-k),sh*4,0)},offs=np.array([sh,0,.01*k]));F.phone(p,M,'low',1.,1.6);F.noplug()
        z=ss(0,1,i/n);cam(F.sc,(.0,-1.24+.10*z,.70),(0,0,.695+.03*k),62,0,3.5,1.02-.1*z)
    # ------------------------------------------------ 4: rubber arm across the room
    def S4(F,i,t,n,f):
        SP=F.R.stool;P0=SP+np.array([.035,-.035,.050]);Mp=np.stack([np.array([1,0,0.]),np.array([.0,-.30,.954]),np.cross([1,0,0],[.0,-.30,.954])],1)
        back=ss(26,40,i);out=float(kf(i,[(0,-.10),(5,-.32),(13,1.06),(16,.97),(18,1.),(25,1.),(28,1.05),(40,.0)]));gr=ss(17,20,i)
        home=np.array([-.20,-.40,.34]);d=nrm(np.array([-.30,-.88,-.36]));Mh=handM('R',d*1.0+np.array([0,0,-.25*gr]),(-.25,-.45,.85));fg=mixf(OPN,PIN,gr);sc=1.18
        tp=grip('R',Mh,P0,PIN,sc)['p'];hov=np.array([.03,.05,.13])*(1-ss(14,18.5,i));wr=home+(tp+hov-home)*out+np.array([-.10,0,.30])*np.sin(np.pi*np.clip(out,0,1))
        sh=np.array([-.167,-.015,.415]);L=np.linalg.norm(wr-sh);u=np.linspace(0,1,7)[1:-1];wv=.10*np.sin(i*.75)*min(1,L)*(1-.75*ss(13,20,i)+.6*back*(1-ss(36,40,i)));side=np.array([.85,-.35,.0]);fdir=Mh[:,1]
        pts=[sh+(wr-sh)*a+np.array([-.16,0,.34])*np.sin(np.pi*a**.85)*min(L,1.7)*.62+(side*np.sin(a*2*np.pi*1.2+i*.55)+np.array([0,0,.5])*np.cos(a*2*np.pi+i*.6))*wv*np.sin(np.pi*a) for a in u];pts[-1]=pts[-1]*.35+(wr-fdir*L*.16)*.65
        hn=dict(M=Mh,p=wr,curve=pts,fing=fg,sc=1+(sc-1)*min(1,max(out,0)*1.5)) if L>.5 else dict(M=Mh,p=wr,pole=(-1,.3,-.3),fing=fg)
        pp=np.array([.10,-.36,.34]);M=phoneM(pp,EYE0);k=max(0,min(1,out));fc=face(browDn=.5*k,UpperLidOpen=.45,LipsKiss=.0,wide=.55*k,smile=.25+.6*back,JawDrop=.10*k,TongueOut=0);fc=lid(fc,blink(i,3))
        F.b.set(gaze=wr if i>5 else P0,face=fc,hands={'L':lhand(pp,M),'R':hn},rot={'neck01':(.02,0,.10*k),'spine03':(.10*k,.0,.10*k-.10*(out<0)),'head':(0,-.10*k,0)});F.phone(pp,M)
        rest=SP+np.array([0,0,.0035]);a=F.R.adp
        if gr<.99:tipp,Mq=P0,Mp
        else:
            _,inf=ch.pose(hands={'R':hn},rot={'spine03':(.10*k,.0,.10*k-.10*(out<0)),'neck01':(0,0,0)});tipp=(inf['tipR'][1]+inf['tipR'][2])/2;Mq=Mp
        s=np.linspace(0,1,40)
        th=s*2*np.pi*2.2+1.2;coil=rest+np.stack([.02+.075*np.cos(th)*(1-.25*s),-.03+.062*np.sin(th)*(1-.25*s),.0045*s*2],1);tail=tipp-Mq[:,1]*.030
        q=np.linspace(0,1,14)[1:,None];end=coil[-1];lift=np.vstack([(1-q)**2*end+2*q*(1-q)*(tail-Mq[:,1]*.05)+q*q*tail]);slack=1-ss(27,34,i)
        if slack>.02:ph_=np.vstack([[a],[a+np.array([.03,-.012,-.01])],[a+np.array([.05,-.03,-.042])],coil,lift])
        else:q=np.linspace(0,1,40)[:,None];mid=(a+tail)/2-np.array([0,0,.10]);ph_=(1-q)**2*a+2*q*(1-q)*mid+q*q*tail
        if 0<slack<=.98:q=np.linspace(0,1,len(ph_))[:,None];st=(1-q)*a+q*tail-np.array([0,0,.12])*4*q*(1-q)*.5;ph_=ph_*slack+st*(1-slack)
        F.plug(tipp,Mq,ph_,1.55,.0032)
        sk=.006*np.exp(-max(i-14,0)*.35)*np.sin(i*2.4)*(i>=13);cam(F.sc,(-.60+sk,-2.42,.27+sk),(-.31,-.6,.275),31,0,5.6,float(np.interp(i,[0,8,14,28,36],[1.9,1.6,.50,.50,1.9])))
    # ------------------------------------------------ 5: plug in, 1% charging
    def S5(F,i,t,n,f):
        p=np.array([0,-.40,.42]);eye=np.array([0,-.155,.66]);M=phoneM(p,eye);y=float(kf(i,[(0,-.10),(4,-.045),(6,-.050),(8,.0),(30,0)]));on=i>=9;j=.004*np.exp(-max(i-8,0)*.5)*np.cos(i*2.)*(i>=8);p=p+M[:,1]*j
        tip=p+M@np.array([0,-.080-.0165+y,0]);Mh=M@np.array([[1,0,0],[0,1,0],[0,0,1.]]);H=handM('R',M@np.array([-.50,.80,-.12]),M@np.array([.42,.10,-.86]));hd=grip('R',H,tip-M[:,1]*.004,PIN,1.,pole=(-1,0,-.6))
        F.b.set(gaze=p,face=face(),hands={'L':lhand(p,M),'R':hd},rot={'neck01':(-.3,0,0)},offs=np.array([0,.14,0]));F.phone(p,M,'chg' if on else 'low',1.+(.9*np.exp(-(i-9)*.35) if on else .25*np.sin(i)),1.)
        q=np.linspace(0,1,30)[:,None];t0=tip-M[:,1]*.03;F.plug(tip,M,(1-q)**2*t0+2*q*(1-q)*(t0+M@np.array([.03,-.12,-.02]))+q*q*(p+M@np.array([-.12,-.30,-.18])))
        cam(F.sc,p+M@np.array([.012,-.035,.40-.05*ss(6,22,i)]),p+M@np.array([.0,-.028,0]),46,-.03,5.,.40-.05*ss(6,22,i))
    def held(F,f):
        p=np.array([.01,-.33,.335+.004*np.sin(f*.2)]);M=phoneM(p,EYE0);t0=p+M@np.array([0,-.0965,0]);q=np.linspace(0,1,40)[:,None];tail=t0-M[:,1]*.03;F.plug(t0,M,(1-q)**3*tail+3*q*(1-q)**2*(tail-M[:,1]*.09)+3*q*q*(1-q)*np.array([-.10,-.50,TT+.02])+q**3*np.array([-.20,-1.0,TT+.012]));rh=dict(M=handM('R',M@np.array([-.46,.88,.02]),M@np.array([-.05,0,-1.])),p=p+M@np.array([.056,-.108,-.044]),pole=(-.8,.15,-1),fing=HOLD);return p,M,{'L':lhand(p,M),'R':rh}
    # ------------------------------------------------ 6: bliss
    def S6(F,i,t,n,f):
        p,M,h=F.held(f);k=ss(0,7,i);s=.05*np.sin(i*.42);F.b.set(gaze=look(p),glint=1,face=lid(face(smile=.55+.45*k,JawDrop=.17*k,CheekUp=.45*k,inner=.75*k,browUp=.35*k),.25+.80*ss(3,8,i)),hands=h,rot={'neck01':(-.10*k,s,0),'head':(-.10*k,s*1.2,0)},offs=np.array([0,0,.012*k]));F.phone(p,M,'chg',1.,.4)
        z=ss(0,1,i/n);cam(F.sc,(.0,-1.66+.12*z,.66),(0,0,.585),58,0,3.5,1.42-.12*z)
    # ------------------------------------------------ 7: lights out
    def S7(F,i,t,n,f):
        p,M,h=F.held(f);fl={8:.25,9:.9,10:.12,11:.0};k=1. if i<8 else fl.get(i,0.);off=i>=17;R=F.R;d=ss(12,22,i);b=blink(i,15.5,23)
        up=1-d;fc=face(smile=1.0*(1-d),JawDrop=.17*(1-d),CheekUp=.45*(1-d),inner=.7,browUp=.3+.3*d,UpperLidOpen=.5*d,sad=.3*d);cl=max(.95*(1-ss(9,12,i)),b);tr=ss(17,24,i)
        F.b.set(gaze=np.array([0,-3.,.75]) if i>=17 else look(p),face=lid(fc,cl),hands=h,rot={'neck01':(-.08*(1-tr)+.12*tr*0,0,0),'head':(-.08*(1-tr),0,0)});F.phone(p,M,'off' if off else 'chg',1. if i<14 else float(np.interp(i,[14,15,16,17],[1,.35,.9,.15])),.4);R.light(k,1-k if i<11 else 1.);R.cat and i>=10 and R.cat.dark(1.,blink(i,20.5))
        F.exp=1.10*ss(10,22,i);z=ss(0,1,i/n);cam(F.sc,(.0,-2.75+.12*z,.77),(.05,0,.635),58,0,4.,2.65-.12*z)
    # ------------------------------------------------ 8: the scream
    def S8(F,i,t,n,f):
        p,M,h=F.held(f);R=F.R;R.light(0.,1.);R.mfill.data.energy=16;F.exp=1.10;a=ss(0,8,i)*(1-ss(9,12,i));k=spring(t,10/24,3.,6.5);k=max(k,0);sh=(np.sin(i*2.7)*.013*min(k,1),np.sin(i*3.3+1)*.009*min(k,1))
        fc=face(InnerBrowUp=1.*min(k+.5,1),inner=.6,sad=.9*a,bulge=.34*k,mwide=.24*k,JawDrop=.78*k,JawDropStretched=.50*k,UpperLidOpen=.3+.6*k,browUp=.25*k,CheekUp=.05*k,UpperLipUp=.6*k,NoseWrinkler=.15*k);fc=lid(fc,.2*a)
        mz=ch.HD[ID['oris05']][2]
        off=dict(p=p);dp=np.array([0,.0,-.10])*min(k,1);hands={s:dict(v,p=v['p']+dp) for s,v in h.items()};F.b.set(gaze=np.array([0,-3,.8]),glint=1.2,eyescale=1+.34*k,face=fc,hands=hands,tr={b:(0,-.055*k,.040*k) for b in('neck02','neck03','head')},scl={'head':1+.42*k,'neck03':1+.05*k},rot={'neck01':(.10*a-.22*k,sh[0]*4,0),'head':(-.12*k,0,sh[0]*3)},offs=np.array([sh[0],0,sh[1]-.012*a]));F.phone(p+dp,M,'off');F.pl.o.hide_render=False
        q=np.linspace(0,1,30)[:,None];t0=p+dp+M@np.array([0,-.0965,0]);F.plug(t0,M,(1-q)*(t0-M[:,1]*.03)+q*np.array([-.2,-1.,TT+.012]))
        R.cat and R.cat.dark(1.,blink(i,6))
        z=ss(0,10,i);y=float(kf(i,[(0,-1.75),(9,-1.62),(13,-1.18),(34,-1.08)]));L=float(kf(i,[(0,50),(9,50),(13,30),(34,29)]));cam(F.sc,(0,y,.72+.0*k),(0,0,.66+.10*min(k,1)),L,.03*np.sin(i*.9)*min(k,1),0)
if __name__=='__main__':
    w,h,spp=map(int,sys.argv[1:4]);out=sys.argv[4];os.makedirs(out,exist_ok=True);L=[]
    for a in sys.argv[5:]:q=a.split('-');L+=range(int(q[0]),int(q[-1])+1)
    t=time.time();F=Film(w,h,spp,float(os.environ.get('Q','1')));print('build',time.time()-t,flush=True)
    for f in L:
        fn=f'{out}/{f:04d}.png'
        if os.path.exists(fn) and not os.environ.get('FORCE'):continue
        t=time.time();F.frame(f);tp=time.time()-t;F.sc.render.filepath=fn[:-4]+'.tmp.png';bpy.ops.render.render(write_still=True);os.replace(fn[:-4]+'.tmp.png',fn);print(f,round(tp,1),round(time.time()-t,1),flush=True)
