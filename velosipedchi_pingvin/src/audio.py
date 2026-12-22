# Soundtrack: original tune + effects, fully synthesized
import numpy as np, wave
from scipy.signal import butter,sosfilt
SR=48000;D=21;N=SR*D;rs=np.random.default_rng(7)
mus=np.zeros((N,2));fx=np.zeros((N,2))
def put(b,t,s,g=1,pan=0):
    i=int(t*SR);n=min(len(s),N-i)
    if n>0:b[i:i+n]+=s[:n,None]*g*np.array([np.sqrt((1-pan)/2),np.sqrt((1+pan)/2)])
tt=lambda d:np.arange(int(d*SR))/SR
f=lambda m:440*2**((m-69)/12)
def filt(x,lo,hi):return sosfilt(butter(2,[lo,hi],'band',fs=SR,output='sos'),x)
def pluck(m,d=.9):
    t=tt(d);h=sum(np.sin(2*np.pi*f(m)*k*t)*np.exp(-t*(4+2.6*k))/k**1.3*abs(np.sin(k*.9)) for k in range(1,9));return h*np.minimum(1,t/.002)
def mar(m,d=.6):
    t=tt(d);w=2*np.pi*f(m)*t;return (np.sin(w)*np.exp(-t*7)+.35*np.sin(4*w)*np.exp(-t*22))*np.minimum(1,t/.002)
def bass(m,d=.42):
    t=tt(d);w=2*np.pi*f(m)*t;return (np.sin(w)+.3*np.sin(2*w))*np.minimum(1,t/.006)*np.minimum(1,(d-t)/.08)
def chirp(a,b,d):
    t=tt(d);k=t/d;w=2*np.pi*np.cumsum(a+(b-a)*np.sin(k*np.pi/2)+60*np.sin(2*np.pi*28*t))/SR;return (np.sin(w)+.3*np.sin(2*w))*np.sin(np.pi*k)**.6
# jump timing: same time warp as main.js
S=lambda a,b,x:(lambda k:k*k*(3-2*k))(min(1,max(0,(x-a)/(b-a))));L=lambda a,b,k:a+(b-a)*k
x=-4.3;T0=T1=None
for i in range(1,401):
    sp=L(4.6,5.2,S(-6,0,x)) if x<0 else L(5.2,2.6,S(.2,1.6,x))+S(5.8,7.6,x)*2.6 if x<7.6 else 4.6
    x+=sp*.01
    if T0 is None and x>.35:T0=10+i*.01
    if T1 is None and x>7.95:T1=10+i*.01
print('jump',T0,'land',T1)
CH=[(60,64,67,72),(55,62,67,71),(57,64,69,72),(53,60,65,69)]
MEL=[76,None,79,76,74,72,74,None, 74,None,79,74,71,None,74,79, 76,None,81,79,76,72,76,None, 77,76,74,72,74,None,79,None]
air=lambda t:T0<=t<T1
for b in range(42):
    t=b*.5;c=CH[(b//4)%4]
    if t>=20:break
    if air(t):
        put(mus,t,bass(c[0]-12,.3),.12);continue
    if b%2==0:put(mus,t,bass(c[0]-24+(7 if b%4==2 else 0)),.34)
    for k,o in((0,.0),(.25,.0)):
        for j,m in enumerate(c):put(mus,t+k+j*.009,pluck(m),.085 if k else .06,-.25)
    t2=tt(.05);
    for k in(0,.125,.25,.375):put(mus,t+k,filt(rs.normal(size=len(t2)),6000,14000)*np.exp(-t2*70),.10 if k==.25 else .05,.35)
    if b%2:t2=tt(.12);put(mus,t,filt(rs.normal(size=len(t2)),900,5000)*np.exp(-t2*38),.16)
    for k in(0,1):
        m=MEL[(b*2+k)%32]
        if m:put(mus,t+k*.25,mar(m),.2,.12)
        if m and t>=14:put(mus,t+k*.25,mar(m-12+(4 if 0 else 0)),.09,-.2)
for j,m in enumerate((60,67,72,76,79,84)):put(mus,20+j*.05,pluck(m,1),.16)
# riding over snow
n=filt(rs.normal(size=N),700,3800);t=np.arange(N)/SR;e=.55+.45*np.sin(t*2*np.pi*2.1)**2
for a,b in((T0,T1),):e*=1-((t>a)&(t<b))
g=np.where((t>7)&(t<10),np.exp(-((t-8.75)/.55)**2),1);fx+=(n*e*g*.05)[:,None]
def bell(t0):
    q=tt(.9);s=sum(np.sin(2*np.pi*h*q)*np.exp(-q*d)*a for h,d,a in((2090,5,1),(4210,8,.5),(5630,12,.3)));put(fx,t0,s,.09,.1)
bell(4.12);bell(4.42);bell(18.6);bell(18.85)
for i in range(16):put(fx,7.3+i*.14+rs.random()*.06,chirp(700+rs.random()*500,1100+rs.random()*700,.12+rs.random()*.1),.035+.035*(i>5),rs.random()*1.4-.7)
def whoosh(t0,d,g):
    q=tt(d);k=q/d;s=rs.normal(size=len(q));put(fx,t0,(filt(s,300,1200)*(1-k)+filt(s,1200,5000)*k)*np.sin(np.pi*k)**2,g)
whoosh(T0-.25,.7,.4)
d=T1-T0-.15;q=tt(d);k=q/d;w=2*np.pi*np.cumsum(650+750*np.sin(np.pi*k)+18*np.sin(2*np.pi*6*q))/SR;put(fx,T0+.05,np.sin(w)*np.minimum(1,np.minimum(q/.05,(d-q)/.1)),.075)
q=tt(.4);put(fx,T1,np.sin(2*np.pi*np.cumsum(50+90*np.exp(-q*25))/SR)*np.exp(-q*10),.6);q=tt(.5);put(fx,T1,filt(rs.normal(size=len(q)),400,4000)*np.exp(-q*8),.3);bell(T1+.05)
for i in range(11):q=tt(.05);put(fx,14.45+i*.08,filt(rs.normal(size=len(q)),1200,3500)*np.exp(-q*80),.35,(-1)**i*.2)
q=tt(.13);put(fx,15.32,np.sin(2*np.pi*np.cumsum(300+900*q/.13)/SR)*np.sin(np.pi*q/.13),.3)
for i,(a,b) in enumerate(((900,1500),(1100,1700),(1000,1900))):put(fx,15.75+i*.2,chirp(a,b,.14),.09,.2)
put(fx,15.5,chirp(520,380,.3),.09,-.1);put(fx,16.75,chirp(500,800,.28),.08,-.1)
for i in range(3):put(fx,19.1+i*.22,chirp(1000,1600+i*150,.13),.05)
# light room, ducking of music under accents
wet=np.zeros_like(mus)
for dl,a in((.031,.16),(.053,.12),(.089,.09),(.137,.06)):k=int(dl*SR);wet[k:]+=(mus+fx)[:-k,::-1]*a
o=mus*.9+fx+wet;o*=.89/np.abs(o).max() if 0 else 1;o=np.tanh(o*1.5);o*=np.minimum(1,(D-t)/.4)[:,None];o*=.84/np.abs(o).max()
with wave.open('out/audio.wav','wb') as wf:wf.setnchannels(2);wf.setsampwidth(2);wf.setframerate(SR);wf.writeframes((o*32767).astype('<i2').tobytes())
