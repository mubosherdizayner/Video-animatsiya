"""Synthesised soundtrack for '1% zaryad' (numpy only): plucked dutar-like tune, foley, blackout, scream."""
import sys,numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
from scipy.io import wavfile
SR=48000;D=10.;N=int(SR*D);r=np.random.default_rng(7);T=lambda f:f/24.;mix=np.zeros((N,2));mus=np.zeros((N,2))
bp=lambda x,a,b,o=2:sosfilt(butter(o,[a,min(b,SR/2.1)],'band',fs=SR,output='sos'),x)
lp=lambda x,a,o=2:sosfilt(butter(o,a,fs=SR,output='sos'),x)
def add(x,t,g=1.,pan=0.,b=None):
    b=mix if b is None else b;i=int(t*SR);x=x[:max(0,N-i)];b[i:i+len(x),0]+=x*g*np.cos((pan+1)*np.pi/4)*1.2;b[i:i+len(x),1]+=x*g*np.sin((pan+1)*np.pi/4)*1.2
def t_(d):return np.arange(int(d*SR))/SR
def pluck(f,d=1.1,br=.55):                        # Karplus-Strong string
    n=int(SR/f);b=lp(r.uniform(-1,1,n),2500+5000*br,1);o=np.empty(int(d*SR));o[:n]=b;k=n
    while k<len(o):s=o[k-n:k];s=.996*(.5*s+.5*np.roll(s,1));m=min(n,len(o)-k);o[k:k+m]=s[:m];k+=n
    return o*np.exp(-t_(d)*2.2)*np.minimum(1,(d-t_(d))/.05)
note=lambda m:440*2**((m-69)/12)
# ---- tune: stops dead at the blackout (frame 182)
STOP=T(182);bpm=112;q=60/bpm/2;mel=[69,72,74,76,74,72,69,67, 69,72,76,77,76,74,72,74, 76,79,77,76,74,72,74,76, 72,74,72,69,67,69,69,69, 76,79,81,79]
for i,m in enumerate(mel):
    t=i*q
    if t>=STOP:break
    add(pluck(note(m-12),.9),t+r.uniform(0,.006),.30,-.15,mus);add(pluck(note(m-12)*1.003,.7,.3),t+.012,.14,.25,mus)
    if i%4==0:add(pluck(note([45,45,41,43,45][(i//8)%5]),1.3,.2),t,.45,0,mus)
    if i%2==1:x=t_(.06);add(bp(r.normal(size=len(x)),5000,11000)*np.exp(-x*70),t,.05,.4,mus)
    if i%4 in(0,3):x=t_(.22);add(np.sin(2*np.pi*(70*x+18*(1-np.exp(-x*30))))*np.exp(-x*18),t,.26,0,mus)
i=int(STOP*SR);mus[i:]=0;mus[i-240:i]*=np.linspace(1,0,240)[:,None]
g=np.ones(N);a,b=int(T(62)*SR),int(T(84)*SR);g[a:b]=.25;g=lp(g,25,1);mus*=g[:,None]
# ---- room tone, clock, crickets after the blackout
x=lp(r.normal(size=N),400);mix+=(x*.010)[:,None]
def tick(t,g):x=t_(.03);add(bp(r.normal(size=len(x)),2200,5200)*np.exp(-x*220),t,g,.5)
for k in range(3):tick(T(186)+k*.42,.5)
x=t_(1.9);cr=np.sin(2*np.pi*4300*x)*(np.sin(2*np.pi*31*x)>0)*(np.sin(2*np.pi*2.1*x)>-.2);add(lp(cr,7000,1)*np.minimum(1,x*3),T(184),.035,-.5)
def beep(fs,d,t,g,p=0.):
    for k,f in enumerate(fs):x=t_(d);add((np.sin(2*np.pi*f*x)+.3*np.sin(4*np.pi*f*x))*np.minimum(1,x*300)*np.exp(-x*7/d*.6),t+k*d*.8,g,p)
def whoosh(d,t,f0,f1,g,p=0.):
    n=int(d*SR);o=np.zeros(n);w=r.normal(size=n);B=2048;h=np.hanning(B)
    for i in range(0,n-B,B//2):f=f0+(f1-f0)*i/n;o[i:i+B]+=bp(w[i:i+B]*h,f*.6,f*1.5)
    add(o*np.sin(np.pi*np.arange(n)/n)**1.3,t,g,p)
def boing(t,g,f0=140,f1=420,d=.5,wob=16):x=t_(d);ph=2*np.pi*np.cumsum(f0+(f1-f0)*(x/d)**.6+45*np.sin(2*np.pi*wob*x)*np.exp(-x*3))/SR;add((np.sin(ph)+.4*np.sin(2*ph)+.2*np.sin(3*ph))*np.exp(-x*3.2)*np.minimum(1,x*200),t,g)
def thud(t,g,f=90):x=t_(.2);add(np.sin(2*np.pi*(f*x+f*.5*(1-np.exp(-x*40))/20))*np.exp(-x*22)+.4*lp(r.normal(size=len(x)),1500)*np.exp(-x*60),t,g)
def click(t,g,f=2600):x=t_(.03);add(bp(r.normal(size=len(x)),f*.6,f*1.8)*np.exp(-x*260),t,g)
def vocal(d,f0,F,t,g,br=.05,vib=0):               # glottal pulses through moving formants
    x=t_(d);n=len(x);f=np.interp(x,[a for a,_ in f0],[b for _,b in f0])*(1+vib*np.sin(2*np.pi*6.5*x)+.006*lp(r.normal(size=n),30,1)*8);ph=np.cumsum(f)/SR;s=(ph%1);src=np.where(s<.6,np.sin(np.pi*s/.6)**2,0);src=np.diff(src,prepend=0)*12+r.normal(size=n)*br;o=np.zeros(n)
    for fc,bw,a in F:o+=bp(src,fc-bw/2,fc+bw/2,1)*a
    return x,o,(lambda e:add(np.tanh(o*e*2.2)/1.3,t,g))
for f in(4,14,25):x=t_(.09);add(bp(r.normal(size=len(x)),1500,6000)*np.sin(np.pi*x/.09)**2,T(f),.10,.1)   # scrolling
beep((880,660),.13,T(38),.30);beep((880,660),.13,T(50),.26)
boing(T(64),.42,180,620,.45);x=t_(.3);add(np.sin(2*np.pi*2100*x)*np.exp(-x*22),T(65),.12)
x,o,p=vocal(.42,[(0,190),(.12,330),(.42,240)],[(420,120,1),(900,160,.6),(2500,250,.2)],T(65),.34);p(np.sin(np.pi*np.minimum(x/.42,1))**.6)
whoosh(.22,T(84),300,700,.35,-.1);whoosh(.42,T(88),400,2600,1.1,-.2);x=t_(.42);add(np.sin(2*np.pi*np.cumsum(130+430*(x/.42)**1.5+25*np.sin(2*np.pi*22*x))/SR)*np.sin(np.pi*x/.42)**.7,T(88),.20)
thud(T(98),.6);click(T(102.5),.5,1800);thud(T(103),.35,130)
whoosh(.55,T(110),2400,350,1.,.0);boing(T(123),.38,420,150,.4,20)
click(T(136),.6,3200);thud(T(138),.45,170);beep((784,1175,1568),.13,T(139),.30)
x,o,p=vocal(.8,[(0,235),(.25,215),(.8,150)],[(640,140,1),(1080,160,.6),(2500,260,.2)],T(154),.30,.16);p(np.sin(np.pi*np.minimum(x/.8,1))**.7)
# lamps die: buzz, clunk, power-down
for f in(8,10):x=t_(.045);add(np.sign(np.sin(2*np.pi*100*x))*.5+.5*bp(r.normal(size=len(x)),2000,8000),T(174+f),.16)
thud(T(182),1.0,62);click(T(182),.9,1500);x=t_(.75);add(np.sin(2*np.pi*np.cumsum(330*np.exp(-x*3.6)+38)/SR)*np.exp(-x*3.6),T(182),.42);beep((392,262),.17,T(191),.16)
x=t_(.10);add(np.sin(2*np.pi*np.cumsum(520+900*x/.1)/SR)*np.sin(np.pi*x/.1),T(194.5),.06,.6)
x,o,p=vocal(.42,[(0,205),(.2,190),(.42,230)],[(330,110,1),(800,150,.35),(2300,250,.12)],T(206),.24,.05,.05);p(np.sin(np.pi*np.minimum(x/.42,1))**.5)
d=D-T(215.5);x,o,p=vocal(d,[(0,260),(.12,520),(.5,560),(d,430)],[(820,170,1),(1350,200,.75),(2800,320,.42),(3700,400,.2)],T(215.5),1.15,.10,.022);p(np.minimum(1,x*22)*np.minimum(1,(d-x)/.10))
whoosh(.3,T(214),300,1900,.6)
# reverb + bus
ir=r.normal(size=(int(.7*SR),2))*np.exp(-t_(.7)*8.5)[:,None];ir=np.stack([lp(ir[:,k],4200) for k in(0,1)],1);ir/=np.sqrt((ir**2).sum(0));dry=mix+mus*.95;wet=np.stack([fftconvolve(dry[:,k],ir[:,k])[:N] for k in(0,1)],1);o=dry+.16*wet
o=np.tanh(o*1.25);o*=.84/np.abs(o).max();o[-480:]*=np.linspace(1,0,480)[:,None];wavfile.write(sys.argv[1],SR,(o*32767).astype(np.int16))
for a,b in((0,38),(38,62),(62,84),(84,130),(130,152),(152,174),(174,206),(206,216),(216,240)):s=o[int(T(a)*SR):int(T(b)*SR)];print(a,b,'rms dB %.1f peak %.2f'%(20*np.log10(np.sqrt((s**2).mean())),np.abs(s).max()))
