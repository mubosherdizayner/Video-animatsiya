"""Flow kliplaridagi kesib bo'lmaydigan uchta xatoni yopadi. Kadr raqamlari klip ichida, qolgan kadrlarga tegilmaydi.
  K07 60-67   xotinning sumkasi yo'qdan paydo bo'ladi  -> 68-kadrdagi sumka oldingi kadrlarga qo'yiladi
  K08 37-62   derazada ikkinchi xotin chiqib qoladi    -> shu klipning toza kadrlari bilan yopiladi (qor oldinga yog'averadi)
  K09 64-106  o'ng chetda qiz qolib ketgan             -> orqasiga deraza va yer, o'rniga erning shu klip 45-kadridagi yengi va paltosi
Deraza foni uchun LaMa modeli kerak: huggingface.co/Carve/LaMa-ONNX, lama_fp32.onnx (208 MB), kliplar papkasining yonidagi lama/ ichida."""
import hashlib, warnings
from pathlib import Path
import cv2, numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_fill_holes, gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

ORALIQ = {"K07": (60, 67), "K08": (37, 62), "K09": (64, 106)}; BOSH, DON = 64, 45

def kerak(klip, qism):
    """Sahnaning kadrlari tuzatiladigan oraliqqa tushadimi."""
    return klip in ORALIQ and any(a <= ORALIQ[klip][1] and b >= ORALIQ[klip][0] for a, b in qism)

def tuzat(klip, F, papka, kesh):
    """F: RGB kadrlar -> xatosi yopilgan nusxa. K09 sekin (15 s), shuning uchun natijasi keshda turadi."""
    a, b = ORALIQ[klip]; F = F[:, :, :, ::-1].copy(); iz = hashlib.md5(Path(__file__).read_bytes()).hexdigest()[:8]; k = Path(kesh) / f"toza_{klip}_{iz}.npy"
    if klip == "K09" and k.exists(): F[a:b + 1] = np.load(k)
    else:
        r = {"K07": k07, "K08": k08, "K09": lambda F: k09(F, plastina(F, Path(papka).resolve().parent / "lama" / "lama_fp32.onnx"), b)}[klip](F)
        for n in range(a, b + 1): F[n] = r[n]
        if klip == "K09": v = k.with_suffix(".tmp.npy"); np.save(v, F[a:b + 1]); v.rename(k)
    return F[:, :, :, ::-1]

# ---------- K07: sumka ----------
TASMA = [(310, 558), (314, 572), (317, 588), (320, 602), (324, 628), (316, 628), (314, 606), (310.5, 590), (307.5, 577), (308.5, 562)]

def k07(F, manba=68):
    x0, y0, x1, y1 = 262, 500, 372, 820; oyna = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F); M = F[manba].astype(np.float32); r = {}
    sil = lambda a, b: cv2.phaseCorrelate(gr(a)[y0:y1, x0:x1].astype(np.float32), gr(b)[y0:y1, x0:x1].astype(np.float32), oyna)[0]
    q = cv2.GaussianBlur(M, (0, 0), .8); R, G = q[..., 2], q[..., 1]; d = np.clip((78 - R) / 18, 0, 1) * np.clip((46 - (R - G)) / 14, 0, 1); d[776:] = 0; d[:y0] = 0; d[:, :x0] = 0; d[:, 358:] = 0
    b = cv2.morphologyEx((d > .35).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))); _, l, s, _ = cv2.connectedComponentsWithStats(b); b = binary_fill_holes(l == 1 + s[1:, 4].argmax()).astype(np.uint8)
    cv2.fillPoly(b, [np.round(np.array(TASMA)).astype(np.int32)], 1); m = cv2.GaussianBlur(cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(np.float32), (0, 0), 1.1)
    for n in range(ORALIQ["K07"][0], manba):
        dx, dy = sil(F[manba], F[n]); H = np.float32([[1, 0, dx], [0, 1, dy]]); a = cv2.warpAffine(m, H, (720, 1280))[..., None]; W = cv2.warpAffine(M, H, (720, 1280), flags=cv2.INTER_CUBIC); r[n] = np.clip(F[n] * (1 - a) + W * a, 0, 255).round().astype(np.uint8)
    return r

# ---------- K08: derazadagi ikkinchi xotin ----------
def k08(F):
    y, x = np.mgrid[0:1280, 0:720].astype(np.float32); tep = np.clip((y - (279 - (x - 584) * .29)) / 7, 0, 1) * np.clip((700 - y) / 10, 0, 1); r = {}          # yuqori chegara: derazaning ko'ndalang to'sini
    zA = (tep * np.clip((x - 618) / 14, 0, 1))[..., None]; zB = (tep * np.clip((x - 580) / 9, 0, 1))[..., None]
    for n in range(ORALIQ["K08"][0], ORALIQ["K08"][1] + 1):
        t = F[n].astype(np.float32); B, G, R = [cv2.GaussianBlur(t[..., k], (0, 0), .8) for k in range(3)]
        yeng = np.clip((R - G - 62) / 22, 0, 1) * np.clip((62 - G) / 14, 0, 1); teri = np.clip((R - B - 45) / 20, 0, 1) * np.clip((R - 170) / 25, 0, 1) * (y > 640)          # oldindagi qizil yeng va qo'l saqlanadi
        _, l, s, _ = cv2.connectedComponentsWithStats((np.maximum(yeng, teri) > .35).astype(np.uint8)); old = np.isin(l, [k for k in range(1, len(s)) if s[k, 4] > 900]).astype(np.uint8)
        old = 1 - cv2.GaussianBlur(cv2.dilate(cv2.morphologyEx(old, cv2.MORPH_CLOSE, np.ones((7, 7))), np.ones((3, 3))).astype(np.float32), (0, 0), 1.1)[..., None]
        for z, w, m in ((zA, np.clip((n - 36) / 4, 0, 1) if n < 50 else 0, n - 18), (zB, np.clip((n - 46) / 4, 0, 1), n - 47)):          # manba almashganda 4 kadrlik erish: qor sakramaydi
            if w: a = z * old * w; t = t * (1 - a) + F[m].astype(np.float32) * a
        r[n] = np.clip(t, 0, 255).round().astype(np.uint8)
    return r

# ---------- K09: o'ng chetdagi qiz ----------
def plastina(F, model):
    """Qizning ortidagi deraza: ko'rinmagan joyini LaMa to'ldiradi."""
    if not Path(model).exists(): raise FileNotFoundError(f"LaMa modeli yo'q: {model} (huggingface.co/Carve/LaMa-ONNX, lama_fp32.onnx)")
    import onnxruntime as ort
    M = F[80].copy(); M[:, 500:] = np.median(F[64:107, :, 500:], 0).astype(np.uint8); m = np.maximum(kat(SOCH, 10), kat(PALTO, 7)); cv2.fillPoly(m, [np.array([[560, 545], [590, 556], [620, 572], [650, 584], [720, 600], [720, 760], [560, 760]], np.int32)], 255)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; s = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"]); y, x = slice(232, 744), slice(208, 720); I, q = M[y, x], m[y, x, None] > 127
    o = s.run(None, dict(zip([i.name for i in s.get_inputs()], (I[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255, q.astype(np.float32).transpose(2, 0, 1)[None]))))[0][0].transpose(1, 2, 0); o = o if o.max() > 2 else o * 255
    M[y, x] = np.where(q, np.clip(o, 0, 255)[..., ::-1].astype(np.uint8), I); return M

gr=lambda f:cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
A=lambda *p:np.array(p,np.float32)
PALTO=A([720,655],[705,670],[690,687],[670,697],[650,707],[635,717],[622,725],[615,735],[610,750],[606,772],[603,792],[600,820],[594,870],[587,915],[582,955],[577,1000],[572,1050],[567,1100],[562,1150],[557,1200],[552,1240],[547,1280],[720,1280])
SOCH=A([720,362],[707,373],[690,385],[677,398],[670,418],[667,445],[663,470],[663,482],[667,492],[667,510],[660,535],[656,560],[658,587],[665,607],[679,625],[694,638],[710,643],[720,643])
# donor kadrdagi er silueti (soat yo'nalishida: yelka -> tirsak -> bilak osti -> palto o'ng cheti -> etak -> old chet)
YELKA=A([572,583],[580,591],[605,601],[626,611],[647,621.5],[657,630],[663,643],[670,664],[676,685],[682,706],[688,731],[694.6,760],[699,789],[703,818],[705,836],[704,848],[701,858],[694.6,868],[684,879],[671.7,887],[659,895.4],[646.7,902.5],[634,909],[626,914])
ONG=A([626,935],[628,956],[630,997],[633.7,1015],[635.8,1057],[639,1098],[642,1132],[643.3,1150],[640.8,1161],[633.7,1168],[621,1174.6],[606.7,1179.6],[585.8,1183.7],[560.8,1187],[531.7,1188.7],[498,1189])
YELKA_J=A([640,584],[640,604],[656,618],[668,632],[671,690],[700,690],[716,672],[716,620],[690,590])     # yelka cheti butunlay donordan (soch tolalari qolmasin)
def kat(p,k): m=np.zeros((1280,720),np.uint8); cv2.fillPoly(m,[p.astype(np.int32)],255); return cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1)))
def poli(p,blur=.6,s=4):
    m=np.zeros((1280*2,720*2),np.uint8); cv2.fillPoly(m,[np.round(p*2*16).astype(np.int32)],255,cv2.LINE_AA,4); return cv2.GaussianBlur(cv2.resize(m,(720,1280),interpolation=cv2.INTER_AREA).astype(np.float32)/255,(0,0),blur)
def yopish(L,p,ich=.8,r=5):
    """Kontur nuqtalarini eng kuchli chetga suradi, keyin ich px ichkariga oladi (soat yo'nalishidagi kontur)."""
    q=[p[0]]
    for a,b in zip(p[:-1],p[1:]): k=max(int(np.linalg.norm(b-a)//4),1); q+=[a+(b-a)*i/k for i in range(1,k+1)]
    q=np.array(q); t=np.gradient(gaussian_filter1d(q,1.5,axis=0),axis=0); t/=np.linalg.norm(t,axis=1)[:,None]; n=np.stack([-t[:,1],t[:,0]],1)          # ichkariga qaragan normal
    s=np.arange(-r-2,r+3,.5); X=q[:,None]+n[:,None]*s[None,:,None]; v=sum(np.abs(np.gradient(cv2.remap(c,X[...,0].astype(np.float32),X[...,1].astype(np.float32),cv2.INTER_LINEAR),axis=1)) for c in L); v[:,(s<-r)|(s>r)]=0
    o=s[(v*np.exp(-.5*(s/3.5)**2)).argmax(1)]; o=gaussian_filter1d(median_filter(o,9),2.5); return (q+n*(o+ich)[:,None]).astype(np.float32),o
def moslash(D,F,G):
    s=cv2.SIFT_create(6000,contrastThreshold=.02); md=np.zeros((1280,720),np.uint8); md[570:960,470:712]=255; mt=np.zeros_like(md); mt[570:980,455:705]=255; mt[cv2.dilate(G,np.ones((9,9)))>0]=0
    kd,dd=s.detectAndCompute(gr(D),md); kt,dt=s.detectAndCompute(gr(F),mt); m=[a for a,b in cv2.BFMatcher().knnMatch(dd,dt,k=2) if a.distance<.78*b.distance]
    H,_=cv2.estimateAffinePartial2D(np.float32([kd[x.queryIdx].pt for x in m]),np.float32([kt[x.trainIdx].pt for x in m]),method=cv2.RANSAC,ransacReprojThreshold=3.5,maxIters=5000); return H
def kontur(K,oxir):
    """Ko'rinib turgan yelka chizig'i: tepasi (y siljishi) va soch bilan yoqa orasidagi o'ng cheti (x siljishi)."""
    def cho(g,i): i=min(max(int(i),1),len(g)-2); a,b,c=g[i-1],g[i],g[i+1]; return i+.5*(a-c)/(a-2*b+c+1e-6)
    T,R=[],[]
    for n in range(BOSH,oxir+1):
        L=cv2.GaussianBlur(cv2.cvtColor(K[n],cv2.COLOR_BGR2LAB).astype(np.float32),(0,0),1.1); T.append([570+cho(-np.gradient(L[570:610,x,2]),(-np.gradient(L[570:610,x,2])).argmax()) for x in range(604,637,4)]); R.append([676+cho(-np.gradient(L[y,676:710,0]),(-np.gradient(L[y,676:710,0])).argmax()) for y in (655,657,659,661,663)])
    T,R=np.array(T),np.array(R); return gaussian_filter1d(np.median(T-T[0],1),1.,mode='nearest'),gaussian_filter1d(np.median(R-R[0],1),1.,mode='nearest')
def harakat(K,G,oxir):
    """Ko'rinib turgan er nuqtalarining 64-kadrdan siljishi -> har kadrga silliq maydon (niqob ostiga davom etadi)."""
    g=[gr(K[n]) for n in range(BOSH,oxir+1)]; Gk=cv2.dilate(G,np.ones((13,13))); er=A([500,575],[572,566],[600,585],[640,601],[664,612],[690,640],[700,668],[700,1280],[552,1280],[546,1262],[537,1230],[531,1190],[522,1090],[515,1010],[512,955],[500,945])
    p=np.float32([[x,y] for y in range(585,1256,7) for x in range(500,700,7) if not Gk[y,x] and cv2.pointPolygonTest(er,(float(x),float(y)),True)>4]); par=dict(winSize=(25,25),maxLevel=3,criteria=(3,40,.005))
    def lk(a,b,q): z,s,_=cv2.calcOpticalFlowPyrLK(a,b,q.reshape(-1,1,2),None,**par); r,s2,_=cv2.calcOpticalFlowPyrLK(b,a,z,None,**par); return z[:,0],(s[:,0]>0)&(s2[:,0]>0)&(np.linalg.norm(r[:,0]-q,axis=1)<.6)
    Q=[p]; ok=[np.ones(len(p),bool)]
    for i in range(1,len(g)):
        a,o=lk(g[0],g[i],p); b,o2=lk(g[i-1],g[i],Q[-1].astype(np.float32)); o2=o2&ok[-1]; bir=np.linalg.norm(a-b,axis=1)<2; Q.append(np.where((o&bir)[:,None],a,b)); ok.append((o&bir)|o2)
    _,qn=cKDTree(p).query(p,k=13); X,Y=np.meshgrid(np.arange(0,733,12,dtype=np.float32),np.arange(0,1285,12,dtype=np.float32)); M=[]
    dT,dR=kontur(K,oxir); kp=A([612,585],[624,590],[636,595],[645,598.5],[655,603],[665,608],[685,628],[693,638],[696.5,648],[698.5,656],[700.7,662],[704,671],[709,690],[716,712])
    kd=[np.array([(0,t*c) for c in (1.05,1,.65,.55,.5,.5)]+[(.7*x,.3*t),(1.05*x,0),(x,0),(x,0),(x,0),(x,0),(.8*x,0),(.5*x,0)]) for t,x in zip(dT,dR)]; kk=8*np.exp(-.5*((X.reshape(-1,1)-kp[:,0])**2+(Y.reshape(-1,1)-kp[:,1])**2)[None]/np.array([9,20,40,90.])[:,None,None]**2)
    chek=np.exp(-.5*((X.reshape(-1,1)-p[:,0])**2+(Y.reshape(-1,1)-p[:,1])**2)[None]/np.array([14,30,70,200.])[:,None,None]**2)
    for q,o,dk in zip(Q,ok,kd):
        d=q-p; w=np.where(o[qn][...,None],d[qn],np.nan)
        with np.errstate(all='ignore'):
            warnings.simplefilter('ignore'); med=np.nanmedian(w,1)
        y=o&(np.linalg.norm(d-med,axis=1)<1.6); f=np.zeros((X.size,2)); c=np.zeros(X.size); qol=np.ones(X.size)
        for k,k2 in zip(chek,kk): s=k[:,y].sum(1)+k2.sum(1); a=qol*np.clip(s/1.5,0,1); f+=a[:,None]*(k[:,y]@d[y]+k2@dk)/(s[:,None]+1e-9); c+=a; qol=qol-a
        M.append((f/(c[:,None]+1e-9)).reshape(*X.shape,2))
    M=gaussian_filter1d(np.array(M),1.1,axis=0,mode='nearest'); M-=M[0]; return [katta(m,12) for m in M]
def katta(m,q):
    """q px qadamli to'r -> har piksel (tugunlar aniq joyida)."""
    y,x=np.mgrid[0:1280,0:720].astype(np.float32); return cv2.remap(np.float32(m),x/q,y/q,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# 64-kadrda: donor (H bilan) qayerda -> aslida qayerda
JUFT=[((602,584),(598,580)),((604.6,625),(603,625)),((620,593),(620,588)),((640,600),(640,595.8)),((652,606),(652,601.5)),((666,614),(668,610)),((682,623),(684,624)),((691,640),(695,639)),((694,650),(698,649)),((698,663),(701.5,662)),((702,674),(704.5,673)),((711,700),(713,700)),((720,732),(722,732)),
 ((660,640),(658,640)),((646,680),(643,680)),((641,700),(640,701))]+[((x,y),(x,y)) for x,y in ((590,682),(610,700),(612,760),(612,820),(605,860),(548,828),(570,850),(519,881),(560,880),(515,927),(529,945),(596,958),(630,946),(660,928),(690,905),(740,880),(690,780),(660,780),(640,840))]+[
 ((502,985),(510,986)),((506,1050),(514.8,1053)),((509.3,1090),(518.6,1096)),((512.8,1130),(522.6,1139)),((516.5,1170),(526.6,1183)),((520,1205),(530,1228)),((523,1230),(543,1264)),((560,1230),(578,1264)),((600,1227),(616,1261)),((645,1217),(660,1251)),((683,1195),(697,1228)),((675,1000),(681,1003)),((677,1100),(687,1111)),((590,1050),(597,1055)),((600,1140),(610,1155))]
def k09(K,deraza,oxir):
    G=np.maximum(np.maximum(kat(PALTO,7),kat(SOCH,9)),kat(YELKA_J,1)); D=K[DON]; H=moslash(D,K[BOSH],G)
    Lab=[cv2.GaussianBlur(c.astype(np.float32),(0,0),1.1) for c in cv2.split(cv2.cvtColor(D,cv2.COLOR_BGR2LAB))]; y1,o1=yopish(Lab,YELKA,1.0,3); y2,o2=yopish(Lab,ONG,.8); Hi=cv2.invertAffineTransform(H)
    q=np.array([b for _,b in JUFT],float); p=np.array([a for a,_ in JUFT],float); X,Y=np.meshgrid(np.arange(0,729,8),np.arange(0,1289,8)); e=RBFInterpolator(q,p-q,smoothing=1.5,kernel='thin_plate_spline')(np.stack([X.ravel(),Y.ravel()],1).astype(float)).reshape(*X.shape,2)
    uy,ux=np.mgrid[0:1280,0:720].astype(np.float32); E=katta(e,8)
    old=A([564,1262.5],[555,1262.5],[548,1260.8],[542.5,1257.5],[538.6,1248],[534,1230],[530,1210],[528,1190],[526.3,1170],[522.4,1130],[518.7,1090],[514.8,1050],[511.5,1010],[509.9,980],[485,950],[475,600]); old=old+np.array([E[min(int(y),1279),int(x)] for x,y in old]); old=old@Hi[:,:2].T+Hi[:,2]; al=poli(np.r_[y1,y2[:-9],old].astype(np.float32))
    # orqa qatlam: deraza (yuqorisi), yer (pasti), o'ng oyoq
    P=deraza.astype(np.float32).copy()
    for y in range(609,1000): P[y,585:]=P[max(608-int((y-608)*.5),420),585:]
    yer=K[100][1060:1280,347:392].astype(np.float32); yer*=np.array([.98,1.02,1.05]); t=np.concatenate([yer[:,::-1],yer,yer[:,::-1],yer],1)[:,-180:]; P[1060:1280,540:720]=t; ust=cv2.resize(t[:70],(180,130),interpolation=cv2.INTER_AREA)[::-1]; P[930:1060,540:720]=ust; xr=cv2.GaussianBlur(P,(0,0),1.3); ra=np.clip((uy-560)/60,0,1)*np.clip((ux-636)/16,0,1); P=P*(1-ra[...,None])+xr*ra[...,None]; P[925:1280,540:]=cv2.GaussianBlur(P[925:1280,540:],(0,0),1.)
    oy=poli(A([500,1100],[646,1100],[647,1280],[556,1283],[552,1262],[546,1225],[540,1188],[500,1188]),1.); ran=np.float32([12,8,8])+np.clip((ux-556)/60,0,1)[...,None]*np.float32([8,6,5]); P=P*(1-oy[...,None])+ran*oy[...,None]
    M=harakat(K,G,oxir); g=cv2.GaussianBlur(G.astype(np.float32)/255,(0,0),2.2)[...,None]; koe=np.float32([.958,.968,.974]); r={}
    ich=cv2.distanceTransform((al>.5).astype(np.uint8),cv2.DIST_L2,5); rim=np.exp(-.5*(ich/5.5)**2)*(ich>0); rim=cv2.GaussianBlur(rim.astype(np.float32),(0,0),.8); rim[880:]=0; _,dR=kontur(K,oxir); nis=[]; W_={}
    for i,n in enumerate(range(BOSH,oxir+1)):
        m=M[i]; x,y=ux.copy(),uy.copy()
        for _ in range(4): d=cv2.remap(m,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); x,y=ux-d[...,0],uy-d[...,1]
        ed=cv2.remap(E,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); hx,hy=x+ed[...,0],y+ed[...,1]; dx=Hi[0,0]*hx+Hi[0,1]*hy+Hi[0,2]; dy=Hi[1,0]*hx+Hi[1,1]*hy+Hi[1,2]; dx,dy=dx.astype(np.float32),dy.astype(np.float32)
        W=cv2.remap(D,dx,dy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*koe; a=cv2.remap(al,dx,dy,cv2.INTER_LINEAR)[...,None]; rm=cv2.remap(rim,dx,dy,cv2.INTER_LINEAR)[...,None]; f=K[n].astype(np.float32); W_[n]=(W,a,rm)
        q=[(y,int(round(698.6+(y-656)*.36+dR[i]))-k) for y in range(652,663,2) for k in (3,4,5)]; nis.append(np.median([(f[y-1:y+2,x-1:x+2].mean((0,1))+4)/(W[y-1:y+2,x-1:x+2].mean((0,1))+4) for y,x in q],0))
    nis=gaussian_filter1d(np.clip(nis,.75,1.3),1.5,axis=0,mode='nearest')
    for i,n in enumerate(range(BOSH,oxir+1)): W,a,rm=W_[n]; f=K[n].astype(np.float32); W=np.minimum(W*(1+rm*(nis[i]-1)/.75),255); r[n]=np.clip(f*(1-g)+(W*a+P*(1-a))*g,0,255).round().astype(np.uint8)
    return r
