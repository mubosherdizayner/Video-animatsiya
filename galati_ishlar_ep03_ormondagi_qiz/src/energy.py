import subprocess, numpy as np, sys, json
def load(path, sr=16000):
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',path,'-f','f32le','-ac','1','-ar',str(sr),'-'],capture_output=True,check=True).stdout,dtype=np.float32).copy()
def env_db(a, sr=16000, hop=0.005, win=0.02):
    h=int(sr*hop); w=int(sr*win); n=(len(a)-w)//h+1
    idx=np.arange(n)[:,None]*h+np.arange(w)[None,:]
    e=np.sqrt(np.mean(a[idx]**2,axis=1)+1e-12)
    return 20*np.log10(e)
def pauses(db, hop=0.005, rel=-40, min_len=0.06):
    thr=db.max()+rel; sil=db<thr; runs=[]; i=0; n=len(sil)
    while i<n:
        if sil[i]:
            j=i
            while j<n and sil[j]: j+=1
            if (j-i)*hop>=min_len: runs.append((round(i*hop+0.01,3), round(j*hop+0.01,3)))
            i=j
        else: i+=1
    return runs
if __name__=="__main__":
    a=load(sys.argv[1]); db=env_db(a)
    for rel in (-40,):
        r=pauses(db,rel=rel); print(rel,len(r)); print(" ".join(f"{s:.2f}-{e:.2f}" for s,e in r))
