import numpy as np, json, sys
S=sys.argv[1]
v=np.fromfile(S+'/stem_voice.f32',np.float32).reshape(-1,2)[:,0]; s=np.fromfile(S+'/stem_sfx.f32',np.float32).reshape(-1,2).mean(1)
tl=json.load(open(S+'/timeline.json'))
m=np.zeros(len(v),bool)
for w in tl['words']: m[int(w['t']*48000):int(w['t_end']*48000)]=True
worst=99
for sc in tl['scenes']:
    a,b=int(sc['start']*48000),int(sc['end']*48000); mm=m[a:b]
    if mm.any():
        rv=20*np.log10(np.sqrt(np.mean(v[a:b][mm]**2))+1e-9); rs=20*np.log10(np.sqrt(np.mean(s[a:b][mm]**2))+1e-9); worst=min(worst,rv-rs)
        print(f"scene {sc['id']:>2}: voice(speech) {rv:6.1f}  sfx under speech {rs:6.1f}  diff {rv-rs:5.1f} dB")
    else: print(f"scene {sc['id']:>2}: sound-only, sfx rms {20*np.log10(np.sqrt(np.mean(s[a:b]**2))+1e-9):6.1f}")
print("min voice-over-sfx margin under speech:", round(worst,1), "dB")
