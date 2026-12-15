"""Партитура ранее загруженного первого выпуска."""
def accompaniment():
    # original instrumental cue, 20 bars, D major
    import numpy as np
    from scipy.io.wavfile import write
    from scipy import signal
    rng=np.random.default_rng(116)
    sr=24000
    n=72*sr
    s=np.zeros((n,2))
    def put(tone,pos,pan,gain):
     i=int(sr*pos)
     if 0<=i<n:
      z=tone[:n-i]*gain
      s[i:i+len(z),0]+=z*np.sqrt(1-pan)
      s[i:i+len(z),1]+=z*np.sqrt(1+pan)
    def tone(midi,pos,level,pan,soft=False):
     f=440*2**((midi-69)/12)
     t=np.arange(sr*(6 if soft else 4))/sr
     a=2*np.pi*f*t
     z=np.zeros_like(t)
     if soft:
      env=np.sin(np.minimum(1,t/1.45)*np.pi/2)**2*np.sin(np.minimum(1,(6-t)/2.75)*np.pi/2)**2
      for k in (1,2,3,4):
       for j in [-1,1]:
        z+=np.sin(a*k*(1+j*0.0016)+.16*np.sin(t*7*k)+rng.random()*6.28)/k**2.1
      put(z*env,pos,pan,level*.20)
     else:
      for k in range(1,9):
       harmonic=np.sin(k*np.pi*.23)/k**1.25
       z+=np.sin(a*k*(1+.00004*k*k)+k*.06*(1-np.exp(-t*14)))*harmonic*np.exp(-t*(.9+.38*k)*np.sqrt(f/330))
      z=z*(1-np.exp(-t*190))*np.minimum(1,(4-t)*2)
      put(z,pos,pan,level)
    chords=[[38,50,57,61,66],[45,52,57,61,64],[35,47,54,62,66],[43,50,57,59,62],[38,50,57,62,66],[42,49,57,61,64],[43,50,55,59,62],[45,52,57,62,64],[35,47,54,59,62],[43,50,57,59,62],[38,50,57,62,66],[45,52,57,61,64],[35,47,54,62,66],[43,50,55,59,62],[38,50,57,61,66],[40,52,55,59,64],[43,50,57,59,62],[45,52,57,62,64],[38,50,57,62,66],[38,50,57,62,66]]
    for b,ch in enumerate(chords):
     start=b*3.6
     for k,note in enumerate(ch):tone(note,start,0.35 if k<3 else .22,[-.08,.12,-.45,.38,.55][k],True)
     patterns=[[1,2,4,3],[2,4,2],[1,3,4,2,3],[1,2,3]]
     pat=patterns[b%4]
     if b in [8,9,16,17]:pat=[1,3]
     if b==19:pat=[]
     for k,key in enumerate(pat):
      at=start+[0,.46,1.35,2.25,2.71][k]+rng.uniform(.01,.04)
      tone(ch[key],at,rng.uniform(.25,.42),rng.uniform(-.45,.45))
    for beat,note,level in [(0,69,.65),(1.5,66,.47),(3,64,.28),(5,61,.38),(7.5,64,.23),(10,66,.37),(12,69,.41),(14,71,.34),(15,69,.32),(18,66,.5),(22,64,.38),(25,62,.42),(27.5,59,.22),(29,64,.5),(31,61,.32),(34,62,.36),(39,64,.29),(41,69,.38),(42.5,66,.31),(45,64,.36),(46,61,.34),(49,62,.51),(52,59,.41),(53.5,62,.28),(55,64,.33),(56,66,.5),(58,69,.33),(60,71,.36),(63,67,.23),(66,62,.34),(71,64,.19),(72,69,.5),(73.5,66,.38),(74.5,64,.32),(76,62,.56),(76.04,69,.27),(76.07,74,.15)]:
     tone(note,.02+beat*.9,level,.12*np.sin(beat))
    for c in [0,1]:
     t=np.arange(3*sr)/sr
     ir=rng.standard_normal(len(t))*np.exp(-t*2.7)*(1-np.exp(-t*14))
     ir=signal.sosfilt(signal.butter(2,3400,fs=sr,output='sos'),ir)
     ir/=np.linalg.norm(ir)
     s[:,c]+=.35*signal.fftconvolve(s[:,c],ir)[:n]
     s[:,c]=signal.sosfilt(signal.butter(2,69,fs=sr,btype='highpass',output='sos'),s[:,c])
    s*=np.interp(np.arange(n)/sr,[0,.15,4,28,30.5,32.8,34.4,36,55,60,63,64.7,66.4,68,70.6,72],[.15,1.25,.95,.9,.8,.42,.3,.85,.98,.85,.72,1.25,1.03,.86,.92,0])[:,None]
    return (s*26000/np.max(np.abs(s))).astype(np.int16).mean(axis=1)/32768.
