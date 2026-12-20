"""Recover the actual episode II soundtrack from its final mix and dry narration.
Do not declare a residual clean just because the extraction ran.
"""
from pathlib import Path
import json, subprocess as sp, sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

sr=24000
root=Path("videos/002-reading/downloads")
out=Path("episode2-music-review");out.mkdir(exist_ok=True)
def decode(p):
    data=sp.check_output(["ffmpeg","-v","error","-i",str(p),"-map","0:a:0","-ar",str(sr),"-ac","1","-f","f32le","-"])
    return np.frombuffer(data,np.float32).copy()
def align(x,y):
    # Align a reference y to mixed x, accounting for AAC delay and intro offset.
    c=signal.correlate(x,y,mode="full",method="fft")
    lags=signal.correlation_lags(len(x),len(y),mode="full")
    lag=int(lags[np.argmax(np.abs(c))])
    z=np.zeros_like(x)
    a=max(lag,0);b=max(-lag,0);n=min(len(x)-a,len(y)-b)
    if n<=0:raise ValueError("No audio overlap")
    z[a:a+n]=y[b:b+n]
    return z,lag

mixed=decode(root/"seneca-02-final.mp4")
dry=decode(root/"seneca-02-voice.m4a")
voice,lag=align(mixed,dry)
# Fit gain only in speech-active windows; do not normalize the two sources separately.
block=sr//10
ener=np.sqrt(np.mean(np.pad(voice,(0,(-len(voice))%block)).reshape(-1,block)**2,axis=1))
active=np.repeat(ener>max(.008,np.percentile(ener,75)*.3),block)[:len(voice)]
if active.sum()<sr:raise ValueError("Not enough aligned speech")
gain=float(np.dot(mixed[active],voice[active])/np.dot(voice[active],voice[active]))
corr=float(np.corrcoef(mixed[active],voice[active])[0,1])
residual=mixed-gain*voice
sys.path.insert(0,str(Path("automation/seneca02").resolve()))
from score import accompaniment
score=accompaniment().astype(np.float32)
# If the original score matches the residual, prefer clean exact generated music over subtraction noise.
score_aligned,score_lag=align(residual,score)
valid=(np.abs(score_aligned)>1e-4)&~active
if valid.sum()<sr:valid=np.abs(score_aligned)>1e-4
score_corr=float(np.corrcoef(residual[valid],score_aligned[valid])[0,1]) if valid.sum()>sr else 0.
score_gain=float(np.dot(residual[valid],score_aligned[valid])/max(np.dot(score_aligned[valid],score_aligned[valid]),1e-12)) if valid.any() else 0.
# Use an unmodified exact score only if it is demonstrably the soundtrack.
matched=bool(corr>.90 and score_corr>.92 and score_gain>0)
def save(name,x):
    wavfile.write(out/name,sr,np.int16(np.clip(x,-1,1)*32767))
save("episode2-residual-unverified.wav",residual)
if matched:save("episode2-score-verified.wav",score)
report={"source":"videos/002-reading/downloads/seneca-02-final.mp4","dry":"videos/002-reading/downloads/seneca-02-voice.m4a","mixed_seconds":len(mixed)/sr,"dry_seconds":len(dry)/sr,"speech_offset_samples":lag,"speech_gain":gain,"speech_correlation":corr,"residual_score_correlation":score_corr,"score_offset_samples":score_lag,"score_gain":score_gain,"same_score_verified":matched,"manual_listening_required":True,"note":"Residual may contain speech leakage or codec artifacts. Use clean score only if verified; otherwise obtain original instrumental or verify separated audio on listening. Never silently substitute music."}
(out/"report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
