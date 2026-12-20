"""Mix original series score under dry narration.
Run: python automation/mix_music.py narration.wav mix.wav --music-out music.wav
"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
sys.path.insert(0,str(Path(__file__).parent/"seneca02"))
from score import accompaniment

def mix(voice,rate=24000):
    if rate!=24000 or voice.ndim!=1: raise ValueError("Expected mono narration at 24000 Hz")
    original=accompaniment().astype(np.float32)
    n=len(voice)
    overlap=2*rate
    track=original.copy()
    while len(track)<n:
        f=np.linspace(0,1,overlap,dtype=np.float32)
        track=np.concatenate([track[:-overlap],track[-overlap:]*(1-f)+original[:overlap]*f,original[overlap:]])
    track=track[:n]
    voice_rms=float(np.sqrt(np.mean(voice**2)))
    if not voice_rms>0: raise ValueError("Empty voice track")
    track*=voice_rms*10**(-14/20)/max(float(np.sqrt(np.mean(track**2))),1e-8)
    block=240
    e=np.sqrt(np.mean(np.pad(voice,(0,(-n)%block)).reshape(-1,block)**2,axis=1))
    active=maximum_filter1d((e>max(.008,voice_rms*.07)).astype(float),size=21)
    duck=1-.45*gaussian_filter1d(active,sigma=12)
    track*=np.interp(np.arange(n),np.arange(len(duck))*block,duck)
    track*=np.minimum(1,np.arange(n)/(rate*.35))*np.minimum(1,np.arange(n)[::-1]/(rate*1.35))
    result=voice+track
    scale=min(1.,.96/max(np.max(np.abs(result)),1e-8))
    return (result*scale).astype(np.float32),(track*scale).astype(np.float32)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("narration");p.add_argument("output");p.add_argument("--music-out")
    a=p.parse_args()
    sr,x=wavfile.read(a.narration)
    if x.dtype!=np.int16: raise ValueError("Expected 16-bit PCM WAV")
    y,m=mix(x.astype(np.float32)/32768,sr)
    wavfile.write(a.output,sr,np.int16(np.clip(y,-1,1)*32767))
    if a.music_out: wavfile.write(a.music_out,sr,np.int16(np.clip(m,-1,1)*32767))
    print("seconds:",len(x)/sr)
