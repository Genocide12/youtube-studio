"""Запись отдельных дублей. Профиль и образец не попадают в выходные файлы."""
import sys, subprocess as sp, time, gc, re
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
from qwen_tts import Qwen3TTSModel

folder = Path(__file__).parent / "takes"
lines = (folder / (sys.argv[1]+".txt")).read_text().strip().split("\n\n")
D = Path("videos/001-time/downloads")
out = Path("output")
out.mkdir(exist_ok=True)
rate = 24000
torch.set_num_threads(2)
torch.manual_seed(517)
np.random.seed(517)
def ff(*args, capture=False):
    return sp.run(["ffmpeg","-v","error","-nostdin","-y",*map(str,args)],
                  check=True,stdout=sp.PIPE if capture else None).stdout

def source(path,begin,seconds):
    buf=ff("-ss",begin,"-i",path,"-t",seconds,"-vn","-af","highpass=f=78,lowpass=f=9600",
           "-ar",rate,"-ac",1,"-f","f32le","pipe:1",capture=True)
    return np.frombuffer(buf,np.float32).copy(),rate

def tidy(wav,sr):
    a=np.nan_to_num(np.asarray(wav,dtype=np.float32).reshape(-1))
    if sr!=rate: a=signal.resample_poly(a,rate,sr)
    a=signal.sosfilt(signal.butter(2,70,fs=rate,btype="highpass",output="sos"),a)
    # Энергия в окнах по 10 мс. Сохраняем окончания согласных.
    n=rate//100
    energy=np.sqrt(np.mean(a[:len(a)//n*n].reshape(-1,n)**2,axis=1))
    if len(energy)<25: return np.zeros(rate,dtype=np.float32)
    active=energy>max(np.percentile(energy,95)*.032,0.0007)
    idx=np.flatnonzero(active)
    if not len(idx): return np.zeros(rate,dtype=np.float32)
    start=max(0,idx[0]-5)*n
    stop=min(len(a),(idx[-1]+9)*n)
    parts=[]
    for left,right in zip(idx[:-1],idx[1:]):
        if right-left>43:
            parts.append(a[start:(left+16)*n])
            start=(right-14)*n
    parts.append(a[start:stop])
    for part in parts:
        d=min(len(part)//3,240)
        if d:
            part[:d]*=np.linspace(0,1,d)
            part[-d:]*=np.linspace(1,0,d)
    clean=np.concatenate(parts)
    rms=np.sqrt(np.mean(clean**2))
    clean=np.tanh(.135*clean/max(rms,.002))
    return clean.astype(np.float32)

print("Подготовка голоса",flush=True)
bf="avx512_bf16" in Path("/proc/cpuinfo").read_text()
model=Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cpu",dtype=torch.bfloat16 if bf else torch.float32,
    attn_implementation="sdpa")
# Тембр из живого чтения, ритм из чистой пробы. Без склейки исходной речи.
voice=model.create_voice_clone_prompt(ref_audio=source(D/"voice-test.wav",0,4.69),
     ref_text="Сколько книг? А сколько мыслей из них ты помнишь?")
original=model.create_voice_clone_prompt(ref_audio=source(D/"seneca-01.mp4",9.25,7.88),
                                         x_vector_only_mode=True)
voice[0].ref_spk_embedding=original[0].ref_spk_embedding
del original

def record(batch):
    pairs = [row.split(" ", 1) for row in batch.splitlines() if row.strip()]
    texts = [p[1] for p in pairs]
    assert all(re.fullmatch(r"[a-z0-9_-]+",p[0]) for p in pairs)
    ts = time.monotonic()
    with torch.inference_mode():
        audio,sr=model.generate_voice_clone(text=texts,language=["Russian"]*len(texts),
            voice_clone_prompt=voice,non_streaming_mode=False,
            max_new_tokens=max(75, int(max(map(len,texts))*1.55+35)),temperature=.64,top_k=32,top_p=.9,
            repetition_penalty=1.07,subtalker_temperature=.78)
    for (name,_), a in zip(pairs,audio):
        x=tidy(a,sr)
        wavfile.write(out/(name+".wav"),rate,np.int16(x*32767))
        print(name,round(len(x)/rate,2))
    print("Синтез занял",round(time.monotonic()-ts),"с.")
for batch in lines:
    record(batch)
    gc.collect()
