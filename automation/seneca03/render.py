#!/usr/bin/env python3
"""Assemble Seneca III from the existing 28 frames and voice takes."""
import pathlib, subprocess, math, textwrap, sys
import numpy as np
from scipy.io import wavfile
from scipy import signal
from PIL import Image
sys.path.insert(0,str(pathlib.Path("automation/seneca02").resolve()))
from score import accompaniment
P=pathlib.Path
D=P("videos/003-friendship")
O=D/"downloads"
W=P("output/seneca03")
W.mkdir(parents=True,exist_ok=True)
O.mkdir(exist_ok=True)
FPS=30
SR=24000
# Each entry: recorded take, exact spoken text, corresponding frames.
rows=[
("a2","А кто принёс мне твоё письмо?",[2]),
("b1","Ну да, мой друг!",[3]),
("c2","А что ты пишешь во второй строчке?",[4,5]),
("d2","Только ты ему ничего не рассказывай.",[6]),
("e2","Ну, письмо-то он донёс!",[7,8]),
("f2","Вот тебе и загадка из третьего письма.",[9]),
("g2","Ему доверили письмо. А то, что в нём, нет.",[10,11,12]),
("h2","Сенека советует сначала присмотреться к человеку.",[13,14]),
("i2","А уж если выбрал друга, говори с ним так же свободно, как с самим собой.",[15,16]),
("j2","Вот представь, ты написал книгу.",[17,18]),
("k2","Кому ты её покажешь?",[19]),
("l3","А кому покажешь первую страницу, где всё зачёркнуто?",[20]),
("m2","Кстати, я тоже пишу книгу.",[21]),
("n2","А мне дашь почитать?",[22]),
("o2","Я за этим и пришёл!",[23]),
("p4","Ты что, уже десять книг написал?",[24,25]),
("q4","Нет, это десять вариантов первой строчки!",[26]),
("r1","Отправь это видео тому, кому покажешь черновик.",[27,28]),
]
assert [1]+[f for _,_,fs in rows for f in fs]==list(range(1,29))
def ff(*args):
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-y",*map(str,args)],check=True)
def stamp(n):
    ms=round(n*1000/FPS)
    h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"
def take(key):
    matches=list(P("takes").rglob(key+".wav"))
    if len(matches)!=1: raise RuntimeError(f"{key}: {matches}")
    sr,a=wavfile.read(matches[0])
    if a.ndim>1: a=a.astype(np.float32).mean(axis=1)
    if np.issubdtype(a.dtype,np.integer): a=a.astype(np.float32)/max(abs(np.iinfo(a.dtype).min),np.iinfo(a.dtype).max)
    else: a=a.astype(np.float32)
    if sr!=SR: a=signal.resample_poly(a,SR,sr)
    return np.nan_to_num(a)
def caption(s): return "\n".join(textwrap.wrap(s,width=29,break_long_words=False,break_on_hyphens=False))
def clip(frame,n,txt,idx,intro=False):
    src=D/"frames"/f"{frame:02}.jpg"
    with Image.open(src) as im: im.verify()
    label=W/f"caption-{idx:02}.txt"
    label.write_text(txt,encoding="utf-8")
    out=W/f"clip-{idx:02}.mp4"
    z=f"1.015+0.055*on/{max(1,n-1)}" if frame%2 else f"1.07-0.055*on/{max(1,n-1)}"
    y="(h-text_h)/2" if intro else "h*0.76-text_h/2"
    font="DejaVuSerif-Bold.ttf" if intro else "DejaVuSans-Bold.ttf"
    fs=66 if intro else 54
    vf=("scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,"
        f"zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={n}:s=1080x1920:fps=30,"
        f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/{font}:textfile={label}:"
        f"fontsize={fs}:fontcolor=white:borderw=3:bordercolor=black@0.85:shadowx=2:shadowy=3:"
        f"line_spacing=12:x=(w-text_w)/2:y={y},setsar=1")
    ff("-filter_threads",2,"-i",src,"-vf",vf,"-frames:v",n,"-an","-c:v","libx264","-preset","veryfast","-crf",21,"-threads",2,"-pix_fmt","yuv420p",out)
    return out
parts=[]; audio=[]; subs=[]; timeline=[]; pos=0; k=0
def silence(frames): return np.zeros(frames*SR//FPS,dtype=np.float32)
intro=48
parts.append(clip(1,intro,"СЕНЕКА\nПисьмо III к Луцилию\nО дружбе",k,True))
audio.append(silence(intro));pos+=intro;k+=1
for key,spoken,frames in rows:
    a=take(key)
    # Preserve the recording in full. Add a short natural pause between lines.
    n=max(math.ceil(len(a)*FPS/SR)+6, len(frames)*24)
    audio.append(np.pad(a,(0,n*SR//FPS-len(a))))
    end=pos+math.ceil(len(a)*FPS/SR)
    subs.append(f"{len(subs)+1}\n{stamp(pos)} --> {stamp(end)}\n{caption(spoken)}\n")
    timeline.append(f"| {stamp(pos)[:8]} | {', '.join(f'{f:02}' for f in frames)} | {spoken} |")
    for j,f in enumerate(frames):
        count=(j+1)*n//len(frames)-j*n//len(frames)
        parts.append(clip(f,count,caption(spoken),k));k+=1
    pos+=n
# Hold the last image as the call-to-action without abruptly cutting the sound.
tail=24
parts.append(clip(28,tail,"Философия вне времени",k))
audio.append(silence(tail));pos+=tail
voice=np.concatenate(audio)
assert len(voice)==pos*SR//FPS
wavfile.write(W/"voice.wav",SR,np.int16(np.clip(voice,-1,1)*32767))
m=accompaniment()
m=np.tile(m,math.ceil(len(voice)/len(m)))[:len(voice)]
fade=np.minimum(1,np.arange(len(voice))/(SR*.45))*np.minimum(1,np.arange(len(voice))[::-1]/(SR*.9))
mix=np.tanh(voice*1.12+m*.10*fade)
wavfile.write(W/"mix.wav",SR,np.int16(np.clip(mix,-1,1)*32767))
manifest=W/"concat.txt"
manifest.write_text("\n".join("file '"+x.resolve().as_posix()+"'" for x in parts)+"\n")
ff("-f","concat","-safe",0,"-i",manifest,"-i",W/"mix.wav","-map","0:v:0","-map","1:a:0","-c:v","copy","-c:a","aac","-b:a","160k","-movflags","+faststart",O/"seneca-03-final.mp4")
ff("-i",W/"voice.wav","-c:a","aac","-b:a","128k",O/"seneca-03-voice.m4a")
(O/"seneca-03.srt").write_text("\n".join(subs),encoding="utf-8")
(D/"storyboard.md").write_text("# Письмо III · Монтажная раскадровка\n\n| Начало | Кадры | Озвучка |\n|---|---|---|\n"+"\n".join(timeline)+"\n",encoding="utf-8")
print(f"Rendered {pos/FPS:.2f} seconds, {len(parts)} shots",flush=True)
