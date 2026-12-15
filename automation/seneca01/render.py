"""Письмо I. Синтез речи автора и монтаж. Образцы голоса остаются на машине сборки."""
from pathlib import Path
import math, json, os, re, subprocess as sp, tempfile, time, gc, difflib
import torch
import numpy as np
from scipy import signal
from scipy.io import wavfile
from qwen_tts import Qwen3TTSModel
from faster_whisper import WhisperModel

MEDIA = Path("videos/001-time")
D = MEDIA / "downloads"
OUT = Path("output/seneca-01-synth.mp4")
OUT.parent.mkdir(exist_ok=True)
tmp = tempfile.TemporaryDirectory()
work = Path(tmp.name)
rate = 24000
fps = 30
torch.set_num_threads(2)
torch.manual_seed(163)
np.random.seed(163)
# Порядок смысловых планов, короткие фразы, пауза после фразы.
units = [
    ([1, 2], "Представь,|что каждое утро|тебе дают|двадцать четыре часа.", .28),
    ([3], "И всё, что ты|не использовал,|исчезает навсегда.", .42),
    ([4, 5, 6, 7], "Почти две тысячи|лет назад|Сенека написал|своему другу|Луцилию|письмо о времени.", .38),
    ([8], "Он заметил|странную вещь.", .26),
    ([9, 10, 11, 2], "Люди берегут деньги,|защищают|своё имущество,|но совершенно|спокойно позволяют|отнимать у себя|часы и дни.", .40),
    ([12, 3], "Деньги можно|заработать снова.|Время — никогда.", .56),
    ([13, 14, 15], "Мы ждём выходных,|откладываем мечты,|обещаем себе|начать жить завтра.", .28),
    ([16, 13], "Но пока мы ждём|подходящего момента,|жизнь уже проходит.", .46),
    ([5, 17, 18], "Сенека предлагает|простую вещь:|не отдавай|завтрашнему дню то,|что можешь|прожить сегодня.", .55),
    ([19], "А теперь вспомни|свой день.", .44),
    ([19, 20], "Сколько времени|ты потратил на то,|что действительно|важно для тебя?", .85),
    ([7, 1], "Это первое письмо|Сенеки к Луцилию.|И только начало.", .46),
]
# Индексы начала нового плана внутри реплики.
cues = [[0,2],[0],[0,2,3,5],[0],[0,1,3,6],[0,2],[0,1,2],[0,2],[0,2,4],[0],[0,2],[0,2]]
text = [x[1].replace("|"," ") for x in units]
assert all(len(shots)==len(cues[i]) for i,(shots,_,_) in enumerate(units))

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
print("Голос подготовлен, синтез 12 фраз")
def generate(ids, temp):
    texts=[text[i] for i in ids]
    cap=max(88,int(max(map(len,texts))*1.55+35))
    ts=time.monotonic()
    with torch.inference_mode():
        audio,sr=model.generate_voice_clone(text=texts,language=["Russian"]*len(ids),
            voice_clone_prompt=voice,non_streaming_mode=False,
            max_new_tokens=cap,temperature=temp,top_k=32,top_p=.9,
            repetition_penalty=1.07,subtalker_temperature=.78)
    print("Синтез", [i+1 for i in ids], "за",round(time.monotonic()-ts),"с",flush=True)
    return {i:tidy(a,sr) for i,a in zip(ids,audio)}

wavs={}
for ids in ([0,1,5,11],[2,4,8],[6,7,10],[3,9]):
    wavs.update(generate(ids,.64))
    gc.collect()

def words(v):
    return re.findall("[а-я0-9]+",v.lower().replace("ё","е").replace("24","двадцать четыре").replace("2000","две тысячи"))
asr=WhisperModel("base",device="cpu",compute_type="int8",cpu_threads=2)
def judge(i,a):
    segments,_=asr.transcribe(signal.resample_poly(a,2,3).astype(np.float32),language="ru",
                             beam_size=3,word_timestamps=True,condition_on_previous_text=False,
                             initial_prompt="Рим. Сенека. Луцилий. Письма. Философия.")
    ws=[w for seg in segments for w in (seg.words or [])]
    heard=" ".join(w.word for w in ws)
    quality=difflib.SequenceMatcher(None,"".join(words(text[i])),"".join(words(heard))).ratio()
    print(f"Проверка {i+1:02d}: {quality:.2f} {len(a)/rate:.2f} с. {heard}",flush=True)
    return quality,ws
reviews=[judge(i,wavs[i]) for i in range(len(units))]
retry=[i for i,(q,ws) in enumerate(reviews) if q<.90 or len(wavs[i])<rate*len(text[i])*.036]
for j in range(0,len(retry),3):
    for i,candidate in generate(retry[j:j+3],.50).items():
        check=judge(i,candidate)
        if check[0]>reviews[i][0]: wavs[i],reviews[i]=candidate,check
if any(q<.62 for q,_ in reviews):
    raise ValueError("Перегенерировать неточную реплику")
del model,asr,voice
gc.collect()

def group_starts(i,groups,duration):
    # Привязка каждой фразы к распознанным словам с ограничением скачков.
    expected=words(text[i])
    observed=[]; times=[]
    for w in reviews[i][1]:
        for token in words(w.word):
            observed.append(token); times.append(w.start)
    matches=difflib.SequenceMatcher(None,expected,observed).get_matching_blocks()
    mapping={a+n:times[b+n] for a,b,l in matches for n in range(l)}
    lengths=np.array([max(2,len(g)) for g in groups],float)
    ideal=np.cumsum(lengths)*duration/lengths.sum()
    starts=[0.]
    minspan=min(.60,duration*.72/len(groups))
    for k in range(1,len(groups)):
        count=len(words(" ".join(groups[:k])))
        t=ideal[k-1]
        if count in mapping and abs(mapping[count]-t)<.95: t=mapping[count]
        starts.append(float(np.clip(t,starts[-1]+minspan,duration-(len(groups)-k)*minspan)))
    return starts

def ts(t):
    cs=round(t*100)
    return f"0:{cs//6000:02d}:{cs//100%60:02d}.{cs%100:02d}"
events=[]
shots=[]
parts=[np.zeros(round(.17*rate))]
pos=.17
for i,(ids,phrase,gap) in enumerate(units):
    audio=wavs[i]
    duration=len(audio)/rate
    groups=phrase.split("|")
    stamps=group_starts(i,groups,duration)
    for k,g in enumerate(groups):
        start=pos+stamps[k]
        end=pos+(stamps[k+1] if k+1<len(stamps) else duration+min(gap,.30))
        wrapped=g
        if len(g)>14 and " " in g:
            breaks=[j for j,c in enumerate(g) if c==" "]
            cut=min(breaks,key=lambda j: abs(j-len(g)/2))
            wrapped=g[:cut]+r"\N"+g[cut+1:]
        wrapped=wrapped.replace(r"двадцать\Nчетыре часа.","24 часа.").replace(r"двадцать четыре\Nчаса.","24 часа.")
        accent=any(s in g.lower() for s in ("время —","сегодня","важно для тебя","24 часа","двадцать четыре","начало."))
        tag=r"{\fad(45,50)\blur0.6"+(r"\1c&H8FDDFF&" if accent else "")+"}"
        events.append(f"Dialogue: 0,{ts(start)},{ts(end)},Body,,0,0,0,,{tag}{wrapped}")
    for c,idx in zip(cues[i],ids):
        shots.append((round((pos+stamps[c])*fps) if shots else 0,idx))
    parts.extend([audio,np.zeros(round(gap*rate))])
    pos+=duration+gap
voice_audio=np.concatenate(parts)
frames=math.ceil(len(voice_audio)*fps/rate)
length=frames/fps
shots.append((frames,0))
header="""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Body,DejaVu Serif,85,&H00F6FCFF,&H0091DCFF,&H00111B22,&H88111418,-1,0,0,0,100,100,0,0,1,4,3,2,58,125,530,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
(work/"voice.ass").write_text(header+"\n".join(events)+"\n")
# Негромкий оригинальный струнный аккомпанемент, без звука исходного MP4.
n=int(round(length*rate))
music=np.zeros(n)
for bar,t0 in enumerate(np.arange(.03,length,3.54)):
    chord=[[50,57,62,66,69],[45,52,61,64,69],[47,54,59,62,66],[43,50,59,62,67]][bar%4]
    for j,key in enumerate([0,2,3,1,4,2]):
        ix=round(rate*(t0+[0,.43,.89,1.76,2.25,2.69][j]))
        if ix>=n: continue
        t=np.arange(min(n-ix,3*rate))/rate
        f=440*2**((chord[key]-69)/12)
        a=2*np.pi*t*f
        sound=np.sin(a)+.21*np.sin(2.001*a)*np.exp(-3*t)+.06*np.sin(3.003*a)
        music[ix:ix+len(t)]+=sound*np.exp(-1.6*t)*(1-np.exp(-65*t))*(.7 if j==4 else 1)
music*=.014/max(1e-6,np.sqrt(np.mean(music**2)))
music*=np.minimum(1,np.arange(n)[::-1]/(rate*1.25))
mix=music.copy()
mix[:len(voice_audio)]+=voice_audio
wavfile.write(work/"mix.wav",rate,np.int16(np.clip(mix,-.97,.97)*32767))
print("Монтаж",frames,"кадров,",round(length,2),"с")
clips=[]
for i,((start,idx),(end,_)) in enumerate(zip(shots,shots[1:])):
    count=end-start
    assert count>0
    file=next((MEDIA/"frames").glob(f"{idx:02d}-*.jpg"))
    z=f"1+0.052*on/{count}" if i%2==0 else f"1.052-0.052*on/{count}"
    vf=(f"scale=3240:5760:flags=bicubic,zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih*.35-ih*.35/zoom':"
        f"d={count}:s=1080x1920:fps={fps},setsar=1,format=yuv420p")
    path=work/f"clip{i:02}.mp4"
    ff("-i",file,"-vf",vf,"-frames:v",count,"-an","-threads",2,"-c:v","libx264","-preset","ultrafast","-crf",14,path)
    clips.append("file '"+path.name+"'")
(work/"cuts.txt").write_text("\n".join(clips)+"\n")
maxrate=min(6500,int(350000/length))
ff("-f","concat","-safe","0","-i",work/"cuts.txt","-i",work/"mix.wav",
   "-vf","ass="+str(work/"voice.ass"),"-c:v","libx264","-preset","veryfast","-threads",2,
   "-crf",18,"-maxrate",f"{maxrate}k","-bufsize",f"{maxrate*2}k","-pix_fmt","yuv420p",
   "-af","loudnorm=I=-16:LRA=7:TP=-2.5","-ar",48000,"-c:a","aac","-b:a","160k",
   "-movflags","+faststart","-t",length,OUT)
info=json.loads(sp.check_output(["ffprobe","-v","error","-show_entries",
         "stream=codec_type,width,height,duration,codec_name","-of","json",str(OUT)]))
print(info, OUT.stat().st_size)
v,a=info["streams"]
assert (v["width"],v["height"])==(1080,1920)
assert a["codec_type"]=="audio" and abs(float(a["duration"])-float(v["duration"]))<.13
assert 32<length<110
ff("-xerror","-i",OUT,"-f","null","-")
print("Готово",flush=True)
