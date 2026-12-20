#!/usr/bin/env python3
"""Episode IV Russian-only private-review artifact; no publishing endpoints."""
import sys, os, re, json, math, shutil, subprocess as sp, unicodedata, textwrap
from pathlib import Path
import numpy as np
from scipy.io import wavfile

P=Path
FPS=30
SR=24000
ROOT=P("videos/004-mortality")
WORK=P("work04")
OUT=P("review04")
A="videos/001-time/frames/"
B="videos/002-reading/frames/"
C="videos/003-friendship/frames/"
# Dialogue is an original illustrative framing; the source quotation is marked.
ROWS=[
 ("Луцилий, ты опять думаешь о будущем?", [C+"14.jpg",B+"05.jpg"],"narrator"),
 ("Да. А вдруг что-нибудь случится?", [B+"05.jpg"],"question"),
 ("А настоящее ты когда собираешься жить?", [C+"14.jpg",C+"13.jpg"],"seneca"),
 ("В четвёртом письме Сенека просит Луцилия не останавливаться на пути к спокойствию души.", [A+"05-seneca.jpg",A+"06-reed.jpg"],"narrator"),
 ("Он напоминает, как тот впервые надел взрослую тогу. Мы взрослеем, а детские страхи остаются.", [C+"13.jpg",A+"08-lucilius.jpg"],"narrator"),
 ("Мы боимся не только реальных опасностей, но и того, что сами себе вообразили.", [B+"05.jpg",A+"15-wait.jpg"],"reflection"),
 ("Страх перед последним часом может лишить нас покоя во все остальные часы.", [A+"02-sundial.jpg",B+"14.jpg"],"reflection"),
 ("Сделай же свою жизнь приятной, оставив всякую тревогу о ней.", [C+"05.jpg",A+"20-face.jpg"],"seneca"),
 ("Сенека сравнивает судьбу с морем. Сейчас оно спокойно, а в следующий миг может начаться буря.", [A+"16-ship.jpg",A+"16-ship.jpg"],"narrator"),
 ("Ни деньги, ни высокое положение не защищают от всех неожиданностей.", [A+"09-denarii.jpg",A+"10-chest.jpg"],"reflection"),
 ("Цени то, что у тебя есть, но не позволяй страху потерять это отравлять настоящее.", [C+"28.jpg",B+"14.jpg"],"reflection"),
 ("В конце письма Сенека вспоминает мысль Эпикура: простая жизнь тоже может быть богатой.", [A+"05-seneca.jpg",B+"07.jpg"],"narrator"),
 ("Природе нужно немного. Не испытывать голода, жажды и холода.", [B+"09.jpg",A+"03-water.jpg",C+"13.jpg"],"reflection"),
 ("Но сколько сил мы тратим на то, без чего вполне могли бы обойтись?", [A+"10-chest.jpg",B+"05.jpg"],"question"),
 ("Не откладывай жизнь на тот день, когда у тебя будет всё. Живи сегодня.", [A+"01-morning.jpg",C+"28.jpg"],"reflection"),
 ("Ну что, Луцилий, завтра начнём жить?", [C+"14.jpg"],"question"),
 ("Нет, давай сегодня!", [C+"23.jpg",C+"13.jpg"],"narrator"),
 ("Вечную жизнь не обещаем. Но ещё одно мудрое письмо — вполне.", [B+"18.jpg",A+"20-face.jpg"],"narrator"),
 ("Лайк за жизнь! И подписывайся на канал.", [],"narrator"),
]
def ff(*args, capture=False):
    return sp.run(["ffmpeg","-hide_banner","-v","error","-nostdin","-y",*map(str,args)],
                  check=True,stdout=sp.PIPE if capture else None).stdout
def probe(p):
    return json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)]))
def words(t):
    t=unicodedata.normalize("NFD",t.lower().replace("ё","е"))
    t="".join(c for c in t if unicodedata.category(c)!="Mn")
    return re.findall(r"[а-яa-z0-9]+",t)
def wer(a,b):
    a,b=words(a),words(b); row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1): nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]/max(1,len(a))
def transcribe(asr,p):
    ss,_=asr.transcribe(str(p),language="ru",beam_size=3,condition_on_previous_text=False,temperature=0,word_timestamps=True)
    ss=list(ss)
    return " ".join(s.text.strip() for s in ss),[dict(word=w.word,start=w.start,end=w.end) for s in ss for w in (s.words or [])]
def record(part):
    from faster_whisper import WhisperModel
    folder=P("automation/seneca02")
    src=(folder/"record.py").read_text()
    # The original voice prompt, audio reference, score subtraction and seed are untouched.
    src=src.replace("if right-left>43:","if right-left>1000000:")
    src=src.replace("non_streaming_mode=False","non_streaming_mode=True")
    src=src.replace("max(75, int(max(map(len,texts))*1.55+35))","max(120, int(max(map(len,texts))*2.3+70))")
    src=src.replace("temperature=.74","temperature=.62").replace("subtalker_temperature=.78","subtalker_temperature=.70")
    marker='        wavfile.write(out/(name+".wav"),rate,np.int16(x*32767))'
    assert marker in src
    check=[
        "        scores=[]",
        "        if len(x)>=rate//2:",
        "            windows=[x]",
        "            if len(x)>2*rate:",
        "                windows += [x[j:j+2*rate] for j in range(0,len(x)-2*rate+1,rate)]",
        "                windows.append(x[-int(1.5*rate):])",
        "            for window in windows:",
        "                try:",
        "                    prompt=model.create_voice_clone_prompt(ref_audio=(window.astype(np.float32),rate),x_vector_only_mode=True)",
        "                    emb=prompt[0].ref_spk_embedding.detach().float().reshape(1,-1).cpu()",
        "                    ref=voice[0].ref_spk_embedding.detach().float().reshape(1,-1).cpu()",
        "                    scores.append(float(torch.nn.functional.cosine_similarity(emb,ref).item()))",
        "                except Exception as e:",
        "                    print('Speaker check unavailable',name,str(e),flush=True);scores=[];break",
        "        np.save(out/(name+'.speaker.npy'),np.asarray(scores,dtype=np.float32))",
    ]
    src=src.replace(marker,marker+"\n"+"\n".join(check))
    compile(src,"record04_draft.py","exec")
    runner=folder/"record04_draft.py"; runner.write_text(src)
    indices=list(range(part,len(ROWS),4))
    batches=[]
    for i in indices:
        t=ROWS[i][0]
        variant=t.replace(" — ",". ").replace("Сенека","Се́нека").replace("Луцилий","Луци́лий").replace("Луцилия","Луци́лия").replace("Эпикура","Эпику́ра")
        if i==len(ROWS)-1: variant=t.replace("И подписывайся","И подписывайся")
        batches.append(f"g{i:02d}v0 {t}\ng{i:02d}v1 {variant}")
    (folder/"takes"/"episode04_draft.txt").write_text("\n\n".join(batches),encoding="utf-8")
    sp.run([sys.executable,str(runner),"episode04_draft"],check=True)
    asr=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2)
    dest=P("voice-part");dest.mkdir(exist_ok=True)
    report=[]
    for i in indices:
        t=ROWS[i][0]; candidates=[]
        for v in range(2):
            p=P("output")/f"g{i:02d}v{v}.wav"
            sr,x=wavfile.read(p)
            if sr!=SR or len(x)<SR*.3 or not np.isfinite(x).all() or np.max(np.abs(x.astype(np.float32)))<150: continue
            transcript,stamps=transcribe(asr,p)
            sim=np.load(p.with_suffix(".speaker.npy"))
            full=float(sim[0]) if len(sim) else -1.
            minimum=float(np.min(sim)) if len(sim) else -1.
            info=dict(take=v,transcript=transcript,word_error=wer(t,transcript),similarity=full,minimum_similarity=minimum,duration=len(x)/sr,words=stamps)
            ok=info["word_error"]==0 and full>=.90 and minimum>=.85
            # A flagged take remains useful only for human review, never automatic publishing.
            candidates.append((not ok,info["word_error"],-minimum,-full,v,p,info))
        if not candidates: raise RuntimeError(f"No usable recording for {i}: {t}")
        chosen=min(candidates,key=lambda x:x[:5]); info=chosen[-1]
        shutil.copy2(chosen[-2],dest/f"g{i:02d}.wav")
        report.append(dict(index=i,text=t,role=ROWS[i][2],needs_listening=chosen[0],selected=info,all_takes=[x[-1] for x in candidates]))
    (dest/f"manifest-{part}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("Voice part",part,"complete, groups",indices,flush=True)

def stamp(fr):
    ms=round(fr*1000/FPS);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

def render():
    from faster_whisper import WhisperModel
    WORK.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    voice=P("voice-all")
    reports={}
    for file in voice.glob("manifest-*.json"):
        for r in json.loads(file.read_text()): reports[r["index"]]=r
    assert sorted(reports)==list(range(len(ROWS))),sorted(reports)
    parts=[]; chunks=[]; timeline=[]; subs=[]; pos=0
    def silence(n): return np.zeros(n*SR//FPS,np.float32)
    def clip(src,n,idx,intro=False,storm=False):
        assert P(src).is_file(),src
        out=WORK/f"clip-{idx:03d}.mp4"
        z=f"1.015+0.075*on/{max(1,n-1)}" if idx%2==0 else f"1.09-0.075*on/{max(1,n-1)}"
        vf=("scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,"
            f"zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={n}:s=1080x1920:fps=30,setsar=1")
        if storm:
            vf+=",eq=brightness=-0.16:saturation=0.52:contrast=1.15"
        if intro:
            title=WORK/"title.txt";title.write_text("СЕНЕКА\nПисьмо IV к Луцилию\nО страхе смерти")
            vf+=f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf:textfile={title}:fontcolor=white:fontsize=66:borderw=3:bordercolor=black@0.85:shadowx=2:shadowy=3:line_spacing=12:x=(w-text_w)/2:y=(h-text_h)/2"
        ff("-filter_threads",2,"-i",src,"-vf",vf,"-frames:v",n,"-an","-c:v","libx264","-preset","veryfast","-crf",20,"-threads",2,"-pix_fmt","yuv420p",out)
        return out
    def load(i):
        sr,x=wavfile.read(voice/f"g{i:02d}.wav")
        assert sr==SR and x.ndim==1
        return x.astype(np.float32)/32768
    intro=45
    parts.append(clip(C+"28.jpg",intro,0,True));chunks.append(silence(intro));pos=intro
    timeline.append(dict(start_frame=0,end_frame=intro,source=C+"28.jpg",text="Титр"))
    for i,(text,frames,role) in enumerate(ROWS[:-1]):
        a=load(i);pause=.40 if role in ("reflection","question") else .23
        n=math.ceil((len(a)/SR+pause)*FPS)
        n=max(n,24*len(frames)); chunks.append(np.pad(a,(0,n*SR//FPS-len(a))))
        end=pos+math.ceil(len(a)*FPS/SR)
        subs.append(f"{len(subs)+1}\n{stamp(pos)} --> {stamp(end)}\n"+ "\n".join(textwrap.wrap(text,36,break_long_words=False))+"\n")
        for j,src in enumerate(frames):
            start=pos+n*j//len(frames);stop=pos+n*(j+1)//len(frames)
            storm=(i==8 and j==1)
            parts.append(clip(src,stop-start,len(parts),storm=storm))
            timeline.append(dict(start_frame=start,end_frame=stop,source=src,text=text,graded_storm=storm))
        pos+=n
    # Match the original outro rather than inventing the channel logo or button visuals.
    i=len(ROWS)-1;a=load(i);start_cta=pos
    orig=P("videos/002-reading/downloads/seneca-02-final.mp4")
    orig_end=float(probe(orig)["format"]["duration"]); orig_start=50.3
    assert 1<orig_end-orig_start<15
    raw=WORK/"outro-original.mp4"
    ff("-ss",orig_start,"-i",orig,"-map","0:v:0","-an","-vf","fps=30,scale=1080:1920,setsar=1,format=yuv420p","-c:v","libx264","-preset","veryfast","-crf",19,raw)
    old_n=int(probe(raw)["streams"][0]["nb_frames"])
    old_audio=WORK/"outro-old.wav"
    ff("-ss",orig_start,"-i",orig,"-t",old_n/FPS,"-vn","-ac",1,"-ar",SR,old_audio)
    asr=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2)
    old_text,old_stamps=transcribe(asr,old_audio)
    def anchors(ws,total):
        like=next((round(w["start"]*FPS) for w in ws if any(s.startswith("лайк") for s in words(w["word"]))),None)
        sub=next((round(w["start"]*FPS) for w in ws if any(s.startswith("подпис") for s in words(w["word"]))),None)
        fallback=like is None or sub is None
        if fallback: like,sub=round(total*.12),round(total*.49)
        like=max(1,min(like,total-2));sub=max(like+1,min(sub,total-1))
        return [0,like,sub,total],fallback
    n=max(math.ceil((len(a)/SR+.75)*FPS),old_n)
    old_a,old_fb=anchors(old_stamps,old_n)
    new_a,new_fb=anchors(reports[i]["selected"]["words"],n)
    for k in range(3):
        oa,ob=old_a[k:k+2];na,nb=new_a[k:k+2]; length=nb-na
        phase=WORK/f"outro-phase-{k}.mp4"
        vf=f"trim=start_frame={oa}:end_frame={ob},setpts=(PTS-STARTPTS)*{length/(ob-oa):.10f},fps=30,tpad=stop_mode=clone:stop_duration=1,trim=end_frame={length},setsar=1"
        ff("-i",raw,"-vf",vf,"-frames:v",length,"-an","-c:v","libx264","-preset","veryfast","-crf",20,"-pix_fmt","yuv420p",phase)
        assert int(probe(phase)["streams"][0]["nb_frames"])==length
        parts.append(phase)
    chunks.append(np.pad(a,(0,n*SR//FPS-len(a))))
    subs.append(f"{len(subs)+1}\n{stamp(pos)} --> {stamp(pos+math.ceil(len(a)*FPS/SR))}\n{ROWS[i][0]}\n")
    timeline.append(dict(start_frame=pos,end_frame=pos+n,source=str(orig),source_start=50.3,text=ROWS[i][0],original_animation=True))
    pos+=n
    narration=np.concatenate(chunks)
    assert len(narration)==pos*SR//FPS
    # Original episode I instrumental arrangement, not a random replacement song.
    sys.path.insert(0,str(P("automation/seneca02").resolve()))
    from score import accompaniment
    score=accompaniment()
    music=np.tile(score,math.ceil(len(narration)/len(score)))[:len(narration)]
    t=np.arange(len(narration))/SR
    fade=np.minimum(1,t/.5)*np.minimum(1,(len(narration)/SR-t)/1.1)
    mix=narration*1.10+music*.10*fade
    # Two distinct understated clicks timed to the new spoken CTA anchors.
    for index,freq in [(1,880),(2,1450)]:
        at=(start_cta+new_a[index])*SR//FPS
        s=np.arange(round(SR*.13))/SR
        effect=.065*np.sin(2*np.pi*freq*s)*np.exp(-s*38)
        end=min(len(mix),at+len(effect));mix[at:end]+=effect[:end-at]
    wavfile.write(WORK/"mix.wav",SR,np.int16(np.clip(mix,-.97,.97)*32767))
    wavfile.write(OUT/"voice-ru.wav",SR,np.int16(np.clip(narration,-.97,.97)*32767))
    listing=WORK/"concat.txt";listing.write_text("".join("file '"+p.resolve().as_posix()+"'\n" for p in parts))
    movie=OUT/"Seneca-IV-RU-review.mp4"
    # Re-encode in one pass so separate sections have identical AVC parameters.
    ff("-f","concat","-safe",0,"-i",listing,"-i",WORK/"mix.wav","-map","0:v:0","-map","1:a:0","-c:v","libx264","-preset","veryfast","-crf",20,"-threads",2,"-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-ac",2,"-ar",48000,"-movflags","+faststart",movie)
    info=probe(movie);v=info["streams"][0]
    assert (v["width"],v["height"])==(1080,1920)
    assert v["r_frame_rate"]=="30/1"
    assert int(v["nb_frames"])==pos,(v["nb_frames"],pos)
    assert sum(s["codec_type"]=="audio" for s in info["streams"])==1
    assert 0<pos/FPS<180
    ff("-xerror","-i",movie,"-f","null","-")
    (OUT/"Seneca-IV-RU.srt").write_text("\n".join(subs),encoding="utf-8")
    (OUT/"voice-text.txt").write_text("\n".join(r[0] for r in ROWS),encoding="utf-8")
    (OUT/"review.json").write_text(json.dumps(dict(profile="02",language="ru",duration=pos/FPS,frames=pos,source="https://ancientrome.ru/antlitr/t.htm?a=1346570004",voice=list(reports.values()),needs_listening=[i for i in reports if reports[i]["needs_listening"]],timeline=timeline,outro=dict(original_text=old_text,original_anchors=old_a,new_anchors=new_a,estimated_anchors=old_fb or new_fb),technical=info,notes="Draft, existing original series illustrations recut; storm is a darkened ship cutaway, not a new generated scene. No burned subtitles. Original episode II animation reused; clicks synthesized. No upload to YouTube."),ensure_ascii=False,indent=2))
    # Contact sheet of the actual rendered video for review.
    ff("-i",movie,"-vf",f"fps=1/{max(1,pos/FPS/20):.4f},scale=216:384,tile=5x4:padding=3:margin=3","-frames:v",1,OUT/"contact-sheet.jpg")
    print("Validated review MP4:",pos/FPS,"seconds; flagged voice lines:",[i for i in reports if reports[i]["needs_listening"]],flush=True)

if __name__=="__main__":
    if sys.argv[1]=="record": record(int(sys.argv[2]))
    elif sys.argv[1]=="render": render()
    else: raise SystemExit("record PART | render")
