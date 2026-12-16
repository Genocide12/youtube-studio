#!/usr/bin/env python3
"""Private editorial review: new episode IV images only, preserve source audio and original CTA."""
import json, math, re, subprocess as sp, textwrap, shutil
from pathlib import Path
from PIL import Image, ImageOps

ROOT=Path("videos/004-mortality")
SRC=ROOT/"frames-v2"
OUT=ROOT/"downloads"
FR=ROOT/"frames-v3"
WORK=Path("work04-v3")
OLD=Path("source-review")
FPS=30
for d in (OUT,FR,WORK): d.mkdir(parents=True,exist_ok=True)
def ff(*args):
    sp.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-y",*map(str,args)],check=True)
def probe(p):
    return json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(p)]))
def get(name):
    hits=list(OLD.rglob(name))
    assert len(hits)==1,(name,hits)
    return hits[0]
original=get("Seneca-IV-RU-review.mp4")
review=json.loads(get("review.json").read_text())
timeline=review["timeline"]
assert review["profile"]=="02" and review["language"]=="ru"
assert timeline[0]["text"]=="Титр" and timeline[-1]["original_animation"]
groups=[]
for r in timeline[1:-1]:
    if groups and groups[-1]["text"]==r["text"]:
        assert groups[-1]["end_frame"]==r["start_frame"]
        groups[-1]["end_frame"]=r["end_frame"]
    else: groups.append(dict(r))
assert len(groups)==18,len(groups)
# Each picture is a newly produced episode-IV source; no old narrative shots.
# C2 omitted: the older figure in that panel differs from the series character.
MAP=[
 ["01-dialogue","a5"],
 ["02-lucilius-worry"],
 ["b5"],
 ["03-seneca-writing"],
 ["a2","b2"],
 ["a1","c1"],
 ["a3","b3"],
 ["10-seneca-close"],
 ["05-calm-sea","06-storm"],
 ["09-wealth","a4"],
 ["b4","04-walk"],
 ["c5"],
 ["07-simple-meal","a6"],
 ["c4"],
 ["c3","08-friends-seaside"],
 ["b1"],
 ["b6"],
 ["c6"],
]
assert len(MAP)==len(groups)
names=["title"]+[s for group in MAP for s in group]
assert len(names)==len(set(names))==28,names
sources={}
for i,name in enumerate(names,1):
    m=re.fullmatch(r"([abc])([1-6])",name)
    if m:
        with Image.open(SRC/f"sheet-{m.group(1)}.png") as sheet:
            n=int(m.group(2))-1; col=n%2; row=n//2
            w,h=sheet.size; pad=5
            im=sheet.crop((round(w*col/2)+pad,round(h*row/3)+pad,round(w*(col+1)/2)-pad,round(h*(row+1)/3)-pad)).convert("RGB")
    else:
        with Image.open(SRC/f"{name}.png") as p: im=p.convert("RGB")
    # Keep whole panel for square-ish sheet crops; use a filled, softly blurred extension
    # rather than cutting off faces or rendering a collage.
    if im.width/im.height > .70:
        from PIL import ImageFilter
        bg=ImageOps.fit(im,(1080,1920),method=Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(38))
        fg=ImageOps.contain(im,(1080,1920),method=Image.Resampling.LANCZOS)
        bg.paste(fg,((1080-fg.width)//2,(1920-fg.height)//2))
        im=bg
    else:
        im=ImageOps.fit(im,(1080,1920),method=Image.Resampling.LANCZOS)
    path=FR/f"{i:02d}-{name}.jpg"
    im.save(path,quality=94,subsampling=0)
    sources[name]=path
def clip(src,n,idx):
    out=WORK/f"clip-{idx:03d}.mp4"
    assert n>0
    z=f"1.012+0.045*on/{max(1,n-1)}" if idx%2==0 else f"1.057-0.045*on/{max(1,n-1)}"
    vf=f"scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={n}:s=1080x1920:fps=30,setsar=1"
    ff("-filter_threads",2,"-i",src,"-vf",vf,"-frames:v",n,"-an","-c:v","libx264","-preset","veryfast","-crf",20,"-threads",2,"-pix_fmt","yuv420p",out)
    return out
parts=[]; new_timeline=[]
def add(name,start,end,text):
    path=sources[name]
    parts.append(clip(path,end-start,len(parts)))
    new_timeline.append(dict(source=str(path),start_frame=start,end_frame=end,text=text))
add("title",0,timeline[0]["end_frame"],"Титр")
for g,nms in zip(groups,MAP):
    a,b=g["start_frame"],g["end_frame"]
    for j,nm in enumerate(nms):
        add(nm,a+(b-a)*j//len(nms),a+(b-a)*(j+1)//len(nms),g["text"])
cta=timeline[-1]
assert new_timeline[-1]["end_frame"]==cta["start_frame"]
tail=WORK/"outro-original.mp4"
ff("-i",original,"-map","0:v:0","-an","-vf",f"trim=start_frame={cta['start_frame']}:end_frame={cta['end_frame']},setpts=PTS-STARTPTS,setsar=1","-frames:v",cta["end_frame"]-cta["start_frame"],"-c:v","libx264","-preset","veryfast","-crf",19,"-threads",2,"-pix_fmt","yuv420p",tail)
parts.append(tail)
concat=WORK/"concat.txt"
concat.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
# Exact typography and palette from episode I's original ASS Body style.
def stamp(sec):
    cs=round(sec*100); h,cs=divmod(cs,360000); m,cs=divmod(cs,6000); s,cs=divmod(cs,100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"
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
reports={x["index"]:x for x in review["voice"]}
events=[]
for i,g in enumerate(groups):
    words=g["text"].split()
    chunks=[]; tmp=[]; chars=0
    for word in words:
        if tmp and chars+1+len(word)>36:
            chunks.append(tmp);tmp=[];chars=0
        tmp.append(word);chars+=len(word)+(len(tmp)>1)
    if tmp: chunks.append(tmp)
    t0=g["start_frame"]/FPS
    duration=reports[i]["selected"]["duration"]
    duration=min(duration,(g["end_frame"]-g["start_frame"])/FPS)
    marks=reports[i]["selected"].get("words",[])
    # Use recognized word timestamps only when token counts match; otherwise interpolate
    # the exact script over the known original spoken duration.
    normalize=lambda x: re.sub(r"[^\w]","",x.casefold().replace("ё","е"))
    usable=len(marks)==len(words) and all(normalize(m["word"])==normalize(w) for m,w in zip(marks,words))
    count=0
    for group in chunks:
        end=count+len(group)
        a=t0+(max(0,marks[count]["start"]) if usable else duration*count/len(words))
        b=t0+(min(duration,marks[end-1]["end"]) if usable else duration*end/len(words))
        line=r"\N".join(textwrap.wrap(" ".join(group),width=20,break_long_words=False,break_on_hyphens=False))
        if b>a: events.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},Body,,0,0,0,,{line}")
        count=end
ass=WORK/"body.ass"; ass.write_text(header+"\n".join(events)+"\n",encoding="utf-8")
movie=OUT/"Seneca-IV-RU-v3.mp4"
# Keep the already recorded audio bitstream; the original outro has its exact audio timing.
ff("-f","concat","-safe",0,"-i",concat,"-i",original,"-map","0:v:0","-map","1:a:0","-vf",f"ass={ass}","-c:v","libx264","-preset","veryfast","-threads",2,"-crf",20,"-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",movie)
info=probe(movie);v=info["streams"][0]
assert (v["width"],v["height"],v["r_frame_rate"])==(1080,1920,"30/1")
assert int(v["nb_frames"])==review["frames"],(v["nb_frames"],review["frames"])
assert sum(x["codec_type"]=="audio" for x in info["streams"])==1
assert movie.stat().st_size<95_000_000,movie.stat().st_size
ff("-xerror","-i",movie,"-f","null","-")
shutil.copy2(get("Seneca-IV-RU.srt"),OUT/"Seneca-IV-RU.srt")
shutil.copy2(ass,OUT/"Seneca-IV-RU-style.ass")
ff("-i",movie,"-vf","fps=1/4,scale=216:384,tile=7x4:padding=3:margin=3","-frames:v",1,OUT/"Seneca-IV-contact-sheet.jpg")
(OUT/"review-v3.json").write_text(json.dumps(dict(profile="02",language="ru",duration=review["duration"],frames=review["frames"],new_picture_count=len(names),source_timeline=new_timeline,outro=cta,voice_needs_listening=review["needs_listening"],notes="New IV stills; original review audio kept without recoding; original CTA; episode I ASS style; no YouTube publish.",technical=info),ensure_ascii=False,indent=2))
(FR/"README.md").write_text("# Episode IV: 28 separate montage pictures\n\nNew IV-only source illustrations, in montage order. Panel crops are separated from the three source sheets; C2 is deliberately omitted due to character inconsistency. The only reused visuals in the movie are the original branded outro. Full review remains unpublished on YouTube.\n")
print("VALIDATED",movie,movie.stat().st_size,"bytes; 28 new pictures; voice flags",review["needs_listening"])
