#!/usr/bin/env python3
"""Render only a complete, individually visually approved set; never publish."""
import hashlib, json, subprocess as sp
from pathlib import Path
from PIL import Image

root=Path("videos/004-mortality")
prod=root/"production-final"
manifest=json.loads((prod/"shot-manifest.json").read_text())
shots=manifest["shots"]
fps=30
original=root/"downloads/Seneca-IV-RU-v3.mp4"
ass=root/"downloads/Seneca-IV-RU-style.ass"
work=Path("work04-final")
work.mkdir(exist_ok=True)
def require(cond,msg):
    if not cond: raise RuntimeError(msg)
def ff(*args):
    sp.run(["ffmpeg","-hide_banner","-loglevel","error","-nostdin","-y",*map(str,args)],check=True)
def probe(path):
    return json.loads(sp.check_output(["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)]))
approval_path=root/manifest["approval_file"]
require(approval_path.is_file(),"No visual approval manifest: final rendering intentionally blocked")
approved=json.loads(approval_path.read_text())
require(isinstance(approved,dict) and set(approved)=={s["id"] for s in shots},"Every shot requires individual visual approval")
seen=set()
pos=0
for s in shots:
    path=root/s["file"]
    n=s["end_frame"]-s["start_frame"]
    require(s["start_frame"]==pos and 30<=n<=90,"Invalid shot duration or gap: "+s["id"])
    pos=s["end_frame"]
    require(path.is_file(),"Missing frame "+str(path))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest==approved[s["id"]] and digest not in seen,"Unapproved or duplicate image "+str(path))
    seen.add(digest)
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        w,h=im.size
        require(w>=900 and h>=1600 and abs(w/h-9/16)<0.012,"Not a full-resolution portrait frame: "+str(path))
require(pos==manifest["original_brand_outro"]["start_frame"],"Outro boundary mismatch")
require(original.is_file() and ass.is_file(),"Missing original audio/outro/subtitle source")
title=work/"title.txt"
title.write_text(manifest["title"]["text"],encoding="utf-8")
parts=[]
for i,s in enumerate(shots):
    n=s["end_frame"]-s["start_frame"]
    src=root/s["file"]
    dst=work/f"clip-{i:03d}.mp4"
    zoom=f"1.012+0.035*on/{max(1,n-1)}" if i%2==0 else f"1.047-0.035*on/{max(1,n-1)}"
    vf=f"scale=1440:2560:force_original_aspect_ratio=increase,crop=1440:2560,zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d={n}:s=1080x1920:fps=30,setsar=1"
    if i==0:
        vf+=f",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf:textfile={title}:fontcolor=white:fontsize=66:borderw=3:bordercolor=black@0.85:shadowx=2:shadowy=3:line_spacing=12:x=(w-text_w)/2:y=(h-text_h)/2"
    ff("-filter_threads",2,"-i",src,"-vf",vf,"-frames:v",n,"-an","-c:v","libx264","-preset","veryfast","-crf",20,"-threads",2,"-pix_fmt","yuv420p",dst)
    parts.append(dst)
cta=manifest["original_brand_outro"]
tail=work/"outro-original.mp4"
ff("-i",original,"-map","0:v:0","-an","-vf",f"trim=start_frame={cta['start_frame']}:end_frame={cta['end_frame']},setpts=PTS-STARTPTS,setsar=1","-frames:v",cta["end_frame"]-cta["start_frame"],"-c:v","libx264","-preset","veryfast","-crf",19,"-threads",2,"-pix_fmt","yuv420p",tail)
parts.append(tail)
concat=work/"concat.txt"
concat.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
out=root/"downloads/Seneca-IV-RU-final.mp4"
tmp=work/"final.mp4"
ff("-f","concat","-safe",0,"-i",concat,"-i",original,"-map","0:v:0","-map","1:a:0","-vf",f"ass={ass}","-c:v","libx264","-preset","veryfast","-threads",2,"-crf",20,"-pix_fmt","yuv420p","-c:a","copy","-movflags","+faststart",tmp)
info=probe(tmp)
v=next(s for s in info["streams"] if s["codec_type"]=="video")
a=next(s for s in info["streams"] if s["codec_type"]=="audio")
require((v["width"],v["height"],v["r_frame_rate"])==(1080,1920,"30/1"),"Wrong output format")
require(int(v["nb_frames"])==manifest["total_frames"],"Wrong frame count")
require(abs(float(a["duration"])-float(v["duration"]))<0.13,"Audio and video mismatch")
ff("-xerror","-i",tmp,"-f","null","-")
tmp.replace(out)
(root/"downloads/final-render-report.json").write_text(json.dumps({"shots":len(shots),"visual_approval_sha256":approved,"technical":info,"youtube_published":False},ensure_ascii=False,indent=2))
print("Verified render:",out)
