#!/usr/bin/env python3
"""Episode VI revision: original voice reference; whole takes, stress review required."""
import importlib.util
import json
import re
import shutil
import subprocess as sp
import sys
import unicodedata
from pathlib import Path
import numpy as np
from scipy.io import wavfile

base=Path("automation/seneca02")
m=json.loads(Path("videos/006-self-friendship/production/manifest-v2.json").read_text(encoding="utf-8"))
rows=m["lines"]
part=int(sys.argv[1])
indices=list(range(part,len(rows),5))
assert len(rows)==19 and 0<=part<5

# Reuse the exact original reference recording and its soundtrack subtraction.
src=(base/"record.py").read_text()
assert "voice=model.create_voice_clone_prompt(ref_audio=speech_ref()," in src
src=src.replace("non_streaming_mode=False","non_streaming_mode=True")
src=src.replace("max(75, int(max(map(len,texts))*1.55+35))","max(120, int(max(map(len,texts))*2.3+70))")
src=src.replace("temperature=.74","temperature=.62").replace("subtalker_temperature=.78","subtalker_temperature=.70")
marker='        wavfile.write(out/(name+".wav"),rate,np.int16(x*32767))'
assert marker in src
src=src.replace(marker, marker+'''
        scores=[]
        if len(x)>=rate//2:
            windows=[x]
            if len(x)>2*rate:
                windows += [x[j:j+2*rate] for j in range(0,len(x)-2*rate+1,rate)]
                windows.append(x[-int(1.5*rate):])
            for window in windows:
                try:
                    prompt=model.create_voice_clone_prompt(ref_audio=(window.astype(np.float32),rate),x_vector_only_mode=True)
                    emb=prompt[0].ref_spk_embedding.detach().float().reshape(1,-1).cpu()
                    ref=voice[0].ref_spk_embedding.detach().float().reshape(1,-1).cpu()
                    scores.append(float(torch.nn.functional.cosine_similarity(emb,ref).item()))
                except Exception as e:
                    print("Speaker verification unavailable",name,str(e),flush=True);scores=[];break
        np.save(out/(name+".speaker.npy"),np.asarray(scores,dtype=np.float32))
''')
runner=base/"record06_revision.py"
compile(src,str(runner),"exec")
runner.write_text(src,encoding="utf-8")
batches=[]
variants={}
for i in indices:
    row=rows[i]
    plain=row["text"]
    stressed=row["tts_stress"]
    assert stressed.replace("\u0301","")==plain, (i,stressed,plain)
    # Plain text, annotated stress, independent whole-phrase alternate.
    options=[plain,stressed,plain.replace(" — ",", ").replace(": ", ". ")]
    variants[i]=options
    for v,t in enumerate(options):
        batches.append(f"g{i:02d}v{v} {t}")
(base/"takes"/"episode06_revision.txt").write_text("\n\n".join(batches),encoding="utf-8")
sp.run([sys.executable,str(runner),"episode06_revision"],check=True)

from faster_whisper import WhisperModel
asr=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2)
def norm(t):
    t=unicodedata.normalize("NFD",t.lower().replace("ё","е"))
    return re.findall(r"[а-яa-z0-9]+","".join(c for c in t if unicodedata.category(c)!="Mn"))
def wer(a,b):
    a,b=norm(a),norm(b)
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):
            nextrow.append(min(nextrow[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nextrow
    return row[-1]/max(1,len(a))
dest=Path("voice-part");dest.mkdir(exist_ok=True)
takes=dest/"candidates";takes.mkdir(exist_ok=True)
report=[]
for i in indices:
    expected=rows[i]["text"]
    candidates=[]
    for v in range(3):
        p=Path("output")/f"g{i:02d}v{v}.wav"
        sr,x=wavfile.read(p)
        if sr!=24000 or len(x)<sr*.25 or not np.isfinite(x).all():
            continue
        if np.max(np.abs(x.astype(np.float32)))<150: continue
        seg,_=asr.transcribe(str(p),language="ru",beam_size=5,temperature=0,condition_on_previous_text=False,word_timestamps=True)
        seg=list(seg)
        text=" ".join(s.text.strip() for s in seg)
        stamps=[dict(word=w.word,start=w.start,end=w.end) for s in seg for w in (s.words or [])]
        similarity=np.load(p.with_suffix(".speaker.npy"))
        full=float(similarity[0]) if len(similarity) else -1.
        minimum=float(np.min(similarity)) if len(similarity) else -1.
        err=wer(expected,text)
        seconds=len(x)/sr
        # Reject pathological readings (long silences, missing phrases, implausible rate).
        wps=len(norm(expected))/max(seconds,.01)
        rate_ok=.7<=wps<=4.2
        ok=err==0 and full>=.90 and minimum>=.85 and rate_ok
        info=dict(take=v,tts_input=variants[i][v],transcript=text,word_error=err,similarity=full,minimum_similarity=minimum,duration=seconds,rate_ok=rate_ok,words=stamps)
        candidates.append((not ok,err,-minimum,-full,v,p,info))
        shutil.copy2(p,takes/p.name)
    if not candidates: raise RuntimeError(f"No usable take: {i}")
    chosen=min(candidates,key=lambda x:x[:5])
    shutil.copy2(chosen[-2],dest/f"g{i:02d}.wav")
    report.append(dict(index=i,text=expected,role=rows[i]["role"],stress_reference=rows[i]["tts_stress"],selected=chosen[-1],automated_check_passed=not chosen[0],requires_listening=True,all_takes=[x[-1] for x in candidates]))
(dest/f"manifest-{part}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
print("Full phrases generated; automated transcript and speaker checks are not proof of correct stress.",flush=True)
