import numpy as np,subprocess as sp
from scipy.io.wavfile import write
from PIL import Image,ImageDraw,ImageFont
lines=open('script.txt').read().splitlines()
rate=22050
parts=[np.zeros(3000)]
times=[]
def stamp(t):return '00:00:%02d,%03d'%divmod(round(t*1000),1000)
with open('ru.srt','w') as f:
 for i,s in enumerate(lines):
  times.append(sum(map(len,parts))/rate)
  a=np.load('voice/%02d.npy'%i).astype(float)
  parts.extend([a*26000/max(abs(a)),np.zeros(int(rate*({16:.95,17:.8,21:.8,26:1}.get(i,.38 if s[-1] in '.?!»' else .14))))])
  print(i+1,stamp(times[-1])+' --> '+stamp(sum(map(len,parts))/rate),s,'',sep='\n',file=f)
audio=np.concatenate(parts)
times.append(len(audio)/rate)
write('voice.wav',rate,audio.astype('int16'))
t=np.arange(len(audio))/rate
bed=410*np.sin(2*np.pi*98*t)+240*np.sin(2*np.pi*146.83*t)
for j,start in enumerate(times[:-1:2]):
 u=np.maximum(0,t-start)
 bed+=1300*np.exp(-1.3*u)*np.sin(2*np.pi*[294,392,440,349,294,220,196][j%7]*u)
write('/tmp/mix.wav',rate,(audio+bed*np.minimum(1,t)*np.minimum(1,t[-1]-t)).astype('int16'))
print(times,flush=True)
sheet=Image.open('art.png').convert('RGB')
w=sheet.width//2
pics=[sheet.crop((x+4,y+4,x+w-4,y+w-4)) for y in [0,w] for x in [0,w]]
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def face(n):return ImageFont.truetype(font,n)
p=sp.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 720x1280 -r 25 -i - -i /tmp/mix.wav -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -c:a aac -b:a 128k -movflags +faststart oleg.mp4'.split(),stdin=sp.PIPE)
shots=[(0,0,.33),(2,2,.56),(4,1,.75),(6,1,.24),(8,0,.43),(10,2,.76),(13,2,.25),(15,0,.36),(18,1,.86),(20,2,.44),(22,3,.36),(24,2,.65),(25,0,.38),(27,0,0)]
for i,s in enumerate(lines):
 j=max(k for k,z in enumerate(shots) if z[0]<=i)
 start,num,c=shots[j]
 over=Image.new('RGB',(720,1280),'#0c191d')
 d=ImageDraw.Draw(over)
 gold='#ffca76'
 d.text((360,92),'Л Е Т О П И С И    Р У С И     /     01',font=face(23),fill=gold,anchor='mm')
 d.line((72,881,648,881),fill='#745231',width=2)
 d.line((72,881,72+int(576*(i+1)/27),881),fill=gold,width=4)
 words=s.split()
 rows=[s]
 if face(42).getlength(s)>575:
  rows=min([[' '.join(words[:k]),' '.join(words[k:])] for k in range(1,len(words))],key=lambda r:max(map(len,r)))
 size=55 if len(words)<4 else 42
 while max(map(face(size).getlength,rows))>587:size-=1
 for k,r in enumerate(rows):d.text((344,992+58*(k-(len(rows)-1)/2)),r,font=face(size),fill=gold if i in (1,17,19,26) else '#fff3da',anchor='mm')
 for n in range(0 if i==0 else round(times[i]*25),round(times[i+1]*25)):
  q=(n/25-times[start])/(times[shots[j+1][0]]-times[start])
  if j%2:q=1-q
  b=pics[num].width
  side=b*(.94-.17*q)
  x=(b-side)*c;y=(b-side)*.32
  over.paste(pics[num].resize((720,720),Image.Resampling.BILINEAR,box=(x,y,x+side,y+side)),(0,145))
  p.stdin.write(over.tobytes())
p.stdin.close()
assert not p.wait()
