from pathlib import Path
import io, sys, json, random, subprocess, base64, wave
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa
import soundfile as sf
sys.path.insert(0,'scripts')
from build_pilot_manifest import digest, atomic_write, read_pcm, dump_json
root=Path('cache/test_inputs')
dev=[json.loads(l) for f in ('dev_pilot','dev_select') for l in Path(f'manifests/{f}.jsonl').read_text().splitlines()]
used={r['audio_hash'] for r in dev}; rows=[]
def add(src,rev,rec,pcm,ref=None):
 h=digest(pcm)
 if h in used or not 0<len(pcm)<=30*32000:return False
 used.add(h); out=root/(h+'.s16le');atomic_write(out,pcm)
 rp=None
 if ref is not None:
  rp=root/(digest(ref.encode())+'.txt');atomic_write(rp,(ref+'\n').encode())
 rows.append(dict(clip_id=src+'-'+digest(rec.encode())[:20],source=src,source_version=rev,recording_id=rec,speaker_id=None,group_id=src+':recording:'+rec,split='test',start=0,end=len(pcm)/32000,duration=len(pcm)/32000,audio_hash=h,audio_path=str(out),label='speech' if rp else 'non_speech',sound_type='speech' if rp else 'noise',ref_path=str(rp) if rp else None,review_status='corpus_transcript' if rp else 'pending_listen'))
 return True
files=sorted(Path.home().glob('.cache/huggingface/datasets/bond005*/default/*/*/*test*.arrow'))
table=pa.concat_tables([pa.ipc.open_stream(pa.memory_map(str(f),'r')).read_all() for f in files])
indices=list(range(len(table)));random.Random(42).shuffle(indices)
for i in indices:
 r=table.slice(i,1).to_pylist()[0];samples,rate=sf.read(io.BytesIO(r['audio']['bytes']),dtype='int16')
 assert rate==16000 and samples.ndim==1
 if (r['transcription'] or '').strip():add('golos',files[0].parent.name,f'{files[0].parent.name}/test/{i}',samples.astype('<i2').tobytes(),r['transcription'].strip())
 if len(rows)==500:break
assert len(rows)==500
rev='3edcfdf89b56dbe6a395ff29f9c29489e03d1321'; repo='FluidInference/musan'
cached=Path.home()/'.cache/huggingface/hub/datasets--FluidInference--musan/snapshots'/rev
old={p.relative_to(cached).as_posix() for p in cached.glob('noise/*/*.wav')}
old.update(r['recording_id'] for r in dev if r['source']=='musan')
def get(url):return subprocess.check_output(['curl','-fsSL','--retry','2','--connect-timeout','10','--max-time','120',url])
items=[]
for folder in ['sound-bible','free-sound']:
 items.extend(x for x in json.loads(get(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/noise/{folder}?limit=1000')) if x['path'].endswith('.wav') and x['path'] not in old)
items.sort(key=lambda x:x['path']);random.Random(42).shuffle(items)
def fetch(x):
 path=x['path']; p=Path('data/test/musan')/path
 if not p.is_file():atomic_write(p,get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}'))
 assert digest(p.read_bytes())==x['lfs']['oid']
 return path,read_pcm(p,16000,10)
with ThreadPoolExecutor(8) as pool:
 for start in range(0,len(items),100):
  for path,pcm in pool.map(fetch,items[start:start+100]):
   add('musan',rev,path,pcm)
   if len(rows)==600:break
  if len(rows)==600:break
assert len(rows)==len(set(r['clip_id'] for r in rows))==600
assert not {r['audio_hash'] for r in rows}&{r['audio_hash'] for r in dev}
manifest=Path('manifests/test_locked.jsonl');data=''.join(dump_json(r)+'\n' for r in rows).encode()
if manifest.exists() and manifest.read_bytes()!=data:raise ValueError('Existing lock differs')
atomic_write(manifest,data)
clips=[]
for r in rows[500:]:
 buf=io.BytesIO()
 with wave.open(buf,'wb') as w:
  w.setparams((1,2,16000,0,'NONE',''));w.writeframes(Path(r['audio_path']).read_bytes())
 clips.append([r['clip_id'],r['audio_hash'],base64.b64encode(buf.getvalue()).decode()])
a,b=Path('assets/review_template.html').read_text().split('const clips=',1);_,c=b.split(', key="musan-review-',1)
out=Path('runs/test/review/listen.html')
atomic_write(out,(a.replace('Прослушивание MUSAN','Закрытый тест · MUSAN')+'const clips='+json.dumps(clips)+', key="musan-test-review-'+c.replace('musan_review.jsonl','test_review.jsonl')).encode())
print(digest(data),sum(r['duration'] for r in rows[500:])/60)
