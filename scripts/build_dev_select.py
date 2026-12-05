import sys, random, json, io, wave, base64, subprocess, tempfile, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa
import soundfile as sf
sys.path.insert(0,str(Path('scripts').resolve()))
from build_pilot_manifest import digest, select, atomic_write, dump_json, read_config
pilot=list(map(json.loads,Path('manifests/dev_pilot.jsonl').open()))
used={r['audio_hash'] for r in pilot}
cfg=read_config('configs/paths.local.yaml')
lock=read_config('configs/whisper_vad.lock.yaml')
dest=Path('data/dev_select');dest.mkdir(parents=True,exist_ok=True)
val,=Path.home().glob('.cache/huggingface/datasets/bond005*/default/*/*/*validation.arrow')
cfg.update(golos_version=val.parent.name,prepared='cache/dev_select_inputs')
table=pa.ipc.open_stream(pa.memory_map(str(val),'r')).read_all()
indices=list(range(len(table)));random.Random(42).shuffle(indices)
speech=[]
for i in indices:
 row=table.slice(i,1).to_pylist()[0]
 data,rate=sf.read(io.BytesIO(row['audio']['bytes']),dtype='int16')
 p=dest/'golos'/f'validation_{i}.wav';p.parent.mkdir(exist_ok=True)
 sf.write(p,data,rate)
 speech.append((p.name,p,f'{val.parent.name}/validation/{i}',None,row['transcription']))
 if len(speech)>=105:break
rows=select('golos',speech,cfg,lock,used)
repo='FluidInference/musan'
rev='3edcfdf89b56dbe6a395ff29f9c29489e03d1321'
cfg['musan_version']=rev
base='https://huggingface.co'
def get(url):
 return subprocess.check_output(['curl','-fsSL','--retry','2','--connect-timeout','10','--max-time','90',url])
cached=Path.home()/'.cache/huggingface/hub/datasets--FluidInference--musan/snapshots'/rev
old={p.relative_to(cached).as_posix() for p in cached.glob('noise/*/*.wav')}
items=[]
for folder in ['free-sound','sound-bible']:
 items.extend(x for x in json.loads(get(f'{base}/api/datasets/{repo}/tree/{rev}/noise/{folder}?limit=1000')) if x['path'].endswith('.wav') and x['path'] not in old)
random.Random(42).shuffle(items)
def fetch(x):
 name=x['path']; p=dest/'musan'/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() or digest(p.read_bytes())!=x['lfs']['oid']:
  data=get(f'{base}/datasets/{repo}/resolve/{rev}/{name}')
  assert digest(data)==x['lfs']['oid'];atomic_write(p,data)
 return name,p,name,None,None
with ThreadPoolExecutor(5) as pool: noise=list(pool.map(fetch,items[:105]))
rows+=select('musan',noise,cfg,lock,used)
for row in rows: row['split']='dev_select'
assert len(rows)==len({r['audio_hash'] for r in rows})==200
assert not ({r['audio_hash'] for r in rows}&{r['audio_hash'] for r in pilot})
atomic_write(Path('manifests/dev_select.jsonl'),''.join(dump_json(r)+'\n' for r in rows).encode())
clips=[]
for r in rows:
 if r['source']=='musan':
  buf=io.BytesIO()
  with wave.open(buf,'wb') as w:
   w.setparams((1,2,16000,0,'NONE',''));w.writeframes(Path(r['audio_path']).read_bytes())
  clips.append([r['clip_id'],r['audio_hash'],base64.b64encode(buf.getvalue()).decode()])
template=Path('assets/review_template.html').read_text()
a,b=template.split('const clips=',1);_,c=b.split(', key="musan-review-',1)
out=Path('runs/dev_select/review/listen.html')
atomic_write(out,(a.replace('Прослушивание MUSAN','Новые записи MUSAN · dev_select')+'const clips='+json.dumps(clips)+', key="musan-dev-select-review-'+c.replace('musan_review.jsonl','dev_select_review.jsonl')).encode())
print(out,len(rows),round(sum(r['duration'] for r in rows if r['source']=='musan')/60,1))
