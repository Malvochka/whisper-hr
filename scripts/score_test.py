"""Финальная оценка по выбранным на dev режимам. Запуск из корня репозитория."""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import run_pilot as pilot
from select_dev import features, read_rows


def read_json(path):
    return json.loads(path.read_bytes())


def reject(point, x, models):
    p = point['params']
    name = point['method']
    if name in models:
        model = models[name]
        raw = x[model['columns']]
        z = (np.where(np.isnan(raw), model['median'], raw) - model['mean']) / model['scale']
        score = model['beta'][0] + z @ model['beta'][1:]
        return 1/(1+np.exp(-np.clip(score,-700,700))) >= p['cutoff']
    if 'vad' in p and x[4] < p['vad']:
        return True
    return ('no_speech' in p and (x[0]>=p['no_speech'] or x[1]<=p['logprob']
            or x[2]>=p['compression'] or x[3]>=p['chars_per_second']))


def evaluate(rows, points, models):
    details = []
    for row in rows:
        if row['review_label'] not in ('speech','non_speech') or (
                row['source']=='musan' and row['review_label']!='non_speech'):
            continue
        speech = row['source']=='golos'
        x = np.array(features(row))
        counts = pilot.errors(Path(row['ref_path']).read_text(), row['text']) if speech else [0]*4
        entry = dict(clip_id=row['clip_id'], group=row['group_id'], source=row['source'],
                     words=counts[3], methods={})
        for pt in points:
            dropped = bool(row['text'].strip()) and reject(pt,x,models)
            s,d,i = (0,counts[3],0) if dropped else counts[:3]
            entry['methods'][pt['method']] = dict(s=s,d=d,i=i,hr=int(not speech and bool(row['text'].strip()) and not dropped))
        details.append(entry)
    return details


def main():
    folder = Path('runs/test')
    manifest = Path('manifests/test_locked.jsonl')
    review = folder/'review/test_review.jsonl'
    assert pilot.digest(manifest.read_bytes())=='a821188e2854fc73bce0585e77b1d98882b1076aae785a383c458ba466c9c857'
    assert pilot.digest(review.read_bytes())=='9c80b81eaec2da353687c8e967c379b2077bbda0a7da138236d7e86c468b379f'
    labels={r['clip_id']:r for r in read_rows(review)}
    locked=read_json(Path('runs/selection/dev_locked.json'))
    trials=read_json(Path('runs/selection/dev_trials.json'))
    points=[]
    for name in ('zero_shot','vad','thresholds'):
        eligible=[r for r in trials if r['method']==name and r['wer_pct']-trials[0]['wer_pct']<=0.5]
        points.append(min(eligible,key=lambda r:(r['false_text'],r['errors'])))
    points += [locked['baseline'],locked['main'],*locked['ablations']]
    snapshot=dict(points=points,models=locked['models'],seed=42,replicas=10000,
                  selection_sha256=pilot.digest(Path('runs/selection/dev_locked.json').read_bytes()))
    lock_file=folder/'evaluation_lock.json'
    if lock_file.exists() and read_json(lock_file)!=snapshot:
        raise ValueError('Изменились замороженные рабочие точки')
    pilot.atomic_write(lock_file,pilot.dump_json(snapshot).encode())
    paths=pilot.read_config('configs/paths.local.yaml')
    lock=pilot.read_config(pilot.LOCK)
    identity=read_json(Path('runs/E01/summary.json'));settings=identity['settings']
    assert settings['device']==paths['device'] and settings['lock']==lock
    assert settings['runner_sha256']==pilot.digest(Path(pilot.__file__).read_bytes())
    assert all(version(k)==v for k,v in settings['versions'].items())
    torch.set_num_threads(1); torch.manual_seed(lock['seed'])
    models=None;rows=[]
    for r in read_rows(manifest):
        assert r['split']=='test'
        pcm=Path(r['audio_path']).read_bytes()
        assert pilot.digest(pcm)==r['audio_hash']
        if r['source']=='musan':
            assert labels[r['clip_id']]['audio_hash']==r['audio_hash']
        key=pilot.digest((identity['inference_signature']+r['audio_hash']).encode())
        cache=Path(paths['predictions'])/(key+'.json')
        if not cache.exists():
            if models is None:
                models=pilot.load_models(lock,paths)
            pilot.atomic_write(cache,pilot.dump_json(pilot.predict(pcm,models,lock)).encode())
        rows.append(dict(r,**read_json(cache),cache_key=key,
                         review_label=labels[r['clip_id']]['review_label'] if r['source']=='musan' else 'speech'))
        print(len(rows),r['clip_id'],flush=True)
    pilot.atomic_write(folder/'predictions.jsonl',''.join(pilot.dump_json(r)+'\n' for r in rows).encode())
    details=evaluate(rows,points,locked['models'])
    pilot.atomic_write(folder/'method_counts.jsonl',''.join(pilot.dump_json(r)+'\n' for r in details).encode())
    speech=sorted((r for r in details if r['source']=='golos'),key=lambda r:r['group'])
    noise=sorted((r for r in details if r['source']=='musan'),key=lambda r:r['group'])
    # В замороженном наборе одна запись на кластер, один источник на страту.
    assert len({r['group'] for r in speech})==len(speech)==500
    assert len({r['group'] for r in noise})==len(noise)==96
    words=np.array([r['words'] for r in speech])
    err={};hr={};results={}
    for p in points:
        k=p['method']
        err[k]=np.array([sum(r['methods'][k][field] for field in ('s','d','i')) for r in speech])
        hr[k]=np.array([r['methods'][k]['hr'] for r in noise])
        results[k]=dict(errors=int(err[k].sum()),words=int(words.sum()),wer=100*err[k].sum()/words.sum(),
                        false_text=int(hr[k].sum()),noise=len(noise),hr=100*hr[k].mean())
    m,b=locked['main']['method'],locked['baseline']['method']
    dw=err[m]-err['zero_shot']; gain=hr[b]-hr[m]
    rng=np.random.default_rng(42)
    ix=rng.integers(len(speech),size=(10000,len(speech)))
    w=100*dw[ix].sum(axis=1)/words[ix].sum(axis=1)
    ix=rng.integers(len(noise),size=(10000,len(noise)))
    g=100*gain[ix].mean(axis=1)
    result=dict(methods=results,delta_wer_upper95_pp=float(np.quantile(w,.95)),
                hr_gain_lower95_pp=float(np.quantile(g,.05)),discordant_speech=int(np.count_nonzero(dw)),
                discordant_noise=int(np.count_nonzero(gain)),wer_degenerate=bool(np.ptp(w)==0),
                hr_degenerate=bool(np.ptp(g)==0))
    pilot.atomic_write(folder/'final_metrics.json',pilot.dump_json(result).encode())
    print(pilot.dump_json(result),flush=True)


if __name__=='__main__':
    main()
