"""Выбор рабочей точки по двум dev-наборам. Использует сохранённый инференс."""
import itertools
import json
from pathlib import Path
import numpy as np
from run_pilot import errors, read_config, atomic_write, dump_json, digest


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_bytes().splitlines()]


def dataset(folder, review):
    rows = read_rows(folder + '/predictions.jsonl')
    labels = {r['clip_id']: r for r in read_rows(folder + '/review/' + review)}
    selected = []
    for row in rows:
        if row['source'] == 'musan':
            label = labels[row['clip_id']]
            assert label['audio_hash'] == row['audio_hash']
            if label['review_label'] != 'non_speech':
                continue
        selected.append(row)
    return selected


def features(row):
    segs = row['segments']
    weights = [len(s['tokens']) for s in segs]
    probs = row['vad_probs']
    return [max((s['no_speech_prob'] for s in segs), default=np.nan),
            np.average([s['avg_logprob'] for s in segs], weights=weights) if sum(weights) else np.nan,
            max((s['compression_ratio'] for s in segs), default=np.nan),
            len(row['text'].strip()) / row['duration'],
            max(probs), np.mean(probs), np.mean(np.asarray(probs) >= 0.5)]


def fit(x, y, penalty):
    median = np.nanmedian(x, axis=0)
    filled = np.where(np.isnan(x), median, x)
    mean, scale = filled.mean(axis=0), filled.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack([np.ones(len(x)), (filled-mean)/scale])
    reg = np.diag([0]+[penalty]*x.shape[1])
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        p = 1/(1+np.exp(-np.clip(design@beta,-700,700)))
        grad = design.T@(p-y)+reg@beta
        if np.max(np.abs(grad)) < 1e-7:
            break
        beta -= np.linalg.solve(design.T@((p*(1-p))[:,None]*design)+reg, grad)
    else:
        raise ValueError('Нет сходимости логистической регрессии')
    return dict(median=median.tolist(), mean=mean.tolist(), scale=scale.tolist(), beta=beta.tolist())


def main():
    cfg = read_config('configs/dev_selection.yaml')
    fit_rows = [r for r in dataset('runs/E01','musan_review.jsonl') if r['text'].strip()]
    rows = dataset('runs/dev_select','dev_select_review.jsonl')
    train = np.array([features(r) for r in fit_rows])
    y = np.array([r['source']=='musan' for r in fit_rows], dtype=float)
    x = np.array([features(r) for r in rows])
    noise = np.array([r['source']=='musan' for r in rows])
    nonempty = np.array([bool(r['text'].strip()) for r in rows])
    counts = np.zeros((len(rows),4),dtype=int)
    for i,r in enumerate(rows):
        if not noise[i]:
            counts[i] = errors(Path(r['ref_path']).read_text(),r['text'])
    trials = []
    def score(name, params, reject):
        false = int(np.sum(noise & nonempty & ~reject))
        err = int(counts[~reject,:3].sum()+counts[reject,3].sum())
        trials.append(dict(method=name,params=params,false_text=false,errors=err,
                           hr_pct=100*false/int(noise.sum()),wer_pct=100*err/int(counts[:,3].sum())))
    score('zero_shot',{},np.zeros(len(x),dtype=bool))
    for v in cfg['vad']:
        score('vad',dict(vad=v),x[:,4]<v)
    for a,b,c,d in itertools.product(*(cfg[k] for k in ('no_speech','logprob','compression','chars_per_second'))):
        reject=(x[:,0]>=a)|(x[:,1]<=b)|(x[:,2]>=c)|(x[:,3]>=d)
        params=dict(no_speech=a,logprob=b,compression=c,chars_per_second=d)
        score('thresholds',params,reject)
        for v in cfg['vad']:
            score('cascade',dict(params,vad=v),reject|(x[:,4]<v))
    models={}
    for name,cols in [('logreg',list(range(7))),('whisper_only',list(range(4))),('vad_only',[4,5,6])]:
        model=fit(train[:,cols],y,cfg['l2_penalty_sum_loss'])
        models[name]=dict(model,columns=cols)
        z=(np.where(np.isnan(x[:,cols]),model['median'],x[:,cols])-model['mean'])/model['scale']
        p=1/(1+np.exp(-np.clip(model['beta'][0]+z@model['beta'][1:],-700,700)))
        for t in cfg['probability']:
            score(name,dict(cutoff=t),(p>=t)&nonempty)
    def best(names):
        eligible=[r for r in trials if r['method'] in names and r['wer_pct']-trials[0]['wer_pct']<=cfg['wer_margin_pp']]
        return min(eligible,key=lambda r:(r['false_text'],r['errors']))
    locked=dict(baseline=best(['zero_shot','vad','thresholds','cascade']),main=best(['logreg']),
                ablations=[best([name]) for name in ('whisper_only','vad_only')],models=models,
                config=cfg,script_sha256=digest(Path(__file__).read_bytes()),
                denominator_noise=int(noise.sum()),reference_words=int(counts[:,3].sum()))
    for name,obj in [('dev_trials',trials),('dev_locked',locked)]:
        atomic_write(Path('runs/selection')/(name+'.json'),dump_json(obj).encode())
    print(locked['baseline'],locked['main'],locked['denominator_noise'],locked['reference_words'])


if __name__=='__main__':
    main()
