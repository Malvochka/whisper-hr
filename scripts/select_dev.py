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
