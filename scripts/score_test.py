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
