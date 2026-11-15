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
