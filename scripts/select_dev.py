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
