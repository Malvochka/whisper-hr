"""Оценить две фиксированные системы на проверенном dev_select."""
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
import run_pilot as pilot


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    folder = Path("runs/dev_select")
    review_path = folder / "review/dev_select_review.jsonl"
    manifest = Path("manifests/dev_select.jsonl")
    rows = load_rows(manifest)
    reviewed = load_rows(review_path)
    labels = {r["clip_id"]: r for r in reviewed}
    noise = [r for r in rows if r["source"] == "musan"]
    if (len(labels) != len(reviewed) or set(labels) != {r["clip_id"] for r in noise}
            or any(labels[r["clip_id"]]["audio_hash"] != r["audio_hash"] for r in noise)):
        raise ValueError("Разметка не соответствует манифесту")
    paths = pilot.read_config("configs/paths.local.yaml")
    lock = pilot.read_config(pilot.LOCK)
    identity = json.loads(Path("runs/E01/summary.json").read_text())
    settings = identity["settings"]
    if (settings["lock"] != lock or settings["device"] != paths["device"]
            or settings["runner_sha256"] != pilot.digest(Path(pilot.__file__).read_bytes())
            or any(version(pkg) != v for pkg, v in settings["versions"].items())):
        raise ValueError("Окружение отличается от E01")
    torch.set_num_threads(1)
    torch.manual_seed(lock["seed"])
    signature = identity["inference_signature"]
    models = None
    predictions = []
    for row in rows:
        pcm = Path(row["audio_path"]).read_bytes()
        if pilot.digest(pcm) != row["audio_hash"] or row["split"] != "dev_select":
            raise ValueError(row["clip_id"])
        key = pilot.digest((signature + row["audio_hash"]).encode())
        cache = Path(paths["predictions"]) / (key + ".json")
        if not cache.exists():
            if models is None:
                models = pilot.load_models(lock, paths)
            pilot.atomic_write(cache, pilot.dump_json(pilot.predict(pcm, models, lock)).encode())
        label = labels[row["clip_id"]]["review_label"] if row["source"] == "musan" else "speech"
        predictions.append(dict(row, **json.loads(cache.read_bytes()), review_label=label, cache_key=key))
        print(len(predictions), row["clip_id"], flush=True)
    pilot.atomic_write(folder / "predictions.jsonl", "".join(pilot.dump_json(r)+"\n" for r in predictions).encode())
    result = dict(manifest_sha256=pilot.digest(manifest.read_bytes()), review_sha256=pilot.digest(review_path.read_bytes()),
                  inference_signature=signature, review_counts=Counter(r["review_label"] for r in reviewed),
                  vad_keep="max(vad_probs) >= 0.5", methods={})
    for name in ("zero_shot", "vad"):
        scored = []
        dropped = 0
        for r in predictions:
            if r["source"] == "musan" and r["review_label"] != "non_speech":
                continue
            keep = name == "zero_shot" or max(r["vad_probs"]) >= 0.5
            dropped += r["source"] == "golos" and not keep
            scored.append(dict(r, text=r["text"] if keep else ""))
        result["methods"][name] = dict(pilot.summary(scored), speech_dropped=dropped)
    pilot.atomic_write(folder / "fixed_metrics.json", pilot.dump_json(result).encode())


if __name__ == "__main__":
    main()
