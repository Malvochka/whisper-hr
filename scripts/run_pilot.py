"""E00 и E01: один независимый проход Whisper и Silero по каждому клипу."""
import argparse
import importlib.metadata as meta
import json
import re
import resource
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import torch
import whisper
from silero_vad import load_silero_vad

from build_pilot_manifest import LOCK, atomic_write, digest, dump_json, read_config


def words(text):
    # Пилотная нормализация: цифры остаются цифрами, дефис разделяет слова.
    return " ".join(re.findall(r"[^\W_]+", text.lower().replace("ё", "е"), re.UNICODE))


def errors(reference, hypothesis):
    ref = words(reference)
    if not ref:
        raise ValueError("Пустой нормализованный речевой эталон")
    result = jiwer.process_words(ref, words(hypothesis))
    return [result.substitutions, result.deletions, result.insertions, len(ref.split())]


def summary(rows):
    noise = [r for r in rows if r["label"] == "non_speech"]
    false_text = [r for r in noise if r["text"].strip()]
    totals = [0] * 4
    for row in rows:
        if row["label"] == "speech":
            counts = errors(Path(row["ref_path"]).read_text(encoding="utf-8"), row["text"])
            totals = [a + b for a, b in zip(totals, counts)]
    return dict(n=len(rows), noise=len(noise), false_text=len(false_text),
                provisional_hr_pct=100 * len(false_text) / len(noise),
                false_recordings=len({r["group_id"] for r in false_text}),
                s_d_i_n=totals, wer_pct=100 * sum(totals[:3]) / totals[3])


def load_models(lock, paths):
    spec = lock["whisper"]
    if whisper._MODELS[spec["model"]].split("/")[-2] != spec["sha256"]:
        raise ValueError("SHA256 весов Whisper отличается от lock")
    model = whisper.load_model(spec["model"], device=paths["device"],
                               download_root=str(paths["weights"]))
    vad = load_silero_vad(onnx=False).eval()
    return model, vad


@torch.inference_mode()
def predict(pcm, models, lock):
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    model, vad = models
    vad.reset_states()
    frame = lock["silero"]["frame_samples"]
    padded = np.pad(audio, (0, -len(audio) % frame))
    probs = [float(vad(torch.from_numpy(chunk), lock["sample_rate"]).item())
             for chunk in padded.reshape(-1, frame)]
    result = model.transcribe(audio, **lock["whisper"]["options"])
    segments = result["segments"]
    return dict(text=result["text"], segments=segments, vad_probs=probs,
                no_emitted_segments=not segments,
                vad_fraction=float(np.mean(np.array(probs) >= lock["silero"]["threshold"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["E00", "E01"])
    parser.add_argument("--paths", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    paths, lock = read_config(args.paths), read_config(LOCK)
    torch.manual_seed(lock["seed"])
    torch.set_num_threads(1)
    versions = {pkg: meta.version(pkg) for pkg in
                ("openai-whisper", "silero-vad", "torch", "torchaudio", "numpy", "jiwer")}
    for pkg, section in [("openai-whisper", "whisper"), ("silero-vad", "silero")]:
        if versions[pkg] != lock[section]["package_version"]:
            raise ValueError(f"Версия {pkg} отличается от lock")
    if (lock["silero"]["backend"], lock["silero"]["device"], lock["silero"]["reset_per_clip"]) != (
            "torchscript", "cpu", True):
        raise ValueError("Неподдерживаемые параметры Silero")
    manifest = Path(paths["manifest"]).read_bytes()
    rows = [json.loads(line) for line in manifest.splitlines()]
    for label in ("speech", "non_speech"):
        if sum(row["label"] == label for row in rows) != 100:
            raise ValueError(f"Требуется 100 клипов {label}")
    if (len(rows) != 200 or len({r["clip_id"] for r in rows}) != 200
            or len({r["audio_hash"] for r in rows}) != 200
            or any(r["split"] != "dev_fit" for r in rows)):
        raise ValueError("Неверное покрытие dev_fit")
    device = torch.device(paths["device"])
    settings = dict(lock=lock, versions=versions, device=str(device),
                    hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                    runner_sha256=digest(Path(__file__).read_bytes()))
    signature = digest(dump_json(settings).encode())
    identity = dict(inference_signature=signature, manifest_sha256=digest(manifest))
    root = Path(paths["runs"])
    zero = bytes(2 * lock["sample_rate"])
    if args.experiment == "E00":
        # Контроль метрик не зависит от того, что модель скажет на тишине.
        if errors("раз два", "") != [0, 2, 0, 2]:
            raise AssertionError("Полный пропуск должен дать два удаления")
        selected = [next(r for r in rows if r["label"] == label)
                    for label in ("speech", "non_speech")]
        silence = dict(selected[1], clip_id="control-zero", source="synthetic",
                       recording_id="zero", group_id="control:zero", audio_path=None,
                       audio_hash=digest(zero), duration=1.0, end=1.0, sound_type="silence",
                       source_version="v1", review_status="generated")
        rows = selected + [silence]
        check = summary([dict(rows[0], text=""), dict(rows[1], text="  "), dict(silence, text=".")])
        if check["provisional_hr_pct"] != 50 or check["wer_pct"] != 100:
            raise AssertionError("Неверный результат контроля HR/WER")
    else:
        smoke = json.loads((root / "E00/summary.json").read_text())
        if any(smoke[k] != value for k, value in identity.items()):
            raise ValueError("Конфигурация или манифест изменились. Повторите E00")
    models = None
    predictions = []
    hits = 0
    for row in rows:
        print(f"{args.experiment} {row['clip_id']}", flush=True)
        pcm = Path(row["audio_path"]).read_bytes() if row["audio_path"] else zero
        if digest(pcm) != row["audio_hash"]:
            raise ValueError(f"Неверный хеш аудио: {row['clip_id']}")
        key = digest((signature + row["audio_hash"]).encode())
        cached = Path(paths["predictions"]) / (key + ".json")
        if cached.exists():
            output = json.loads(cached.read_text())
            hits += 1
        else:
            if models is None:
                models = load_models(lock, paths)
            tick = time.monotonic()
            output = predict(pcm, models, lock)
            output["inference_seconds"] = time.monotonic() - tick
            atomic_write(cached, dump_json(output).encode())
        predictions.append(dict(row, **output, cache_key=key, status="ok"))
    result = summary(predictions)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(identity, settings=settings, cache_hits=hits,
                  wall_seconds=time.monotonic() - started,
                  peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    folder = root / args.experiment
    atomic_write(folder / "predictions.jsonl",
                 "".join(dump_json(r) + "\n" for r in predictions).encode())
    atomic_write(folder / "summary.json", dump_json(result).encode())
    print(dump_json(result))


if __name__ == "__main__":
    main()
