"""Собрать внутренний dev_fit из MUSAN/noise и train-манифеста Golos."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import tempfile
import wave
from pathlib import Path

import yaml


LOCK = Path("configs/whisper_vad.lock.yaml")
COUNT = 100


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def dump_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def read_pcm(path, rate, limit):
    # Для mono PCM16 без ресемплинга читаем те же байты напрямую.
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, rate):
                return wav.readframes(rate * limit)
    except wave.Error:
        pass
    from imageio_ffmpeg import get_ffmpeg_exe

    cmd = [get_ffmpeg_exe(), "-v", "error", "-xerror", "-nostdin", "-i", str(path),
           "-t", str(limit), "-map", "0:a:0", "-ac", "1", "-ar", str(rate),
           "-f", "s16le", "pipe:1"]
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout


def speech_candidates(paths):
    root = Path(paths["golos_audio_root"]).resolve()
    manifest = Path(paths["golos_train_jsonl"])
    candidates = []
    seen = set()
    with manifest.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            rel = Path(row["audio_filepath"])
            if ("test" in rel.parts or "test" in manifest.parts
                    or str(row.get("split", "train")).lower() not in {"train", "training"}):
                raise ValueError(f"Требуется официальный train, строка {line_no}")
            path = (root / rel).resolve()
            rel = path.relative_to(root).as_posix()
            if rel in seen:
                raise ValueError(f"Повтор audio_filepath: {rel}")
            if not path.is_file():  # Общий индекс может описывать и другие шарды.
                continue
            seen.add(rel)
            text = row["text"].strip()
            if text:
                candidates.append((rel, path, row.get("recording_id") or rel,
                                   row.get("speaker_id"), text))
    return candidates


def select(source, candidates, paths, lock, used_hashes):
    rate = lock["sample_rate"]
    speech = source == "golos"
    rng = random.Random(lock["seed"])
    candidates.sort(key=lambda item: item[0])
    rng.shuffle(candidates)
    rows = []
    for rel, path, recording, speaker, text in candidates:
        # Запас в секунду позволяет выявить слишком длинную речевую реплику.
        pcm = read_pcm(path, rate, 31 if speech else 10)
        duration = len(pcm) / (2 * rate)
        if not pcm:
            raise ValueError(f"Пустое аудио: {path}")
        audio_hash = digest(pcm)
        if duration > 30 or audio_hash in used_hashes:
            continue
        used_hashes.add(audio_hash)
        folder = Path(paths["prepared"])
        audio = folder / (audio_hash + ".s16le")
        atomic_write(audio, pcm)
        ref = None
        if speech:
            ref_data = (text + "\n").encode()
            ref = folder / (digest(ref_data) + ".txt")
            atomic_write(ref, ref_data)
        has_speaker = speaker is not None and str(speaker).strip() != ""
        group = f"speaker:{speaker}" if has_speaker else f"recording:{recording}"
        rows.append(dict(clip_id=source + "-" + digest(rel.encode())[:20],
                         source=source, source_version=paths[source + "_version"],
                         recording_id=recording, speaker_id=speaker if has_speaker else None,
                         group_id=f"{source}:{group}", split="dev_fit", start=0.0,
                         end=duration, duration=duration, audio_hash=audio_hash,
                         audio_path=str(audio), label="speech" if speech else "non_speech",
                         sound_type="speech" if speech else "noise",
                         ref_path=str(ref) if ref else None,
                         review_status="corpus_transcript" if speech else "pending_listen"))
        if len(rows) == COUNT:
            return rows
    raise ValueError(f"{source}: пригодны {len(rows)} из требуемых {COUNT} клипов")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    paths = read_config(parser.parse_args().paths)
    lock = read_config(LOCK)
    noise = Path(paths["musan_root"]) / "noise"
    candidates = [(p.relative_to(noise).as_posix(), p, p.relative_to(noise).as_posix(),
                   None, None) for p in noise.rglob("*.wav")]
    hashes = set()
    rows = select("musan", candidates, paths, lock, hashes)
    rows.extend(select("golos", speech_candidates(paths), paths, lock, hashes))
    assert len({r["clip_id"] for r in rows}) == 2 * COUNT
    atomic_write(Path(paths["manifest"]), "".join(dump_json(r) + "\n" for r in rows).encode())
    print(f"{paths['manifest']}: {COUNT} MUSAN + {COUNT} Golos, dev_fit")


if __name__ == "__main__":
    main()
