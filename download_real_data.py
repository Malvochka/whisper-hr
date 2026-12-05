import os, json, random
from huggingface_hub import hf_hub_download, list_repo_files
from datasets import load_dataset, Audio
import soundfile as sf

# 1. Скачиваем 100 шумов из MUSAN
print("Скачиваем 100 файлов шума из MUSAN (HuggingFace)...")
os.makedirs("data/musan/noise", exist_ok=True)
files = list_repo_files("FluidInference/musan", repo_type="dataset")
noise_files = [f for f in files if f.startswith("noise/free-sound/") or f.startswith("noise/sound-bible/")]
random.seed(42)
random.shuffle(noise_files)
selected_noise = noise_files[:100]

for i, f in enumerate(selected_noise):
    path = hf_hub_download(repo_id="FluidInference/musan", filename=f, repo_type="dataset")
    os.system(f"cp {path} data/musan/noise/noise_{i}.wav")

# 2. Скачиваем 100 реплик из Golos Crowd
print("Скачиваем 100 реплик из Golos Crowd (HuggingFace)...")
os.makedirs("data/golos/train", exist_ok=True)
# Отключаем автоматическое декодирование аудио
ds = load_dataset("bond005/sberdevices_golos_10h_crowd", split="train[:100]")
ds = ds.cast_column("audio", Audio(decode=False))

jsonl_data = []
for i, item in enumerate(ds):
    path = f"data/golos/train/speech_{i}.wav"
    # Читаем байты аудио и сохраняем через soundfile
    audio_bytes = item["audio"]["bytes"]
    with open("temp_audio.wav", "wb") as f:
        f.write(audio_bytes)
    data, samplerate = sf.read("temp_audio.wav")
    sf.write(path, data, samplerate)
    
    jsonl_data.append({
        "audio_filepath": f"speech_{i}.wav",
        "text": item["transcription"].lower()
    })

# Удаляем временный файл
if os.path.exists("temp_audio.wav"):
    os.remove("temp_audio.wav")

with open("data/golos/train/manifest.jsonl", "w", encoding="utf-8") as f:
    for line in jsonl_data:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print("Все реальные данные успешно скачаны и сохранены!")
