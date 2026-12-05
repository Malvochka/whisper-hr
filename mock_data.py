import os, wave, struct, json, random, subprocess

os.makedirs("data/musan/noise", exist_ok=True)
os.makedirs("data/golos/train", exist_ok=True)

print("Генерация 100 аудиофайлов с шумом...")
for i in range(100):
    with wave.open(f"data/musan/noise/noise_{i}.wav", 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        for _ in range(16000 * 2): 
            f.writeframesraw(struct.pack('<h', int(15000 * random.uniform(-1, 1))))

print("Генерация 100 УНИКАЛЬНЫХ речевых файлов...")
jsonl_data = []
for i in range(100):
    path = f"data/golos/train/speech_{i}.wav"
    # Добавляем номер i, чтобы каждый файл был уникальным!
    text = f"Это тестовая запись номер {i}. Проверка работы скрипта."
    subprocess.run(["say", "-v", "Yuri", "-o", path, "--data-format=LEI16@16000", text])
    jsonl_data.append({"audio_filepath": f"speech_{i}.wav", "text": text.lower()})

with open("data/golos/train/manifest.jsonl", "w", encoding="utf-8") as f:
    for line in jsonl_data:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print("Готово! Уникальные данные созданы.")
