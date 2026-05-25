# Гайд: как скачать Gemma 4 и какой провайдер (рантайм) выбрать

Короткий практический гайд: какие бывают «провайдеры» для запуска Gemma 4 локально, как выбрать под своё железо и как именно скачать модель с Hugging Face.

> Gemma 4 от Google DeepMind вышла **2 апреля 2026** под лицензией Apache 2.0. Доступна в четырёх размерах: **E2B**, **E4B** (мобильные/лёгкие, контекст 128K), **26B A4B** (MoE) и **31B Dense** (контекст 256K). Поддерживает 140+ языков, мультимодальный вход (текст + изображения + видео), function calling и режим «thinking».

---

## 1. Что такое «провайдер» в этом контексте

Слово «провайдер» здесь означает **рантайм / движок инференса** — программу, которая загружает веса модели и отвечает на запросы. Сама модель с Hugging Face — это просто файлы весов; чтобы с ней «разговаривать», нужен рантайм.

Под разные задачи и железо подходят разные рантаймы.

## 2. Выбор рантайма под задачу

| Сценарий | Рекомендуемый рантайм | Почему |
|---|---|---|
| Просто попробовать на ноутбуке, минимум возни | **Ollama** или **LM Studio** | Одна команда / GUI, сами скачивают и квантуют |
| Mac (Apple Silicon), максимум скорости | **MLX** или **llama.cpp** (Metal) | Нативная поддержка Apple Neural Engine / Metal |
| Linux/Windows с NVIDIA, локально | **llama.cpp** (CUDA) или **Ollama** | GGUF-кванты, низкие требования к VRAM |
| Сервер на GPU, нужен throughput / OpenAI-совместимый API | **vLLM** или **SGLang** | Batching, paged attention, прод-класс |
| Файнтюнинг / LoRA | **Unsloth** или **TRL (Transformers)** | Память-эффективное обучение |
| Веб-браузер / Edge | **Transformers.js** | WebGPU, без сервера |
| NVIDIA enterprise | **NIM** / **TensorRT-LLM** | Оптимизированные образы |

**Если не уверены — берите Ollama.** Это самый простой путь: одна команда скачивает и запускает.

## 3. Выбор размера модели под железо

| Модель | VRAM/RAM (квант Q4) | Куда влезет |
|---|---|---|
| Gemma 4 E2B | ~2–3 ГБ | Телефон, любой ноутбук |
| Gemma 4 E4B | ~4–5 ГБ | Ноутбук без дискретной GPU |
| Gemma 4 26B A4B (MoE) | ~16–18 ГБ | RTX 4090 / M3 Max / две средние GPU |
| Gemma 4 31B Dense | ~20–24 ГБ | RTX 4090 / A6000 / M-series Ultra |

Цифры — для 4-битной квантизации (Q4_K_M). В fp16/bf16 умножайте примерно на 4.

## 4. Способы скачать

### Способ A — Ollama (самый простой)

```bash
# 1. Установить (Linux/Mac)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Скачать и запустить (одна команда)
ollama run gemma4:4b        # E4B, поместится почти везде
# или
ollama run gemma4:31b       # старшая, нужна жирная GPU
```

Ollama сама скачает квантованные веса и поднимет локальный API на `http://localhost:11434`.

### Способ B — llama.cpp + GGUF c Hugging Face

GGUF — это формат квантованных весов, который кушает llama.cpp.

```bash
# 1. Поставить huggingface CLI и залогиниться
pip install -U "huggingface_hub[cli]"
hf auth login         # вставить токен с https://huggingface.co/settings/tokens

# 2. Скачать конкретный GGUF (пример — E4B Q4_K_M)
hf download google/gemma-4-E4B-it-GGUF \
  gemma-4-E4B-it-Q4_K_M.gguf \
  --local-dir ./models/gemma4

# 3. Собрать или поставить llama.cpp, потом запустить
llama-server -m ./models/gemma4/gemma-4-E4B-it-Q4_K_M.gguf \
  -c 8192 --port 8080
```

Получаете OpenAI-совместимый API на `localhost:8080`.

### Способ C — Transformers (Python, полные веса)

Подходит, если нужен файнтюнинг или мультимодальный вход (изображения/видео).

```bash
pip install -U transformers accelerate torch pillow
hf auth login
```

```python
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch

model_id = "google/gemma-4-E4B-it"   # инструктированная версия
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

messages = [
    {"role": "system", "content": "Ты полезный ассистент."},
    {"role": "user", "content": "Объясни одной фразой, что такое RoPE."},
]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt"
).to(model.device)

out = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(out[0], skip_special_tokens=True))
```

### Способ D — vLLM (для сервера / прод)

```bash
pip install -U vllm
vllm serve google/gemma-4-31B-it \
  --max-model-len 65536 \
  --tensor-parallel-size 2
```

Получите OpenAI-совместимый API с батчингом.

### Способ E — LM Studio (GUI, без терминала)

1. Скачать LM Studio с `https://lmstudio.ai`.
2. Во вкладке *Discover* искать `gemma-4`.
3. Выбрать квант (Q4_K_M — золотая середина).
4. Жмёте Download → Load → Chat.

## 5. Где взять доступ и токен Hugging Face

1. Зарегистрироваться на `https://huggingface.co`.
2. Перейти на карточку модели (например `https://huggingface.co/google/gemma-4-E4B-it`) и принять лицензию (Apache 2.0, но Google всё равно просит подтвердить условия использования один раз).
3. Создать токен: `Settings → Access Tokens → New token` (тип *Read* достаточно).
4. `hf auth login` и вставить токен.

## 6. Частые грабли

- **«Out of memory»** — берите меньший размер или более агрессивную квантизацию (Q4 → Q3_K_M → Q2_K).
- **Медленно на CPU** — это нормально для 31B. На CPU реалистично крутить только E2B/E4B.
- **Gated model** — если HF пишет «You need to agree to share contact information», просто нажмите Accept на странице модели.
- **Картинки не работают** — убедитесь, что выбрана `*-it` (instruction-tuned) версия и используется `AutoModelForImageTextToText`, а не `AutoModelForCausalLM`.
- **Function calling** — в Gemma 4 нативный, но шаблон промпта зависит от рантайма. В Ollama/vLLM работает через стандартный OpenAI tool-calling API.

## 7. TL;DR

- **Хочется быстро попробовать** → `ollama run gemma4:4b`
- **Свой сервер с API** → vLLM + 31B
- **Mac** → MLX или llama.cpp
- **Эксперименты с кодом / мультимодальность** → Transformers + E4B-it

## Источники

- [Welcome Gemma 4: Frontier multimodal intelligence on device](https://huggingface.co/blog/gemma4) — официальный анонс на HF
- [Gemma 4 collection on Hugging Face](https://huggingface.co/collections/google/gemma-4) — все модели
- [Google blog: Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) — анонс от Google
- [Transformers docs: Gemma4](https://huggingface.co/docs/transformers/en/model_doc/gemma4) — API в transformers
- [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) — карточка лёгкой инструктированной модели
- [google/gemma-4-31B](https://huggingface.co/google/gemma-4-31B) — карточка старшей dense-модели
