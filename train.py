"""
Fine-tuning ruGPT-3 small на корпусе русской классической литературы.
Модель: sberbank-ai/rugpt3small_based_on_gpt2

Запуск:
    python train.py

Для продолжения с чекпоинта:
    python train.py --resume output/checkpoint-XXXX
"""

import argparse
from pathlib import Path

import torch

from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# Предобученная русскоязычная GPT-2 модель от Сбера (164M параметров)
MODEL_NAME = "sberbank-ai/rugpt3small_based_on_gpt2"
TRAIN_FILE = Path("data/train.txt")       # обучающий корпус (формируется prepare_data.py)
VAL_FILE = Path("data/val.txt")           # валидационный корпус
OUTPUT_DIR = Path("output")               # чекпоинты и финальная модель

# Длина одного обучающего блока в токенах.
# 512 ≈ 1-2 абзаца прозы; компромисс между контекстом и потреблением VRAM.
BLOCK_SIZE = 512


def load_corpus(path: Path) -> list[str]:
    """Нарезаем текст на абзацы - каждый абзац отдельный пример.

    Разделитель - двойной перенос строки (так склеены произведения в prepare_data.py).
    Абзацы короче 50 символов отбрасываются (заголовки, пустые строки).
    """
    text = path.read_text(encoding="utf-8")
    chunks = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    return chunks


def tokenize_and_chunk(texts: list[str], tokenizer) -> Dataset:
    """Токенизируем абзацы и собираем в блоки фиксированного размера.

    1. Каждый абзац => последовательность token ID (BPE, без обрезки/паддинга).
    2. Все token ID конкатенируются в одну длинную цепочку.
    3. Цепочка нарезается на блоки по BLOCK_SIZE (512) токенов.
       Неполный хвост отбрасывается - так используется 100% данных
       (в отличие от truncation/padding по отдельным абзацам).
    4. labels = input_ids - модель учится предсказывать каждый следующий токен
       (сдвиг на 1 позицию выполняется внутри GPT-2 автоматически).
    """
    dataset = Dataset.from_dict({"text": texts})

    def tokenize(batch):
        # truncation=False - не обрезаем длинные абзацы, они войдут в конкатенацию целиком
        return tokenizer(batch["text"], truncation=False, padding=False)

    tokenized = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing",
    )

    def group_into_blocks(examples):
        # Конкатенируем все token ID в одну длинную последовательность
        concatenated = {k: sum(examples[k], []) for k in examples}
        # Округляем вниз до кратного BLOCK_SIZE (отбрасываем хвост)
        total = len(concatenated["input_ids"])
        total = (total // BLOCK_SIZE) * BLOCK_SIZE
        # Нарезаем на блоки одинаковой длины
        result = {
            k: [v[i : i + BLOCK_SIZE] for i in range(0, total, BLOCK_SIZE)]
            for k, v in concatenated.items()
        }
        # Целевые метки = входные токены (авторегрессивная задача)
        result["labels"] = result["input_ids"].copy()
        return result

    chunked = tokenized.map(
        group_into_blocks,
        batched=True,
        desc="Chunking",
    )

    return chunked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Путь к чекпоинту")
    args = parser.parse_args()

    # Загрузка предобученной модели и токенизатора
    print(f"Загружаем токенизатор и модель: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    num_params = sum(p.numel() for p in model.parameters()) / 1_000_000
    use_cuda = torch.cuda.is_available()
    print(f"Параметров модели: {num_params:.0f}M")
    print(f"CUDA: {'доступна - ' + torch.cuda.get_device_name(0) if use_cuda else 'недоступна, обучение на CPU'}")

    # Загрузка и токенизация корпуса
    print("Загружаем корпус...")
    train_texts = load_corpus(TRAIN_FILE)
    val_texts = load_corpus(VAL_FILE)
    print(f"train: {len(train_texts)} абзацев, val: {len(val_texts)} абзацев")

    print("Токенизируем...")
    train_dataset = tokenize_and_chunk(train_texts, tokenizer)
    val_dataset = tokenize_and_chunk(val_texts, tokenizer)
    print(f"train: {len(train_dataset)} блоков по {BLOCK_SIZE} токенов")
    print(f"val:   {len(val_dataset)} блоков")

    # mlm=False - авторегрессивное LM (предсказание следующего токена), а не Masked LM (BERT)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Конфигурация обучения
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=10,                 # максимум эпох (реально остановится раньше через early stopping)
        per_device_train_batch_size=4,       # физический batch - ограничен 12 ГБ VRAM
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,       # эффективный batch = 4 × 8 = 32
        warmup_steps=100,                    # плавный рост LR от 0 до 5e-5 за первые 100 шагов
        learning_rate=5e-5,                  # стандартный диапазон для fine-tuning GPT-2
        weight_decay=0.01,                   # L2-регуляризация - предотвращает переобучение
        fp16=use_cuda,                       # half-precision - 2× меньше VRAM, 2× быстрее (при CUDA)
        eval_strategy="steps",               # валидация каждые eval_steps шагов
        eval_steps=500,
        save_strategy="steps",               # сохранение чекпоинта каждые save_steps шагов
        save_steps=500,
        save_total_limit=2,                  # хранить только 2 последних чекпоинта (экономия диска)
        logging_steps=50,                    # логирование train loss каждые 50 шагов
        load_best_model_at_end=True,         # по завершении загрузить лучшую модель (не последнюю)
        metric_for_best_model="eval_loss",   # критерий «лучшей» - наименьший val loss
        report_to="none",                    # отключаем wandb/tensorboard
    )

    # Запуск обучения
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        # Early stopping: если val loss не улучшается 3 eval-шага подряд - остановить обучение
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("Начинаем обучение...")
    trainer.train(resume_from_checkpoint=args.resume)  # resume - путь к чекпоинту или None

    # Сохранение финальной модели
    print(f"Сохраняем модель в {OUTPUT_DIR}/final")
    trainer.save_model(str(OUTPUT_DIR / "final"))       # веса модели
    tokenizer.save_pretrained(str(OUTPUT_DIR / "final"))  # токенизатор (нужен для генерации)
    print("Готово.")


if __name__ == "__main__":
    main()
