"""
Генерация текста в стиле русской классики с помощью обученной модели.

Запуск:
    python generate.py
    python generate.py --prompt "Наташа вошла в зал"
    python generate.py --model output/final --length 300 --samples 3
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "output/final"               # путь к fine-tuned модели (создается train.py)
DEFAULT_PROMPT = "Он долго смотрел в окно"   # промпт по умолчанию
DEFAULT_LENGTH = 200                          # максимум новых токенов
DEFAULT_SAMPLES = 5                           # количество вариантов генерации
DEFAULT_TEMPERATURE = 0.9                     # <1 - более предсказуемый текст, >1 - более случайный
DEFAULT_TOP_P = 0.92                          # nucleus sampling - выбор из 92% вероятностной массы


def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    num_samples: int,
) -> list[str]:
    # Определяем устройство модели (GPU или CPU)
    device = next(model.parameters()).device
    inputs = tokenizer(str(prompt), return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # Генерация без подсчета градиентов (экономия памяти)
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,    # сколько новых токенов генерировать
            do_sample=True,                    # стохастический сэмплинг (не greedy)
            temperature=temperature,           # масштаб логитов перед softmax
            top_p=top_p,                       # nucleus sampling - отсекает маловероятные токены
            num_return_sequences=num_samples,  # сколько вариантов сгенерировать параллельно
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,            # штраф за повторение уже сгенерированных токенов
        )

    results = []
    for output in outputs:
        # Отрезаем входной промпт из результата - оставляем только сгенерированные токены
        new_tokens = output[input_ids.shape[-1]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        results.append(text)

    return results


def main():
    parser = argparse.ArgumentParser(description="Генерация текста в стиле русской классики")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Путь к модели")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Начало текста")
    parser.add_argument("--length", type=int, default=DEFAULT_LENGTH, help="Длина генерации в токенах")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="Количество вариантов")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE, help="Температура (0.5–1.2)")
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P, help="Top-p сэмплинг")
    args = parser.parse_args()

    print(f"Загружаем модель из: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()

    if args.prompt == DEFAULT_PROMPT:
        user_input = input("Введите начало текста (Enter для дефолтного): ").strip()
        if user_input:
            args.prompt = user_input

    print(f'\nПромпт: "{args.prompt}"')
    print(f"Генерируем {args.samples} вариантов по ~{args.length} токенов...\n")
    print("=" * 60)

    samples = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.length,
        temperature=args.temperature,
        top_p=args.top_p,
        num_samples=args.samples,
    )

    for i, text in enumerate(samples, 1):
        print(f"\n[Вариант {i}]\n{args.prompt}{text}")
        print("-" * 60)


if __name__ == "__main__":
    main()
