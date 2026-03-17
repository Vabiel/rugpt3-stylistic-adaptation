"""
Сбор и подготовка корпуса русской классической литературы для fine-tuning.
Читает все .txt файлы из dataset/Russian_literature, очищает и склеивает в один файл.
"""

import re
from pathlib import Path

DATASET_DIR = Path("dataset/Russian_literature")  # исходные тексты (проза, поэзия, публицистика)
OUTPUT_DIR = Path("data")                          # сюда сохраняются train.txt и val.txt
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_FILE = OUTPUT_DIR / "train.txt"
VAL_FILE = OUTPUT_DIR / "val.txt"

VAL_RATIO = 0.05       # 5% файлов каждого автора - в валидацию
MIN_TEXT_LENGTH = 500   # файлы короче 500 символов отбрасываются (заголовки, оглавления)


def clean_text(text: str) -> str:
    """Нормализация пробелов и переносов строк.

    - \r\n и \r => \n (единый формат переносов)
    - 3+ подряд переноса => максимум 2 (разделитель абзацев)
    - множественные пробелы/табы => один пробел
    - пробел перед переносом => убираем
    """
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\r', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r' \n', '\n', text)
    return text.strip()


def collect_texts() -> list[tuple[str, str, str]]:
    """Рекурсивный обход директории датасета, чтение и очистка всех .txt файлов.

    Возвращает список кортежей (автор, путь, очищенный_текст).
    Автор определяется по имени родительской папки (Tolstoy, Pushkin и т.д.).
    """
    texts = []
    for txt_path in sorted(DATASET_DIR.rglob("*.txt")):
        # Пробуем UTF-8, при ошибке - CP1251 (некоторые файлы в Windows-кодировке)
        try:
            raw = txt_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raw = txt_path.read_text(encoding="cp1251")

        text = clean_text(raw)
        if len(text) < MIN_TEXT_LENGTH:
            continue  # отбрасываем слишком короткие файлы

        # Автор - имя папки-родителя (например, Tolstoy, Pushkin)
        author = txt_path.parent.name
        texts.append((author, str(txt_path), text))

    return texts


def stratified_split(texts: list[tuple[str, str, str]], val_ratio: float):
    """Стратифицированное разбиение: берем val_ratio файлов от каждого автора.

    Гарантирует, что каждый автор представлен в валидационной выборке
    (минимум 1 файл), что делает val loss репрезентативным для всех стилей.
    seed=42 обеспечивает воспроизводимость разбиения.
    """
    import random
    random.seed(42)

    # Группируем произведения по автору
    by_author: dict[str, list[tuple[str, str, str]]] = {}
    for author, path, text in texts:
        by_author.setdefault(author, []).append((author, path, text))

    train_texts, val_texts = [], []
    for author, works in sorted(by_author.items()):
        random.shuffle(works)  # перемешиваем для случайного выбора в val
        n_val = max(1, int(len(works) * val_ratio))  # минимум 1 файл в val
        val_texts.extend(works[:n_val])
        train_texts.extend(works[n_val:])
        print(f"  {author}: {len(works)} файлов => val {n_val}, train {len(works) - n_val}")

    return train_texts, val_texts


def main():
    # Сбор и очистка всех текстов
    print("Собираем тексты...")
    texts = collect_texts()
    print(f"Найдено файлов: {len(texts)}")

    total_chars = sum(len(t) for _, _, t in texts)
    print(f"Общий объем: {total_chars / 1_000_000:.1f} МБ символов")

    # Стратифицированное разбиение по авторам
    print(f"\nСтратифицированное разбиение (val_ratio={VAL_RATIO}):")
    train_texts, val_texts = stratified_split(texts, VAL_RATIO)

    # Склейка и сохранение
    # Разделитель между произведениями - два переноса строки
    # (train.py потом разобьет по ним на абзацы)
    separator = "\n\n"

    train_corpus = separator.join(text for _, _, text in train_texts)
    val_corpus = separator.join(text for _, _, text in val_texts)

    TRAIN_FILE.write_text(train_corpus, encoding="utf-8")
    VAL_FILE.write_text(val_corpus, encoding="utf-8")

    print(f"\ntrain: {len(train_texts)} файлов => {len(train_corpus) / 1_000_000:.1f} МБ => {TRAIN_FILE}")
    print(f"val:   {len(val_texts)} файлов => {len(val_corpus) / 1_000_000:.1f} МБ => {VAL_FILE}")
    print("Готово.")


if __name__ == "__main__":
    main()
