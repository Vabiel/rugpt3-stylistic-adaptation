"""
Генерация графиков и таблиц метрик обучения для отчета.
Читает output/trainer_state.json, сохраняет PNG и CSV в output/plots/.

Запуск:
    python visualize.py
    python visualize.py --state output/final/trainer_state.json
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

DEFAULT_STATE = "output/trainer_state.json"   # файл метрик, создается HuggingFace Trainer
PLOTS_DIR = Path("output/plots")              # директория для графиков и таблиц

# Стиль графиков - убираем верхнюю/правую рамку, добавляем сетку
plt.rcParams.update({
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Цветовая палитра: синий - train, красный - eval, зеленый - learning rate
COLORS = {
    "train": "#2563eb",
    "eval": "#dc2626",
    "lr": "#16a34a",
    "perplexity_train": "#2563eb",
    "perplexity_eval": "#dc2626",
}


def load_state(path: str) -> dict:
    """Загрузка trainer_state.json - ищет по указанному пути, затем в fallback-локациях."""
    state_path = Path(path)
    if not state_path.exists():
        # Ищем trainer_state.json во всех возможных местах (final => чекпоинты по убыванию)
        candidates = [
            Path("output/final/trainer_state.json"),
        ]
        # Добавляем все чекпоинты (по убыванию номера - берем самый свежий)
        output_dir = Path("output")
        if output_dir.exists():
            checkpoints = sorted(output_dir.glob("checkpoint-*/trainer_state.json"), reverse=True)
            candidates.extend(checkpoints)

        for candidate in candidates:
            if candidate.exists():
                state_path = candidate
                break
        else:
            raise FileNotFoundError(
                f"trainer_state.json не найден: {path}\n"
                "Запустите обучение перед визуализацией."
            )
    print(f"Читаем метрики из: {state_path}")
    return json.loads(state_path.read_text(encoding="utf-8"))


def extract_metrics(log_history: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяем записи log_history на train-шаги и eval-шаги.

    Trainer записывает train loss каждые logging_steps (50) шагов,
    а eval loss - каждые eval_steps (500) шагов. Эти записи различаются
    по наличию ключей: 'loss' (train) vs 'eval_loss' (eval).
    Дополнительно вычисляем perplexity = exp(loss) для обоих.
    """
    train_rows, eval_rows = [], []

    for entry in log_history:
        step = entry.get("step", 0)
        # Train-запись: содержит 'loss', но НЕ 'eval_loss'
        if "loss" in entry and "eval_loss" not in entry:
            train_rows.append({
                "step": step,
                "loss": entry["loss"],
                "learning_rate": entry.get("learning_rate", float("nan")),
                "epoch": entry.get("epoch", float("nan")),
            })
        # Eval-запись: содержит 'eval_loss'
        if "eval_loss" in entry:
            eval_rows.append({
                "step": step,
                "eval_loss": entry["eval_loss"],
                "eval_runtime": entry.get("eval_runtime", float("nan")),
                "epoch": entry.get("epoch", float("nan")),
            })

    train_df = pd.DataFrame(train_rows)
    eval_df = pd.DataFrame(eval_rows)

    # Perplexity = exp(loss). Ограничиваем loss ≤ 20 чтобы избежать overflow (exp(20) ≈ 485M)
    if not train_df.empty:
        train_df["perplexity"] = train_df["loss"].apply(lambda x: math.exp(min(x, 20)))
    if not eval_df.empty:
        eval_df["perplexity"] = eval_df["eval_loss"].apply(lambda x: math.exp(min(x, 20)))

    return train_df, eval_df


def plot_loss(train_df: pd.DataFrame, eval_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))

    if not train_df.empty:
        ax.plot(train_df["step"], train_df["loss"],
                color=COLORS["train"], linewidth=1.5, alpha=0.8, label="Train loss")

    if not eval_df.empty:
        ax.plot(eval_df["step"], eval_df["eval_loss"],
                color=COLORS["eval"], linewidth=2, marker="o", markersize=5, label="Val loss")

    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (cross-entropy)")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    path = out_dir / "loss.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_perplexity(train_df: pd.DataFrame, eval_df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))

    if not train_df.empty:
        ax.plot(train_df["step"], train_df["perplexity"],
                color=COLORS["perplexity_train"], linewidth=1.5, alpha=0.8, label="Train perplexity")

    if not eval_df.empty:
        ax.plot(eval_df["step"], eval_df["perplexity"],
                color=COLORS["perplexity_eval"], linewidth=2, marker="o", markersize=5, label="Val perplexity")

    ax.set_xlabel("Шаг обучения")
    ax.set_ylabel("Perplexity")
    ax.set_title("Perplexity (exp(loss)) - чем ниже, тем лучше")
    ax.legend()
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    path = out_dir / "perplexity.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_learning_rate(train_df: pd.DataFrame, out_dir: Path):
    if train_df.empty or train_df["learning_rate"].isna().all():
        return None

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(train_df["step"], train_df["learning_rate"],
            color=COLORS["lr"], linewidth=1.5)
    ax.set_xlabel("Шаг обучения")
    ax.set_ylabel("Learning Rate")
    ax.set_title("График изменения скорости обучения")
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2e"))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    path = out_dir / "learning_rate.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_loss_and_lr(train_df: pd.DataFrame, eval_df: pd.DataFrame, out_dir: Path) -> Path:
    """Комбинированный график loss + LR на двух Y-осях - удобно для отчета.
    Левая ось - loss (train + val), правая ось - learning rate (пунктир)."""
    fig, ax1 = plt.subplots(figsize=(12, 5))

    if not train_df.empty:
        ax1.plot(train_df["step"], train_df["loss"],
                 color=COLORS["train"], linewidth=1.2, alpha=0.7, label="Train loss")
    if not eval_df.empty:
        ax1.plot(eval_df["step"], eval_df["eval_loss"],
                 color=COLORS["eval"], linewidth=2, marker="o", markersize=5, label="Val loss")

    ax1.set_xlabel("Шаг обучения")
    ax1.set_ylabel("Loss")
    ax1.tick_params(axis="y")

    if not train_df.empty and not train_df["learning_rate"].isna().all():
        ax2 = ax1.twinx()
        ax2.plot(train_df["step"], train_df["learning_rate"],
                 color=COLORS["lr"], linewidth=1, linestyle="--", alpha=0.6, label="LR")
        ax2.set_ylabel("Learning Rate", color=COLORS["lr"])
        ax2.tick_params(axis="y", labelcolor=COLORS["lr"])
        ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
        ax2.spines["right"].set_visible(True)

    lines1, labels1 = ax1.get_legend_handles_labels()
    if not train_df.empty and not train_df["learning_rate"].isna().all():
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    else:
        ax1.legend()

    ax1.set_title("Loss и Learning Rate")
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    path = out_dir / "loss_and_lr.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_summary(state: dict, train_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """Собираем итоговую сводку метрик обучения для summary.json."""
    summary = {
        "model": state.get("best_model_checkpoint", "-"),
        "total_steps": state.get("global_step", "-"),
        "total_epochs": round(state.get("epoch", 0), 2),
        "best_eval_loss": None,
        "best_eval_perplexity": None,
        "final_train_loss": None,
        "final_train_perplexity": None,
    }

    if not eval_df.empty:
        best_idx = eval_df["eval_loss"].idxmin()
        summary["best_eval_loss"] = round(eval_df.loc[best_idx, "eval_loss"], 4)
        summary["best_eval_perplexity"] = round(eval_df.loc[best_idx, "perplexity"], 2)
        summary["best_step"] = int(eval_df.loc[best_idx, "step"])

    if not train_df.empty:
        last = train_df.iloc[-1]
        summary["final_train_loss"] = round(last["loss"], 4)
        summary["final_train_perplexity"] = round(last["perplexity"], 2)

    return summary


def save_tables(train_df: pd.DataFrame, eval_df: pd.DataFrame,
                summary: dict, out_dir: Path):
    # Итоговые метрики JSON
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Полная история - CSV для вставки в отчет
    if not train_df.empty:
        train_df.round(6).to_csv(out_dir / "train_log.csv", index=False, encoding="utf-8")

    if not eval_df.empty:
        eval_df.round(6).to_csv(out_dir / "eval_log.csv", index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=str, default=DEFAULT_STATE,
                        help="Путь к trainer_state.json")
    args = parser.parse_args()

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    state = load_state(args.state)
    log_history = state.get("log_history", [])

    if not log_history:
        print("Нет данных в log_history - возможно, обучение еще не завершено.")
        return

    train_df, eval_df = extract_metrics(log_history)
    print(f"Train-шагов: {len(train_df)}, eval-точек: {len(eval_df)}")

    print("Генерируем графики...")
    paths = []

    paths.append(plot_loss(train_df, eval_df, PLOTS_DIR))
    paths.append(plot_perplexity(train_df, eval_df, PLOTS_DIR))
    paths.append(plot_loss_and_lr(train_df, eval_df, PLOTS_DIR))

    lr_path = plot_learning_rate(train_df, PLOTS_DIR)
    if lr_path:
        paths.append(lr_path)

    summary = build_summary(state, train_df, eval_df)
    save_tables(train_df, eval_df, summary, PLOTS_DIR)

    print("\nСохранено:")
    for p in paths:
        print(f"  {p}")
    print(f"  {PLOTS_DIR / 'summary.json'}")
    print(f"  {PLOTS_DIR / 'train_log.csv'}")
    if not eval_df.empty:
        print(f"  {PLOTS_DIR / 'eval_log.csv'}")

    print("\nСводка по обучению:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
