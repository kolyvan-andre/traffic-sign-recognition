"""Оценка моделей на test, confusion matrix и сравнение архитектур."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.dataset import CLASS_NAMES, get_dataloaders
from src.train import build_model
from src.utils import load_all_metrics


@torch.no_grad()
def evaluate_model(
    model_path: str | Path,
    data_dir: str | Path,
    model_name: str,
    img_size: int = 224,
    device: str = "cuda",
) -> dict:
    """Загружает веса, прогоняет test set и возвращает полный отчёт.

    Отчёт включает accuracy/precision/recall/F1 (macro), среднее время инференса
    на изображение (мс), размер файла модели (МБ) и сырые предсказания.
    """
    model_path = Path(model_path)
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"

    num_classes = len(CLASS_NAMES)
    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()

    loaders = get_dataloaders(data_dir, img_size=img_size, batch_size=32, num_workers=2)
    test_loader = loaders["test"]

    y_true: list[int] = []
    y_pred: list[int] = []
    total_time = 0.0
    total_images = 0

    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)

        start = time.perf_counter()
        outputs = model(images)
        if device == "cuda":
            torch.cuda.synchronize()
        total_time += time.perf_counter() - start

        preds = outputs.argmax(dim=1).cpu().numpy()
        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().tolist())
        total_images += images.size(0)

    avg_inference_ms = (total_time / max(total_images, 1)) * 1000.0
    size_mb = model_path.stat().st_size / (1024 * 1024)

    report = {
        "model": model_name,
        "best_accuracy": accuracy_score(y_true, y_pred),
        "best_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "best_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "best_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "avg_inference_ms": avg_inference_ms,
        "size_mb": size_mb,
        "y_true": y_true,
        "y_pred": y_pred,
    }
    return report


def plot_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    save_path: str | Path,
) -> Path:
    """Строит и сохраняет confusion matrix в файл."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig_side = max(12, len(class_names) * 0.25)
    plt.figure(figsize=(fig_side, fig_side))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Предсказание")
    plt.ylabel("Истина")
    plt.title("Confusion matrix")
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    return save_path


def compare_architectures() -> list[dict]:
    """Читает все эксперименты и печатает таблицу сравнения архитектур."""
    metrics = load_all_metrics()
    if not metrics:
        print("Нет данных экспериментов в experiments/*.json")
        return []

    header = f"{'model':<28}{'best_acc':>10}{'best_f1':>10}{'infer_ms':>10}{'size_mb':>10}"
    print(header)
    print("-" * len(header))
    for m in sorted(metrics, key=lambda x: x.get("best_accuracy", 0.0), reverse=True):
        print(
            f"{m.get('model', '?'):<28}"
            f"{m.get('best_accuracy', 0.0):>10.4f}"
            f"{m.get('best_f1', 0.0):>10.4f}"
            f"{m.get('avg_inference_ms', 0.0):>10.2f}"
            f"{m.get('size_mb', 0.0):>10.2f}"
        )
    return metrics


if __name__ == "__main__":
    compare_architectures()
