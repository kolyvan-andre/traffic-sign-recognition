"""Единый цикл обучения для всех архитектур (выбор через --model).

Никакой логики, специфичной для конкретной архитектуры: меняется только флаг
``--model`` (имя по конвенции timm).
"""

from __future__ import annotations

import argparse

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CLASS_NAMES, get_dataloaders
from src.utils import get_timestamp, get_model_path, save_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение классификатора знаков RTSD-R1")
    parser.add_argument("--model", required=True, help="Имя архитектуры по конвенции timm")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--data-dir", required=True, help="Каталог с train/val/test")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Создаёт модель через timm с нужным числом выходов."""
    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """Один проход по обучающей выборке. Возвращает средний loss."""
    model.train()
    running_loss = 0.0
    total = 0

    for images, labels in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += images.size(0)

    return running_loss / max(total, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> dict:
    """Валидация. Возвращает ``{"loss": ..., "accuracy": ...}``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def main() -> None:
    args = parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    if device != args.device:
        print(f"[!] CUDA недоступна — переключаюсь на {device}")

    timestamp = get_timestamp()
    num_classes = len(CLASS_NAMES)

    loaders = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(args.model, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    model_path = get_model_path(args.model, timestamp)
    best_accuracy = 0.0
    epoch_history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, loaders["train"], optimizer, criterion, device
        )
        val_metrics = validate(model, loaders["val"], criterion, device)
        scheduler.step()

        print(
            f"Эпоха {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        # Сохраняем лучшую модель по val accuracy
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save(model.state_dict(), model_path)
            print(f"  ↳ новая лучшая модель сохранена: {model_path.name}")

    # Итоговые метрики эксперимента — единый источник правды
    metrics = {
        "model": args.model,
        "timestamp": timestamp,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "img_size": args.img_size,
        "num_classes": num_classes,
        "best_accuracy": best_accuracy,
        "model_path": str(model_path),
        "history": epoch_history,
    }
    metrics_path = save_metrics(metrics, args.model)
    print(f"Метрики сохранены: {metrics_path}")


if __name__ == "__main__":
    main()
