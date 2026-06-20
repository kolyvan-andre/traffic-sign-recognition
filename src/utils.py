"""Вспомогательные функции: пути проекта, метки времени, работа с метриками."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def get_project_root() -> Path:
    """Возвращает корень проекта (родитель каталога ``src``)."""
    return Path(__file__).resolve().parent.parent


def get_timestamp() -> str:
    """Текущая метка времени в формате ``YYYYMMDD_HHMMSS``."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_metrics(metrics: dict, model_name: str) -> Path:
    """Сохраняет метрики в ``experiments/{model_name}_{timestamp}.json``.

    Возвращает путь к созданному файлу.
    """
    experiments_dir = get_project_root() / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    path = experiments_dir / f"{model_name}_{get_timestamp()}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return path


def load_all_metrics() -> list[dict]:
    """Читает все ``experiments/*.json`` (кроме истории демо) в список словарей."""
    experiments_dir = get_project_root() / "experiments"
    if not experiments_dir.exists():
        return []

    results: list[dict] = []
    for path in sorted(experiments_dir.glob("*.json")):
        # Историю запросов демо в сравнение не включаем
        if path.name == "demo_history.json":
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        # Запоминаем источник, чтобы можно было сопоставить с файлом
        data.setdefault("_source", path.name)
        results.append(data)
    return results


def get_model_path(model_name: str, timestamp: str) -> Path:
    """Путь к файлу весов ``models/{model_name}_{timestamp}.pth``."""
    models_dir = get_project_root() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir / f"{model_name}_{timestamp}.pth"
