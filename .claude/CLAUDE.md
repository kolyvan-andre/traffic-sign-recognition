# CLAUDE.md — классификация дорожных знаков (RTSD-R1)

Проектные правила. Дополняют и переопределяют глобальный `~/.claude/CLAUDE.md`.

## Проект

- **Задача:** классификация российских дорожных знаков, датасет **RTSD-R1**, **67 классов**.
- **Стек:** Python 3.10+, PyTorch, timm, albumentations, Gradio, scikit-learn.
- **Среда обучения:** Google Colab (GPU). Локально — только инференс и демо.
- **Синхронизация:** код через git + GitHub, веса моделей через Google Drive.

## Архитектура проекта

- `src/dataset.py` — DataLoader, аугментации, сплит train/val/test.
- `src/train.py` — цикл обучения, аргументы CLI, сохранение метрик в JSON.
- `src/evaluate.py` — метрики (accuracy/precision/recall/F1), confusion matrix.
- `src/utils.py` — вспомогательные функции: логирование, пути, конвертации.
- `app/demo.py` — Gradio-интерфейс: загрузка фото → предсказание + уверенность.
- `reports/generate_report.py` — генерация PDF/Excel из `experiments/*.json`.

## Naming conventions

- Файлы моделей: `models/{arch_name}_{timestamp}.pth`
- Файлы метрик: `experiments/{arch_name}_{timestamp}.json`
- Архитектуры называть **строго по timm**:
  `resnet50`, `efficientnet_b2`, `mobilenetv3_large_100`,
  `vit_small_patch16_224`, `convnext_tiny`.

## Правила этого проекта

- Все 5 архитектур обучаются через **единый** `src/train.py` — меняется только флаг `--model`.
- Никакой логики, специфичной для одной архитектуры, внутри `train.py`.
- `experiments/*.json` — **единственный источник правды** о результатах. Не хардкодить метрики.
- Gradio-демо загружает модель **один раз при старте**, не при каждом запросе.

## Запуск скриптов
Все скрипты запускать из корня проекта через `-m`:
- `python -m src.train --model resnet50 --epochs 20`
- `python -m src.evaluate --model-path models/resnet50_....pth`
- `python -m app.demo --model-path models/resnet50_....pth`
- `python -m reports.generate_report`

Никогда не запускать как `python src/train.py` — сломается импорт.
