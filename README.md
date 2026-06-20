# Классификация дорожных знаков (RTSD-R1)

Сравнение 5 архитектур нейросетей для классификации российских дорожных знаков.
Датасет — **RTSD-R1**, **67 классов**.

## Стек

Python 3.10+, PyTorch, timm, albumentations, Gradio, scikit-learn.
Обучение — в Google Colab (GPU), локально — инференс и демо.

## Структура проекта

```
traffic_sign_recognition/
├── src/
│   ├── dataset.py          # DataLoader, аугментации, сплиты train/val/test
│   ├── train.py            # единый цикл обучения (выбор архитектуры через --model)
│   ├── evaluate.py         # метрики, confusion matrix, сравнение архитектур
│   └── utils.py            # пути, метки времени, работа с метриками
├── app/
│   └── demo.py             # Gradio-демо: фото → топ-5 предсказаний
├── reports/
│   └── generate_report.py  # генерация Excel/PDF отчётов
├── notebooks/
│   └── 01_EDA.ipynb        # разведочный анализ датасета
├── experiments/            # *.json — единственный источник правды о результатах
├── models/                 # веса *.pth (синхронизация через Google Drive)
├── data/                   # датасет RTSD-R1 (не в git)
└── requirements.txt
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Подготовка данных

Датасет ожидается в структуре каталогов по сплитам и классам:

```
data/rtsd-r1/
├── train/
│   ├── class_00/ *.png
│   ├── class_01/ *.png
│   └── ...
├── val/
└── test/
```

## Обучение

Все 5 архитектур обучаются единым скриптом — меняется только флаг `--model`
(имя строго по конвенции timm):

```bash
python -m src.train --model resnet50               --data-dir data/rtsd-r1
python -m src.train --model efficientnet_b2        --data-dir data/rtsd-r1
python -m src.train --model mobilenetv3_large_100  --data-dir data/rtsd-r1
python -m src.train --model vit_small_patch16_224  --data-dir data/rtsd-r1
python -m src.train --model convnext_tiny          --data-dir data/rtsd-r1
```

Доп. аргументы: `--epochs 20 --lr 1e-3 --batch-size 32 --img-size 224 --device cuda`.

Лучшие веса сохраняются в `models/{model}_{timestamp}.pth`, метрики каждой эпохи —
в `experiments/{model}_{timestamp}.json`.

## Оценка и сравнение

```bash
python -m src.evaluate          # таблица сравнения всех архитектур
```

## Демо

Модель загружается один раз при старте:

```bash
python -m app.demo --model-path models/resnet50_YYYYMMDD_HHMMSS.pth --model resnet50
```

## Отчёты

```bash
python -m reports.generate_report   # comparison.xlsx и comparison.pdf
```

## Синхронизация

- Код — через git + GitHub.
- Веса моделей — через Google Drive.
