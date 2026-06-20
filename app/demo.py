"""Gradio-демо: загрузка фото знака → топ-5 предсказаний с уверенностью.

Модель загружается ОДИН раз при старте, не при каждом запросе.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")  # без GUI-бэкенда — рендерим в файл/буфер
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import CLASS_NAMES, get_transforms
from src.train import build_model
from src.utils import get_project_root

# Глобальные объекты, инициализируются один раз в load_model()
_MODEL: torch.nn.Module | None = None
_DEVICE: str = "cpu"
_IMG_SIZE: int = 224
_TRANSFORM = None

HISTORY_PATH = get_project_root() / "experiments" / "demo_history.json"


def load_model(model_path: str, model_name: str, img_size: int, device: str) -> None:
    """Однократная загрузка модели в глобальное состояние."""
    global _MODEL, _DEVICE, _IMG_SIZE, _TRANSFORM

    _DEVICE = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    _IMG_SIZE = img_size
    _TRANSFORM = get_transforms("test", img_size)

    model = build_model(model_name, num_classes=len(CLASS_NAMES), pretrained=False)
    state = torch.load(model_path, map_location=_DEVICE)
    model.load_state_dict(state)
    model.to(_DEVICE).eval()
    _MODEL = model
    print(f"Модель {model_name} загружена из {model_path} (device={_DEVICE})")


def _log_request(top5: list[tuple[str, float]]) -> None:
    """Дописывает запрос в experiments/demo_history.json."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    if HISTORY_PATH.exists():
        try:
            with HISTORY_PATH.open("r", encoding="utf-8") as f:
                history = json.load(f)
        except (json.JSONDecodeError, OSError):
            history = []

    history.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "predictions": [{"class": name, "confidence": conf} for name, conf in top5],
        }
    )
    with HISTORY_PATH.open("w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def _plot_top5(top5: list[tuple[str, float]]):
    """Гистограмма уверенности по топ-5 классам."""
    names = [name for name, _ in top5][::-1]
    confs = [conf * 100 for _, conf in top5][::-1]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(names, confs, color="#4C72B0")
    ax.set_xlabel("Уверенность, %")
    ax.set_xlim(0, 100)
    ax.set_title("Топ-5 предсказаний")
    fig.tight_layout()
    return fig


@torch.no_grad()
def predict(image: np.ndarray):
    """Инференс одного изображения. Возвращает (labels-dict, гистограмма)."""
    if _MODEL is None:
        raise RuntimeError("Модель не загружена — вызовите load_model() при старте")
    if image is None:
        return {}, None

    tensor = _TRANSFORM(image=image)["image"].unsqueeze(0).to(_DEVICE)
    logits = _MODEL(tensor)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_idx = probs.argsort()[::-1][:5]
    top5 = [(CLASS_NAMES[i], float(probs[i])) for i in top_idx]

    _log_request(top5)

    # gr.Label принимает словарь {класс: вероятность}
    labels = {name: conf for name, conf in top5}
    return labels, _plot_top5(top5)


def build_interface() -> gr.Blocks:
    with gr.Blocks(title="RTSD-R1 — распознавание дорожных знаков") as demo:
        gr.Markdown("# Распознавание дорожных знаков (RTSD-R1)\nЗагрузите фото знака.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="numpy", label="Изображение знака")
                btn = gr.Button("Распознать", variant="primary")
            with gr.Column():
                out_label = gr.Label(num_top_classes=5, label="Топ-5 классов")
                out_plot = gr.Plot(label="Уверенность")

        btn.click(fn=predict, inputs=inp, outputs=[out_label, out_plot])
    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio-демо классификатора RTSD-R1")
    parser.add_argument("--model-path", required=True, help="Путь к .pth с весами")
    parser.add_argument(
        "--model", required=True, help="Имя архитектуры по конвенции timm"
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--share", action="store_true", help="Публичная ссылка Gradio")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_model(args.model_path, args.model, args.img_size, args.device)
    demo = build_interface()
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
