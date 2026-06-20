"""DataLoader, аугментации и сплиты для датасета RTSD-R1 (67 классов)."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Имена классов-заглушки: будут заменены реальными после скачивания RTSD-R1.
CLASS_NAMES: list[str] = [f"class_{i:02d}" for i in range(67)]

# Статистика ImageNet — модели timm предобучены на ней.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Допустимые расширения изображений
IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".ppm", ".bmp")


def get_transforms(split: str, img_size: int) -> A.Compose:
    """Возвращает albumentations-пайплайн для указанного сплита.

    train — с аугментациями, val/test — детерминированный ресайз и нормализация.
    """
    normalize = A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if split == "train":
        return A.Compose(
            [
                A.RandomResizedCrop(
                    height=img_size, width=img_size, scale=(0.7, 1.0)
                ),
                A.HorizontalFlip(p=0.5),
                A.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                normalize,
                ToTensorV2(),
            ]
        )

    # val / test — без случайных преобразований
    resize = int(img_size * 1.14)  # запас под центральный кроп
    return A.Compose(
        [
            A.Resize(height=resize, width=resize),
            A.CenterCrop(height=img_size, width=img_size),
            normalize,
            ToTensorV2(),
        ]
    )


class RTSDDataset(Dataset):
    """Датасет дорожных знаков RTSD-R1.

    Ожидаемая структура каталога::

        root_dir/
            train/
                class_00/*.png
                class_01/*.png
                ...
            val/
            test/

    Имена подкаталогов сопоставляются с индексами по ``CLASS_NAMES``.
    """

    def __init__(self, root_dir: str | Path, split: str, transform: A.Compose | None = None):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.split_dir = self.root_dir / split

        # Индекс класса по его имени каталога
        self.class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}

        # Собираем список (путь_к_изображению, индекс_класса)
        self.samples: list[tuple[Path, int]] = []
        if self.split_dir.exists():
            for class_dir in sorted(self.split_dir.iterdir()):
                if not class_dir.is_dir():
                    continue
                label = self.class_to_idx.get(class_dir.name)
                if label is None:
                    # Каталог не из списка классов — пропускаем
                    continue
                for img_path in sorted(class_dir.iterdir()):
                    if img_path.suffix.lower() in IMG_EXTENSIONS:
                        self.samples.append((img_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, label


def get_dataloaders(
    data_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
) -> dict[str, DataLoader]:
    """Создаёт DataLoader-ы для train/val/test.

    Возвращает словарь ``{"train": ..., "val": ..., "test": ...}``.
    """
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        dataset = RTSDDataset(
            root_dir=data_dir,
            split=split,
            transform=get_transforms(split, img_size),
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
    return loaders
