"""CLAHE on isleme, maske/kutu donusturuculer ve anatomik duyarli veri artirma."""

from __future__ import annotations

import os

import cv2
import numpy as np

try:
    from pycocotools import mask as coco_mask
except ImportError:
    coco_mask = None


def apply_clahe_rgb(
    img_rgb: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: int = 8,
) -> np.ndarray:
    """LAB renk uzayinda yalnizca L kanalina CLAHE uygulayarak radyografik kontrastı dengeler."""
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2RGB)


def ann_to_binary_mask(ann: dict, h: int, w: int) -> np.ndarray:
    """COCO poligon/RLE veya kutu etiketini (h, w) boyutunda ikili uint8 maskeye cevirir."""
    seg = ann.get("segmentation")
    if isinstance(seg, list) and len(seg) > 0:
        if coco_mask is not None:
            rles = coco_mask.frPyObjects(seg, h, w)
            rle = coco_mask.merge(rles)
            return coco_mask.decode(rle).astype(np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in seg:
            if len(poly) >= 6:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts = np.round(pts).astype(np.int32)
                cv2.fillPoly(mask, [pts], 1)
        return mask

    if isinstance(seg, dict):
        if coco_mask is None:
            raise ImportError(
                "RLE maskelerini cozmek icin 'pycocotools' gereklidir. "
                "Kurulum icin: pip install -r requirements.txt"
            )
        rle = coco_mask.frPyObjects(seg, h, w) if isinstance(seg.get("counts"), list) else seg
        return coco_mask.decode(rle).astype(np.uint8)

    mask = np.zeros((h, w), dtype=np.uint8)
    bbox = ann.get("bbox")
    if bbox and len(bbox) == 4:
        x, y, bw, bh = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + max(1, bw)), min(h, y + max(1, bh))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


def mask_to_coco_bbox(mask: np.ndarray) -> list[float] | None:
    """Ikili maskeden siki [x_min, y_min, width, height] COCO sinirlayici kutusu uretir."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x_min = float(xs.min())
    y_min = float(ys.min())
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    if bw < 2.0 or bh < 2.0:
        return None
    return [x_min, y_min, bw, bh]


def build_train_aug(num_classes: int):
    """
    Anatomik duyarli egitim veri artirma boru hatti olusturur.
    Cok sinifli dis etiketlemede sol/sag cene karismasini onlemek icin HorizontalFlip kapatilir.
    """
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    try:
        import albumentations as A
    except ImportError as exc:
        raise ImportError(
            "Veri artirma icin 'albumentations' paketi gereklidir. "
            "Kurulum icin: pip install -r requirements.txt"
        ) from exc

    transforms = []
    if num_classes == 1:
        transforms.append(A.HorizontalFlip(p=0.5))
        print("Veri artirma: Tek sinifli mod -> HorizontalFlip ETKIN.")
    else:
        print(
            f"Veri artirma: Cok sinifli mod ({num_classes} sinif) -> "
            "Sol/sag cene karismasini onlemek icin HorizontalFlip DEVRE DISI."
        )

    transforms.extend(
        [
            A.Affine(
                scale=(0.95, 1.05),
                rotate=(-5, 5),
                translate_percent=(-0.03, 0.03),
                p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.5),
        ]
    )
    return A.Compose(transforms)
