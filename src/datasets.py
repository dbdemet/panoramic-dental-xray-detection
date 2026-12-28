"""Mask2Former ve Deformable DETR icin PyTorch Dataset ve Collate fonksiyonlari."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.preprocessing import ann_to_binary_mask, apply_clahe_rgb, mask_to_coco_bbox


def group_annotations_by_image(annotations: list[dict]) -> dict[int, list[dict]]:
    """COCO etiketlerini `image_id` anahtarina gore gruplar (iscrowd=0 olanlari alir)."""
    grouped: dict[int, list[dict]] = {}
    for ann in annotations:
        if ann.get("iscrowd", 0) == 0:
            grouped.setdefault(ann["image_id"], []).append(ann)
    return grouped


class Mask2FormerDentalDataset(Dataset):
    """CLAHE + anatomik artirma ile Mask2Former (mask_labels, class_labels) veri kumesi."""

    def __init__(
        self,
        img_records: list[dict],
        annotations: list[dict],
        img_root: Path,
        processor,
        cat_map: dict[int, int],
        is_train: bool = False,
        aug=None,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: int = 8,
    ):
        self.img_records = img_records
        self.img_root = Path(img_root)
        self.processor = processor
        self.cat_map = cat_map
        self.is_train = is_train
        self.aug = aug
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size
        self.anns_by_img = group_annotations_by_image(annotations)

    def __len__(self) -> int:
        return len(self.img_records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.img_records[idx]
        img_path = self.img_root / rec["file_name"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Goruntu okunamadi: {img_path}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = apply_clahe_rgb(img, clip_limit=self.clahe_clip_limit, grid_size=self.clahe_grid_size)
        h, w = img.shape[:2]

        masks, labels = [], []
        for ann in self.anns_by_img.get(rec["id"], []):
            m = ann_to_binary_mask(ann, h, w)
            if m.sum() > 0:
                masks.append(m)
                labels.append(self.cat_map[ann["category_id"]])

        if self.is_train and self.aug is not None and len(masks) > 0:
            transformed = self.aug(image=img, masks=masks)
            img = transformed["image"]
            valid_pairs = [(m, lbl) for m, lbl in zip(transformed["masks"], labels) if m.sum() > 0]
            masks = [p[0] for p in valid_pairs]
            labels = [p[1] for p in valid_pairs]

        encoded = self.processor(images=img, return_tensors="pt")
        pixel_values = encoded["pixel_values"].squeeze(0)
        _, h_r, w_r = pixel_values.shape

        resized_masks, resized_labels = [], []
        for m, lbl in zip(masks, labels):
            m_r = cv2.resize(m.astype(np.uint8), (w_r, h_r), interpolation=cv2.INTER_NEAREST)
            if m_r.sum() > 0:
                resized_masks.append(m_r.astype(np.float32))
                resized_labels.append(int(lbl))

        if len(resized_masks) == 0:
            mask_labels = torch.zeros((0, h_r, w_r), dtype=torch.float32)
            class_labels = torch.zeros((0,), dtype=torch.long)
        else:
            mask_labels = torch.from_numpy(np.stack(resized_masks, axis=0))
            class_labels = torch.tensor(resized_labels, dtype=torch.long)

        return {
            "pixel_values": pixel_values,
            "mask_labels": mask_labels,
            "class_labels": class_labels,
        }


class DeformableDetrDentalDataset(Dataset):
    """Ayni CLAHE + maske artirmasi uzerinden siki COCO kutulari ureten Deformable DETR veri kumesi."""

    def __init__(
        self,
        img_records: list[dict],
        annotations: list[dict],
        img_root: Path,
        processor,
        cat_map: dict[int, int],
        is_train: bool = False,
        aug=None,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: int = 8,
    ):
        self.img_records = img_records
        self.img_root = Path(img_root)
        self.processor = processor
        self.cat_map = cat_map
        self.is_train = is_train
        self.aug = aug
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size
        self.anns_by_img = group_annotations_by_image(annotations)

    def __len__(self) -> int:
        return len(self.img_records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.img_records[idx]
        img_path = self.img_root / rec["file_name"]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Goruntu okunamadi: {img_path}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img = apply_clahe_rgb(img, clip_limit=self.clahe_clip_limit, grid_size=self.clahe_grid_size)
        h, w = img.shape[:2]

        masks, labels = [], []
        for ann in self.anns_by_img.get(rec["id"], []):
            m = ann_to_binary_mask(ann, h, w)
            if m.sum() > 0:
                masks.append(m)
                labels.append(self.cat_map[ann["category_id"]])

        if self.is_train and self.aug is not None and len(masks) > 0:
            transformed = self.aug(image=img, masks=masks)
            img = transformed["image"]
            valid_pairs = [(m, lbl) for m, lbl in zip(transformed["masks"], labels) if m.sum() > 0]
            masks = [p[0] for p in valid_pairs]
            labels = [p[1] for p in valid_pairs]

        coco_anns = []
        for inst_idx, (m, lbl) in enumerate(zip(masks, labels), start=1):
            bbox = mask_to_coco_bbox(m)
            if bbox is None:
                continue
            coco_anns.append(
                {
                    "id": inst_idx,
                    "image_id": int(rec["id"]),
                    "category_id": int(lbl),
                    "bbox": bbox,
                    "area": float(bbox[2] * bbox[3]),
                    "iscrowd": 0,
                }
            )

        target = {"image_id": int(rec["id"]), "annotations": coco_anns}
        encoded = self.processor(images=img, annotations=target, return_tensors="pt")
        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": encoded["labels"][0],
        }


def _padded_hw(tensors: list[torch.Tensor], size_divisor: int = 32) -> tuple[int, int]:
    max_h = max(t.shape[-2] for t in tensors)
    max_w = max(t.shape[-1] for t in tensors)
    max_h = ((max_h + size_divisor - 1) // size_divisor) * size_divisor
    max_w = ((max_w + size_divisor - 1) // size_divisor) * size_divisor
    return max_h, max_w


def collate_mask2former(batch: list[dict], size_divisor: int = 32) -> dict:
    """Mask2Former batch'ini 32'nin katina tamamlayarak doldurur."""
    pv_list = [b["pixel_values"] for b in batch]
    max_h, max_w = _padded_hw(pv_list, size_divisor=size_divisor)

    bsz = len(batch)
    pixel_values = pv_list[0].new_zeros((bsz, 3, max_h, max_w))
    pixel_mask = torch.zeros((bsz, max_h, max_w), dtype=torch.long)
    mask_labels = []
    class_labels = []

    for i, item in enumerate(batch):
        pv = item["pixel_values"]
        _, h_i, w_i = pv.shape
        pixel_values[i, :, :h_i, :w_i] = pv
        pixel_mask[i, :h_i, :w_i] = 1

        ml = item["mask_labels"]
        pad_h = max_h - ml.shape[-2]
        pad_w = max_w - ml.shape[-1]
        if pad_h > 0 or pad_w > 0:
            ml = F.pad(ml, (0, pad_w, 0, pad_h), value=0.0)
        mask_labels.append(ml)
        class_labels.append(item["class_labels"])

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "mask_labels": mask_labels,
        "class_labels": class_labels,
    }


def collate_deformable_detr(batch: list[dict], size_divisor: int = 32) -> dict:
    """Deformable DETR batch'ini 32'nin katina tamamlayarak doldurur."""
    pv_list = [b["pixel_values"] for b in batch]
    max_h, max_w = _padded_hw(pv_list, size_divisor=size_divisor)

    bsz = len(batch)
    pixel_values = pv_list[0].new_zeros((bsz, 3, max_h, max_w))
    pixel_mask = torch.zeros((bsz, max_h, max_w), dtype=torch.long)

    for i, item in enumerate(batch):
        pv = item["pixel_values"]
        _, h_i, w_i = pv.shape
        pixel_values[i, :, :h_i, :w_i] = pv
        pixel_mask[i, :h_i, :w_i] = 1

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "labels": [b["labels"] for b in batch],
    }
