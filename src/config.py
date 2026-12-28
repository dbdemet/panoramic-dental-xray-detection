"""Deney yapilandirmasi, deterministik baslatma ve donanim secimi."""

from dataclasses import dataclass
import os
from pathlib import Path
import random

import numpy as np
import torch


@dataclass
class ExperimentConfig:
    """Egitim, veri donusumu ve degerlendirme parametrelerini tutar."""

    project_root: Path = Path(".")
    raw_dir: Path = Path("data/raw")
    coco_dir: Path = Path("data/coco")
    checkpoint_dir: Path = Path("checkpoints")
    output_dir: Path = Path("outputs")

    seed: int = 42
    data_source: str = "huggingface"  # "huggingface" veya "local"
    hf_dataset_id: str = "SRCantona/panoramic_x-ray_tooth"
    local_data_dir: Path | None = None
    single_class_mode: bool = False
    max_images: int | None = None

    img_height: int = 512
    img_width: int = 1024
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8

    epochs: int = 15
    batch_size: int = 2
    grad_accum_steps: int = 2
    base_lr: float = 1e-4
    backbone_lr: float = 1e-5
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.1
    grad_clip_norm: float = 1.0
    detr_grad_clip_norm: float = 0.1

    mask2former_ckpt: str = "facebook/mask2former-swin-base-coco-instance"
    deformable_detr_ckpt: str = "SenseTime/deformable-detr"

    eval_score_threshold: float = 0.05
    vis_score_threshold: float = 0.40
    warmup_iters: int = 5
    apply_postproc: bool = False
    nms_iou_threshold: float = 0.65
    border_margin_ratio: float = 0.04
    min_area_ratio: float = 0.0004
    max_area_ratio: float = 0.12
    models_to_run: str = "both"  # "both", "mask2former", "deformable_detr"
    eval_only: bool = False
    num_workers: int = 0 if os.name == "nt" else 2

    def ensure_dirs(self) -> None:
        """Gerekli cikti ve ara dizinleri olusturur."""
        for directory in (self.raw_dir, self.coco_dir, self.checkpoint_dir, self.output_dir):
            Path(directory).mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = 42) -> None:
    """Tekrarlanabilirlik icin Python, NumPy ve PyTorch tohumlarini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Kullanilabilir CUDA GPU varsa onu, yoksa CPU cihazini dondurur."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
