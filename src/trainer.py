"""Mask2Former ve Deformable DETR icin ortak egitim ve dogrulama dongusu."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from src.config import ExperimentConfig, seed_everything


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    total_opt_steps: int,
    base_lr: float = 1e-4,
    backbone_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.1,
):
    """Omurga (backbone) katmanlarina dusuk ogrenme orani atayan AdamW + Cosine scheduler."""
    try:
        from transformers import get_cosine_schedule_with_warmup
    except ImportError as exc:
        raise ImportError(
            "Egitim icin 'transformers' gereklidir. Kurulum icin: pip install -r requirements.txt"
        ) from exc

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            "backbone" in name
            or "pixel_level_module.encoder" in name
            or "sampling_offsets" in name
            or "reference_points" in name
        ):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
    if head_params:
        param_groups.append({"params": head_params, "lr": base_lr, "weight_decay": weight_decay})

    optimizer = torch.optim.AdamW(param_groups)
    warmup_steps = max(1, int(total_opt_steps * warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, total_opt_steps),
    )
    return optimizer, scheduler


def forward_batch(model, model_type: str, batch: dict, device: torch.device):
    """Model tipine gore tensörleri cihaza tasir ve kayip ciktisi uretir."""
    non_blocking = device.type == "cuda"
    pixel_values = batch["pixel_values"].to(device, non_blocking=non_blocking)
    pixel_mask = batch["pixel_mask"].to(device, non_blocking=non_blocking)

    if model_type == "mask2former":
        mask_labels = [m.to(device, non_blocking=non_blocking) for m in batch["mask_labels"]]
        class_labels = [c.to(device, non_blocking=non_blocking) for c in batch["class_labels"]]
        return model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            mask_labels=mask_labels,
            class_labels=class_labels,
        )

    if model_type == "deformable_detr":
        labels = [
            {k: (v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v) for k, v in t.items()}
            for t in batch["labels"]
        ]
        return model(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            labels=labels,
        )

    raise ValueError(f"Desteklenmeyen model_type: {model_type}")


def train_and_validate_model(
    model_type: str,
    checkpoint_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    id2label: dict[int, str],
    label2id: dict[str, int],
    save_dir: Path,
    cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[dict, float]:
    """Modeli egitir, en iyi val_loss agirliklarini diske kaydeder ve gecmisi dondurur."""
    try:
        from tqdm.auto import tqdm
        from transformers import (
            AutoConfig,
            DeformableDetrForObjectDetection,
            Mask2FormerForUniversalSegmentation,
        )
    except ImportError as exc:
        raise ImportError(
            "Model egitimi icin 'transformers' ve 'tqdm' gereklidir. "
            "Kurulum icin: pip install -r requirements.txt"
        ) from exc

    seed_everything(cfg.seed)
    if model_type == "mask2former":
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            checkpoint_name,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        ).to(device)
    elif model_type == "deformable_detr":
        detr_cfg = AutoConfig.from_pretrained(
            checkpoint_name,
            num_labels=len(id2label),
            id2label=id2label,
            label2id=label2id,
        )
        model = DeformableDetrForObjectDetection.from_pretrained(
            checkpoint_name,
            config=detr_cfg,
            ignore_mismatched_sizes=True,
        ).to(device)
    else:
        raise ValueError(f"Desteklenmeyen model_type: {model_type}")

    steps_per_epoch = max(1, (len(train_loader) + cfg.grad_accum_steps - 1) // cfg.grad_accum_steps)
    total_opt_steps = steps_per_epoch * cfg.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        total_opt_steps=total_opt_steps,
        base_lr=cfg.base_lr,
        backbone_lr=cfg.backbone_lr,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
    )

    history = {"train_loss": [], "val_loss": [], "epoch_sec": []}
    best_val_loss = float("inf")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== {model_type.upper()} Egitimi Basliyor ({checkpoint_name}) | {cfg.epochs} Epoch ===")
    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum = 0.0
        tr_steps = 0

        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"[{model_type}] Ep {epoch}/{cfg.epochs}",
            leave=False,
        )
        for step, batch in pbar:
            outputs = forward_batch(model, model_type, batch, device)
            raw_loss = outputs.loss
            if not torch.isfinite(raw_loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            tr_loss_sum += float(raw_loss.item())
            tr_steps += 1
            scaled_loss = raw_loss / cfg.grad_accum_steps
            scaled_loss.backward()

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                clip_norm = cfg.detr_grad_clip_norm if model_type == "deformable_detr" else cfg.grad_clip_norm
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        va_loss_sum = 0.0
        va_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                outputs = forward_batch(model, model_type, batch, device)
                if torch.isfinite(outputs.loss):
                    va_loss_sum += float(outputs.loss.item())
                    va_steps += 1

        tr_loss = tr_loss_sum / max(1, tr_steps)
        va_loss = va_loss_sum / max(1, va_steps)
        ep_sec = time.perf_counter() - t_ep

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["epoch_sec"].append(ep_sec)

        marker = ""
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            model.save_pretrained(save_dir)
            marker = " * (En iyi model kaydedildi)"

        print(
            f"[{model_type}] Epoch {epoch:02d}/{cfg.epochs} | "
            f"Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Sure: {ep_sec:.1f}s{marker}"
        )

    with open(save_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_loss": best_val_loss, "history": history}, f, indent=2)

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return history, best_val_loss
