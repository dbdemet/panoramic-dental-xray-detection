"""Panoramik dis rontgenlerinde Mask2Former vs. Deformable DETR deney calistiricisi."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.config import ExperimentConfig, get_device, seed_everything
from src.data_converter import (
    build_category_mappings,
    download_huggingface_dataset,
    prepare_dental_coco_dataset,
    split_dataset_leakage_free,
)
from src.datasets import (
    DeformableDetrDentalDataset,
    Mask2FormerDentalDataset,
    collate_deformable_detr,
    collate_mask2former,
)
from src.evaluator import (
    build_summary_dataframe,
    build_test_coco_gt,
    compute_coco_metrics,
    evaluate_deformable_detr_test,
    evaluate_mask2former_test,
    select_display_threshold,
)
from src.preprocessing import build_train_aug
from src.trainer import train_and_validate_model
from src.visualizer import (
    plot_loss_curves,
    visualize_clahe_sanity_check,
    visualize_predictions_and_hard_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Panoramik dis rontgenlerinde Mask2Former ve Deformable DETR karsilastirma boru hatti"
    )
    parser.add_argument("--data-source", choices=["huggingface", "local"], default="huggingface")
    parser.add_argument("--hf-dataset", default="SRCantona/panoramic_x-ray_tooth")
    parser.add_argument("--local-data-dir", type=Path, default=None)
    parser.add_argument("--single-class", action="store_true", help="Tum disleri tek 'tooth' sinifinda birlestirir.")
    parser.add_argument("--max-images", type=int, default=None, help="Hizli test icin goruntu sayisini sinirlar.")

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--detr-grad-clip", type=float, default=0.1)
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0)
    parser.add_argument("--img-height", type=int, default=512)
    parser.add_argument("--img-width", type=int, default=1024)
    parser.add_argument("--mask2former-ckpt", default="facebook/mask2former-swin-base-coco-instance")
    parser.add_argument("--deformable-detr-ckpt", default="SenseTime/deformable-detr")
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--apply-postproc", action="store_true", help="Sinir/alan filtresi ve sinif-bagimsiz NMS uygular.")
    parser.add_argument("--nms-iou", type=float, default=0.65)

    parser.add_argument("--models", choices=["both", "mask2former", "deformable_detr"], default="both")
    parser.add_argument("--eval-only", action="store_true", help="Egitimi atlar, kayitli en iyi checkpointleri degerlendirir.")
    parser.add_argument("--show-plots", action="store_true")

    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/coco"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    return parser.parse_args()


def _format_m2f_label(ckpt_name: str) -> str:
    low = ckpt_name.lower()
    if "swin-tiny" in low:
        return "Mask2Former (Swin-Tiny)"
    if "swin-small" in low:
        return "Mask2Former (Swin-Small)"
    if "swin-large" in low:
        return "Mask2Former (Swin-Large)"
    return "Mask2Former (Swin-Base)"


def _load_saved_history(ckpt_dir: Path) -> tuple[dict | None, float]:
    hist_file = ckpt_dir / "history.json"
    if not hist_file.exists():
        return None, float("nan")
    with open(hist_file, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("history"), float(payload.get("best_val_loss", float("nan")))


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig(
        raw_dir=args.raw_dir,
        coco_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        data_source=args.data_source,
        hf_dataset_id=args.hf_dataset,
        local_data_dir=args.local_data_dir,
        single_class_mode=args.single_class,
        max_images=args.max_images,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        base_lr=args.lr,
        backbone_lr=args.backbone_lr,
        warmup_ratio=args.warmup_ratio,
        detr_grad_clip_norm=args.detr_grad_clip,
        clahe_clip_limit=args.clahe_clip_limit,
        img_height=args.img_height,
        img_width=args.img_width,
        mask2former_ckpt=args.mask2former_ckpt,
        deformable_detr_ckpt=args.deformable_detr_ckpt,
        warmup_iters=args.warmup_iters,
        apply_postproc=args.apply_postproc,
        nms_iou_threshold=args.nms_iou,
        models_to_run=args.models,
        eval_only=args.eval_only,
    )
    cfg.ensure_dirs()
    seed_everything(cfg.seed)
    device = get_device()
    print(f"Aktif cihaz: {device}")

    try:
        from transformers import AutoImageProcessor, Mask2FormerImageProcessor
    except ImportError as exc:
        raise ImportError(
            "Pipeline calistirmak icin 'transformers' gereklidir. Kurulum: pip install -r requirements.txt"
        ) from exc

    # 1. Veri Kaynagini Hazirla ve COCO Semasina Cevir
    if cfg.data_source == "huggingface":
        raw_source = download_huggingface_dataset(cfg.hf_dataset_id, cfg.raw_dir)
    else:
        if cfg.local_data_dir is None or not Path(cfg.local_data_dir).exists():
            raise FileNotFoundError(f"Gecerli bir --local-data-dir dizini belirtilmelidir: {cfg.local_data_dir}")
        raw_source = Path(cfg.local_data_dir)

    coco_raw = prepare_dental_coco_dataset(
        source_dir=raw_source,
        output_coco_dir=cfg.coco_dir,
        single_class_mode=cfg.single_class_mode,
        max_images=cfg.max_images,
    )

    splits = split_dataset_leakage_free(coco_raw["images"], seed=cfg.seed)
    print("Sizintisiz bolunme goruntu sayilari:", {k: len(v) for k, v in splits.items()})

    cat_maps = build_category_mappings(coco_raw["categories"])
    categories = cat_maps["categories"]
    cat_id_to_idx = cat_maps["cat_id_to_idx"]
    idx_to_coco_cat_id = cat_maps["idx_to_coco_cat_id"]
    id2label = cat_maps["id2label"]
    label2id = cat_maps["label2id"]
    num_classes = len(categories)
    print(f"Sinif sayisi: {num_classes}")

    # 2. CLAHE Ornek Gorsellestirmesi ve Veri Artirma
    visualize_clahe_sanity_check(
        splits["train"][0],
        coco_raw["annotations"],
        cfg.coco_dir,
        cfg.output_dir / "clahe_preprocessing_sample.png",
        clip_limit=cfg.clahe_clip_limit,
        grid_size=cfg.clahe_grid_size,
        seed=cfg.seed,
        show=args.show_plots,
    )
    train_aug = build_train_aug(num_classes)

    target_size = {"height": cfg.img_height, "width": cfg.img_width}
    run_m2f = cfg.models_to_run in ("both", "mask2former")
    run_detr = cfg.models_to_run in ("both", "deformable_detr")

    histories = {}
    summary_rows = []
    m2f_vis_preds = {}
    detr_vis_preds = {}
    coco_test_gt = build_test_coco_gt(splits["test"], coco_raw["annotations"], categories)

    # 3. Mask2Former Egitim ve Test
    if run_m2f:
        m2f_processor = Mask2FormerImageProcessor.from_pretrained(
            cfg.mask2former_ckpt,
            size=target_size,
            do_resize=True,
        )
        m2f_ckpt_dir = cfg.checkpoint_dir / "mask2former_best"
        if cfg.eval_only:
            hist, m2f_best_val = _load_saved_history(m2f_ckpt_dir)
            if hist is not None:
                histories["Mask2Former"] = hist
        else:
            m2f_train_ds = Mask2FormerDentalDataset(
                splits["train"], coco_raw["annotations"], cfg.coco_dir, m2f_processor, cat_id_to_idx,
                is_train=True, aug=train_aug, clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            )
            m2f_val_ds = Mask2FormerDentalDataset(
                splits["val"], coco_raw["annotations"], cfg.coco_dir, m2f_processor, cat_id_to_idx,
                is_train=False, clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            )
            m2f_train_loader = DataLoader(
                m2f_train_ds, batch_size=cfg.batch_size, shuffle=True,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_mask2former,
            )
            m2f_val_loader = DataLoader(
                m2f_val_ds, batch_size=1, shuffle=False,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_mask2former,
            )
            histories["Mask2Former"], m2f_best_val = train_and_validate_model(
                "mask2former", cfg.mask2former_ckpt, m2f_train_loader, m2f_val_loader,
                id2label, label2id, m2f_ckpt_dir, cfg, device,
            )

        m2f_segm_preds, m2f_bbox_preds, m2f_latencies, m2f_vis_preds = evaluate_mask2former_test(
            m2f_ckpt_dir, m2f_processor, splits["test"], cfg.coco_dir, idx_to_coco_cat_id,
            device, score_thresh=cfg.eval_score_threshold,
            clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            warmup_iters=cfg.warmup_iters,
            apply_postproc=cfg.apply_postproc,
            nms_iou_threshold=cfg.nms_iou_threshold,
            border_margin_ratio=cfg.border_margin_ratio,
            min_area_ratio=cfg.min_area_ratio,
            max_area_ratio=cfg.max_area_ratio,
        )
        m2f_segm_metrics = compute_coco_metrics(coco_test_gt, m2f_segm_preds, "segm")
        m2f_bbox_metrics = compute_coco_metrics(coco_test_gt, m2f_bbox_preds, "bbox")
        m2f_mean_ms = float(np.mean(m2f_latencies))
        m2f_name = _format_m2f_label(cfg.mask2former_ckpt)
        summary_rows.extend(
            [
                {
                    "Model": m2f_name,
                    "Gorev": "Instance Maske (segm)",
                    "AP (%)": round(m2f_segm_metrics["AP"], 2),
                    "AP50 (%)": round(m2f_segm_metrics["AP50"], 2),
                    "AP75 (%)": round(m2f_segm_metrics["AP75"], 2),
                    "AR100 (%)": round(m2f_segm_metrics["AR100"], 2),
                    "Cikarim (ms)": round(m2f_mean_ms, 2),
                    "FPS": round(1000.0 / max(1e-6, m2f_mean_ms), 2),
                    "En Iyi Val Loss": round(m2f_best_val, 4) if np.isfinite(m2f_best_val) else None,
                },
                {
                    "Model": m2f_name,
                    "Gorev": "Kutu (bbox - maskeden)",
                    "AP (%)": round(m2f_bbox_metrics["AP"], 2),
                    "AP50 (%)": round(m2f_bbox_metrics["AP50"], 2),
                    "AP75 (%)": round(m2f_bbox_metrics["AP75"], 2),
                    "AR100 (%)": round(m2f_bbox_metrics["AR100"], 2),
                    "Cikarim (ms)": round(m2f_mean_ms, 2),
                    "FPS": round(1000.0 / max(1e-6, m2f_mean_ms), 2),
                    "En Iyi Val Loss": round(m2f_best_val, 4) if np.isfinite(m2f_best_val) else None,
                },
            ]
        )

    # 4. Deformable DETR Egitim ve Test
    if run_detr:
        detr_processor = AutoImageProcessor.from_pretrained(cfg.deformable_detr_ckpt, size=target_size)
        detr_ckpt_dir = cfg.checkpoint_dir / "deformable_detr_best"
        if cfg.eval_only:
            hist, detr_best_val = _load_saved_history(detr_ckpt_dir)
            if hist is not None:
                histories["Deformable DETR"] = hist
        else:
            detr_train_ds = DeformableDetrDentalDataset(
                splits["train"], coco_raw["annotations"], cfg.coco_dir, detr_processor, cat_id_to_idx,
                is_train=True, aug=train_aug, clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            )
            detr_val_ds = DeformableDetrDentalDataset(
                splits["val"], coco_raw["annotations"], cfg.coco_dir, detr_processor, cat_id_to_idx,
                is_train=False, clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            )
            detr_train_loader = DataLoader(
                detr_train_ds, batch_size=cfg.batch_size, shuffle=True,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_deformable_detr,
            )
            detr_val_loader = DataLoader(
                detr_val_ds, batch_size=1, shuffle=False,
                num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_deformable_detr,
            )
            histories["Deformable DETR"], detr_best_val = train_and_validate_model(
                "deformable_detr", cfg.deformable_detr_ckpt, detr_train_loader, detr_val_loader,
                id2label, label2id, detr_ckpt_dir, cfg, device,
            )

        detr_bbox_preds, detr_latencies, detr_vis_preds = evaluate_deformable_detr_test(
            detr_ckpt_dir, detr_processor, splits["test"], cfg.coco_dir, idx_to_coco_cat_id,
            device, score_thresh=cfg.eval_score_threshold,
            clahe_clip_limit=cfg.clahe_clip_limit, clahe_grid_size=cfg.clahe_grid_size,
            warmup_iters=cfg.warmup_iters,
            apply_postproc=cfg.apply_postproc,
            nms_iou_threshold=cfg.nms_iou_threshold,
            border_margin_ratio=cfg.border_margin_ratio,
            min_area_ratio=cfg.min_area_ratio,
            max_area_ratio=cfg.max_area_ratio,
        )
        detr_bbox_metrics = compute_coco_metrics(coco_test_gt, detr_bbox_preds, "bbox")
        detr_mean_ms = float(np.mean(detr_latencies))
        summary_rows.append(
            {
                "Model": "Deformable DETR (ResNet-50)",
                "Gorev": "Kutu (bbox)",
                "AP (%)": round(detr_bbox_metrics["AP"], 2),
                "AP50 (%)": round(detr_bbox_metrics["AP50"], 2),
                "AP75 (%)": round(detr_bbox_metrics["AP75"], 2),
                "AR100 (%)": round(detr_bbox_metrics["AR100"], 2),
                "Cikarim (ms)": round(detr_mean_ms, 2),
                "FPS": round(1000.0 / max(1e-6, detr_mean_ms), 2),
                "En Iyi Val Loss": round(detr_best_val, 4) if np.isfinite(detr_best_val) else None,
            }
        )

    # 5. Sonuc Tablosu ve Grafikler
    csv_path = cfg.output_dir / "quantitative_comparison.csv"
    results_df = build_summary_dataframe(summary_rows, csv_path)
    print("\n=== NICEL PERFORMANS KARSILASTIRMASI ===")
    print(results_df.to_string(index=False))
    print(f"\nCSV kaydedildi: {csv_path}")

    metadata = {
        "device": str(device),
        "seed": cfg.seed,
        "data_source": cfg.data_source,
        "hf_dataset_id": cfg.hf_dataset_id,
        "single_class_mode": cfg.single_class_mode,
        "max_images": cfg.max_images,
        "total_images": len(coco_raw["images"]),
        "total_annotations": len(coco_raw["annotations"]),
        "num_classes": num_classes,
        "splits": {k: len(v) for k, v in splits.items()},
        "img_height": cfg.img_height,
        "img_width": cfg.img_width,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "base_lr": cfg.base_lr,
        "backbone_lr": cfg.backbone_lr,
        "warmup_ratio": cfg.warmup_ratio,
        "detr_grad_clip_norm": cfg.detr_grad_clip_norm,
        "clahe_clip_limit": cfg.clahe_clip_limit,
        "mask2former_ckpt": cfg.mask2former_ckpt,
        "deformable_detr_ckpt": cfg.deformable_detr_ckpt,
        "warmup_iters": cfg.warmup_iters,
        "apply_postproc": cfg.apply_postproc,
        "nms_iou_threshold": cfg.nms_iou_threshold,
    }
    meta_path = cfg.output_dir / "run_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Calisma metadatasi kaydedildi: {meta_path}")

    if histories:
        plot_loss_curves(histories, cfg.output_dir / "loss_comparison.png", show=args.show_plots)

    m2f_vis_thresh = select_display_threshold(m2f_vis_preds, default_thresh=cfg.vis_score_threshold)
    detr_vis_thresh = select_display_threshold(detr_vis_preds, default_thresh=cfg.vis_score_threshold)
    print(f"Gorsellestirme esikleri -> Mask2Former: {m2f_vis_thresh:.2f} | Deformable DETR: {detr_vis_thresh:.2f}")

    visualize_predictions_and_hard_cases(
        splits["test"],
        coco_raw["annotations"],
        cfg.coco_dir,
        m2f_vis_preds,
        detr_vis_preds,
        cfg.output_dir,
        vis_threshold=cfg.vis_score_threshold,
        clip_limit=cfg.clahe_clip_limit,
        grid_size=cfg.clahe_grid_size,
        seed=cfg.seed,
        show=args.show_plots,
        m2f_vis_threshold=m2f_vis_thresh,
        detr_vis_threshold=detr_vis_thresh,
    )
    print(f"Tum ciktilar kaydedildi: {cfg.output_dir}")


if __name__ == "__main__":
    main()
