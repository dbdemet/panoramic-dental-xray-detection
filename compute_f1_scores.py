"""Kayitli v1 ve v2 checkpointlerinden gercek Precision, Recall ve F1 skorlarini hesaplar."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, Mask2FormerImageProcessor

from src.data_converter import build_category_mappings, split_dataset_leakage_free
from src.evaluator import (
    compute_iou_xywh,
    evaluate_deformable_detr_test,
    evaluate_mask2former_test,
)
from src.preprocessing import ann_to_binary_mask, mask_to_coco_bbox


def _mask_iou_fast(p: dict, g: dict) -> float:
    """Once bbox kesisimini kontrol eder; yalnizca cakisan kutu bolgesinde maske IoU hesaplar."""
    if compute_iou_xywh(p["bbox"], g["bbox"]) <= 0.0:
        return 0.0
    ax, ay, aw, ah = p["bbox"]
    bx, by, bw, bh = g["bbox"]
    x1 = max(0, int(min(ax, bx)))
    y1 = max(0, int(min(ay, by)))
    x2 = int(max(ax + aw, bx + bw)) + 1
    y2 = int(max(ay + ah, by + bh)) + 1
    pm = p["mask"][y1:y2, x1:x2] > 0
    gm = g["mask"][y1:y2, x1:x2] > 0
    inter = float(np.logical_and(pm, gm).sum())
    if inter <= 0.0:
        return 0.0
    union = float(np.logical_or(pm, gm).sum())
    return inter / union if union > 0.0 else 0.0


def build_iou_cache(
    test_records: list[dict],
    gt_by_img: dict[int, list[dict]],
    preds_by_img: dict[int, list[dict]],
    use_mask: bool = False,
) -> dict[int, tuple[list[float], np.ndarray, int]]:
    """Her test goruntusu icin skor sirali IoU matrisini bir kez hesaplar."""
    cache = {}
    for rec in test_records:
        img_id = rec["id"]
        gts = gt_by_img.get(img_id, [])
        preds = sorted(preds_by_img.get(img_id, []), key=lambda x: float(x["score"]), reverse=True)
        scores = [float(p["score"]) for p in preds]
        mat = np.zeros((len(preds), len(gts)), dtype=np.float32)
        for i, p in enumerate(preds):
            for j, g in enumerate(gts):
                mat[i, j] = _mask_iou_fast(p, g) if use_mask else compute_iou_xywh(p["bbox"], g["bbox"])
        cache[img_id] = (scores, mat, len(gts))
    return cache


def eval_f1_from_cache(
    cache: dict[int, tuple[list[float], np.ndarray, int]],
    score_thresh: float,
    iou_thresh: float = 0.50,
) -> dict:
    """Onceden hesaplanan IoU matrisinden TP, FP, FN, Precision, Recall ve F1 uretir."""
    tp = fp = fn = 0
    for scores, mat, n_gt in cache.values():
        matched_gt = set()
        for i, sc in enumerate(scores):
            if sc < score_thresh:
                continue
            best_iou = 0.0
            best_j = -1
            for j in range(n_gt):
                if j in matched_gt:
                    continue
                val = float(mat[i, j])
                if val > best_iou:
                    best_iou = val
                    best_j = j
            if best_j >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_j)
                tp += 1
            else:
                fp += 1
        fn += n_gt - len(matched_gt)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec_val / (prec + rec_val)) if (prec + rec_val) > 0 else 0.0
    return {
        "threshold": round(float(score_thresh), 2),
        "iou_thresh": float(iou_thresh),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec_val * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
    }


def find_best_f1_from_cache(
    cache: dict[int, tuple[list[float], np.ndarray, int]],
    iou_thresh: float = 0.50,
) -> dict:
    best = None
    for th in np.arange(0.05, 0.91, 0.05):
        res = eval_f1_from_cache(cache, float(th), iou_thresh)
        if best is None or res["f1"] > best["f1"]:
            best = res
    return best


def main() -> None:
    device = torch.device("cpu")
    coco_raw = json.load(open(ROOT / "data" / "coco" / "_annotations.coco.json", encoding="utf-8"))
    splits = split_dataset_leakage_free(coco_raw["images"], seed=42)
    test_records = splits["test"]
    maps = build_category_mappings(coco_raw["categories"])
    idx_to_cat = maps["idx_to_coco_cat_id"]

    # Ground-truth kutu ve maskeleri hazirla
    gt_by_img: dict[int, list[dict]] = {}
    for rec in test_records:
        h, w = rec["height"], rec["width"]
        items = []
        for ann in coco_raw["annotations"]:
            if ann["image_id"] == rec["id"] and ann.get("iscrowd", 0) == 0:
                m = ann_to_binary_mask(ann, h, w)
                b = mask_to_coco_bbox(m)
                if b is not None:
                    items.append({"mask": m, "bbox": b})
        gt_by_img[rec["id"]] = items

    total_gt = sum(len(v) for v in gt_by_img.values())
    print(f"Test goruntuleri: {[r['id'] for r in test_records]} | Toplam gercek dis (GT): {total_gt}")

    specs = [
        ("v1 Baseline", "Mask2Former (Swin-Tiny)", "m2f", ROOT / "checkpoints" / "mask2former_best", (256, 512), 2.0, False, "facebook/mask2former-swin-tiny-coco-instance"),
        ("v1 Baseline", "Deformable DETR (ResNet-50)", "detr", ROOT / "checkpoints" / "deformable_detr_best", (256, 512), 2.0, False, "SenseTime/deformable-detr"),
        ("v2 Optimize", "Mask2Former (Swin-Tiny)", "m2f", ROOT / "checkpoints_v2" / "mask2former_best", (320, 640), 1.5, True, "facebook/mask2former-swin-tiny-coco-instance"),
        ("v2 Optimize", "Deformable DETR (ResNet-50)", "detr", ROOT / "checkpoints_v2" / "deformable_detr_best", (320, 640), 1.5, True, "SenseTime/deformable-detr"),
    ]

    summary_rows = []
    detailed = {"test_image_ids": [r["id"] for r in test_records], "total_gt_teeth": total_gt, "results": []}

    for version, label, mtype, ckpt_dir, (ih, iw), clip, postproc, hf_ckpt in specs:
        target_size = {"height": ih, "width": iw}
        if mtype == "m2f":
            proc = Mask2FormerImageProcessor.from_pretrained(hf_ckpt, size=target_size, do_resize=True)
            _, _, _, preds_map = evaluate_mask2former_test(
                ckpt_dir, proc, test_records, ROOT / "data" / "coco", idx_to_cat, device,
                score_thresh=0.05, clahe_clip_limit=clip, clahe_grid_size=8, warmup_iters=0,
                apply_postproc=postproc, nms_iou_threshold=0.65,
            )
            modes = [("Kutu (BBox)", False), ("Maske (Segm)", True)]
        else:
            proc = AutoImageProcessor.from_pretrained(hf_ckpt, size=target_size)
            _, _, preds_map = evaluate_deformable_detr_test(
                ckpt_dir, proc, test_records, ROOT / "data" / "coco", idx_to_cat, device,
                score_thresh=0.05, clahe_clip_limit=clip, clahe_grid_size=8, warmup_iters=0,
                apply_postproc=postproc, nms_iou_threshold=0.65,
            )
            modes = [("Kutu (BBox)", False)]

        for task_name, use_mask in modes:
            cache = build_iou_cache(test_records, gt_by_img, preds_map, use_mask=use_mask)
            best_50 = find_best_f1_from_cache(cache, iou_thresh=0.50)
            best_75 = find_best_f1_from_cache(cache, iou_thresh=0.75)
            at_040 = eval_f1_from_cache(cache, score_thresh=0.40, iou_thresh=0.50)
            at_030 = eval_f1_from_cache(cache, score_thresh=0.30, iou_thresh=0.50)

            entry = {
                "version": version,
                "model": label,
                "task": task_name,
                "best_f1_iou50": best_50,
                "best_f1_iou75": best_75,
                "at_thresh_040_iou50": at_040,
                "at_thresh_030_iou50": at_030,
            }
            detailed["results"].append(entry)
            summary_rows.append({
                "Surum": version,
                "Model": label,
                "Gorev": task_name,
                "En Iyi Esik": best_50["threshold"],
                "TP": best_50["TP"],
                "FP": best_50["FP"],
                "FN": best_50["FN"],
                "Precision (%)": best_50["precision"],
                "Recall (%)": best_50["recall"],
                "F1 @IoU50 (%)": best_50["f1"],
                "F1 @IoU75 (%)": best_75["f1"],
                "F1 (skor>=0.40)": at_040["f1"],
                "F1 (skor>=0.30)": at_030["f1"],
            })

    df = pd.DataFrame(summary_rows)
    out_csv = ROOT / "outputs_v2_optimized" / "f1_scores.csv"
    out_json = ROOT / "outputs_v2_optimized" / "f1_scores.json"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, ensure_ascii=False)

    print("\n=== GERCEK F1-SCORE SONUCLARI (IoU=0.50 ve IoU=0.75) ===")
    print(df.to_string(index=False))
    print(f"\nKaydedildi: {out_csv} ve {out_json}")


if __name__ == "__main__":
    main()
