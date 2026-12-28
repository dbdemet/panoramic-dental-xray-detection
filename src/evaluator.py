"""Test kumesi uzerinde saf cikarim suresi (Latency/FPS) ve COCO AP/AP50/AP75 degerlendirmesi."""

from __future__ import annotations

import gc
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch

from src.preprocessing import apply_clahe_rgb


def xyxy_to_xywh(box: list[float]) -> list[float]:
    """[x_min, y_min, x_max, y_max] kutusunu COCO [x_min, y_min, width, height] bicimine cevirir."""
    x1, y1, x2, y2 = [float(v) for v in box]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def compute_iou_xywh(box_a: list[float], box_b: list[float]) -> float:
    """Iki [x, y, w, h] kutusu arasindaki IoU degerini hesaplar."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + max(0.0, aw), ay1 + max(0.0, ah)
    bx2, by2 = bx1 + max(0.0, bw), by1 + max(0.0, bh)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
    return float(inter / union) if union > 0.0 else 0.0


def filter_and_nms_predictions(
    bbox_preds: list[dict],
    img_w: int,
    img_h: int,
    segm_preds: list[dict] | None = None,
    vis_preds: list[dict] | None = None,
    iou_threshold: float = 0.65,
    border_margin_ratio: float = 0.04,
    min_area_ratio: float = 0.0004,
    max_area_ratio: float = 0.12,
):
    """
    Tek bir goruntu icin asiri kucuk/buyuk alanlari ve dis kenar kemik artefaktlarini
    surer, ardindan sinif-bagimsiz acgozlu NMS uygular.
    """
    img_area = float(max(1, img_w * img_h))
    min_area = min_area_ratio * img_area
    max_area = max_area_ratio * img_area
    margin_x = border_margin_ratio * float(img_w)
    margin_y = border_margin_ratio * float(img_h)

    kept_indices = []
    for idx, bp in enumerate(bbox_preds):
        bx, by, bw, bh = bp["bbox"]
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        if cx < margin_x or cx > (img_w - margin_x) or cy < margin_y or cy > (img_h - margin_y):
            continue
        kept_indices.append(idx)

    kept_indices.sort(key=lambda i: float(bbox_preds[i]["score"]), reverse=True)
    final_indices = []
    for idx in kept_indices:
        cand_box = bbox_preds[idx]["bbox"]
        if any(compute_iou_xywh(cand_box, bbox_preds[k]["bbox"]) > iou_threshold for k in final_indices):
            continue
        final_indices.append(idx)

    out_bbox = [bbox_preds[i] for i in final_indices]
    out_segm = [segm_preds[i] for i in final_indices] if segm_preds is not None else None
    out_vis = [vis_preds[i] for i in final_indices] if vis_preds is not None else None
    return out_bbox, out_segm, out_vis


def select_display_threshold(
    preds_by_image: dict[int, list[dict]],
    default_thresh: float = 0.40,
    fallback_thresh: float = 0.15,
) -> float:
    """Nitel cizimde tum kutularin elenmemesi icin uygun gorsellestirme esigi secer."""
    all_scores = [float(p["score"]) for items in preds_by_image.values() for p in items]
    if not all_scores:
        return default_thresh
    for cand in (default_thresh, 0.30, 0.25, 0.20, fallback_thresh):
        if any(s >= cand for s in all_scores):
            return cand
    return fallback_thresh


def build_test_coco_gt_dict(
    test_records: list[dict],
    all_annotations: list[dict],
    categories_list: list[dict],
) -> dict:
    """Test goruntuleri icin COCO GT sozlugunu (info/licenses dahil) olusturur."""
    test_ids = {r["id"] for r in test_records}
    test_anns = []
    for ann in all_annotations:
        if ann["image_id"] in test_ids and ann.get("iscrowd", 0) == 0:
            ann_copy = dict(ann)
            ann_copy.setdefault("iscrowd", 0)
            test_anns.append(ann_copy)

    return {
        "info": {"description": "Panoramic Dental Test Split", "version": "1.0"},
        "licenses": [],
        "images": [dict(r) for r in test_records],
        "annotations": test_anns,
        "categories": [dict(c) for c in categories_list],
    }


def build_test_coco_gt(
    test_records: list[dict],
    all_annotations: list[dict],
    categories_list: list[dict],
):
    """Test goruntuleri icin `pycocotools.COCO` GT nesnesi olusturur."""
    try:
        from pycocotools.coco import COCO
    except ImportError as exc:
        raise ImportError(
            "COCO degerlendirmesi icin 'pycocotools' gereklidir. "
            "Kurulum icin: pip install -r requirements.txt"
        ) from exc

    gt_dict = build_test_coco_gt_dict(test_records, all_annotations, categories_list)
    coco_gt = COCO()
    coco_gt.dataset = gt_dict
    coco_gt.createIndex()
    return coco_gt


def compute_coco_metrics(coco_gt, predictions: list[dict], iou_type: str) -> dict[str, float]:
    """Bos tahmin korumali COCOeval calistirir ve yuzde (%) cinsinden metrikler dondurur."""
    try:
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ImportError(
            "COCO metrikleri icin 'pycocotools' gereklidir. "
            "Kurulum icin: pip install -r requirements.txt"
        ) from exc

    if len(predictions) == 0:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0, "AR100": 0.0}

    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    s = coco_eval.stats
    return {
        "AP": float(s[0] * 100.0),
        "AP50": float(s[1] * 100.0),
        "AP75": float(s[2] * 100.0),
        "AP_s": float(s[3] * 100.0),
        "AP_m": float(s[4] * 100.0),
        "AP_l": float(s[5] * 100.0),
        "AR100": float(s[8] * 100.0),
    }


def evaluate_mask2former_test(
    checkpoint_dir: Path,
    processor,
    test_records: list[dict],
    img_root: Path,
    idx_to_cat: dict[int, int],
    device: torch.device,
    score_thresh: float = 0.05,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: int = 8,
    warmup_iters: int = 5,
    apply_postproc: bool = False,
    nms_iou_threshold: float = 0.65,
    border_margin_ratio: float = 0.04,
    min_area_ratio: float = 0.0004,
    max_area_ratio: float = 0.12,
):
    """Mask2Former en iyi modelini test kumesinde olcer; segm/bbox tahminleri ve saf gecikme dondurur."""
    try:
        from pycocotools import mask as coco_mask
        from tqdm.auto import tqdm
        from transformers import Mask2FormerForUniversalSegmentation
    except ImportError as exc:
        raise ImportError(
            "Mask2Former testi icin 'transformers', 'pycocotools' ve 'tqdm' gereklidir."
        ) from exc

    model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint_dir).to(device)
    model.eval()

    segm_preds, bbox_preds = [], []
    latencies_ms = []
    preds_by_image = {}

    first_rgb = apply_clahe_rgb(
        cv2.cvtColor(cv2.imread(str(img_root / test_records[0]["file_name"])), cv2.COLOR_BGR2RGB),
        clip_limit=clahe_clip_limit,
        grid_size=clahe_grid_size,
    )
    warm_inputs = processor(images=first_rgb, return_tensors="pt")
    warm_pv = warm_inputs["pixel_values"].to(device)
    warm_pm = warm_inputs["pixel_mask"].to(device) if "pixel_mask" in warm_inputs else None
    with torch.no_grad():
        for _ in range(max(0, warmup_iters)):
            _ = model(pixel_values=warm_pv, pixel_mask=warm_pm)
    if device.type == "cuda":
        torch.cuda.synchronize()

    for rec in tqdm(test_records, desc="[Test] Mask2Former"):
        img_rgb = apply_clahe_rgb(
            cv2.cvtColor(cv2.imread(str(img_root / rec["file_name"])), cv2.COLOR_BGR2RGB),
            clip_limit=clahe_clip_limit,
            grid_size=clahe_grid_size,
        )
        h, w = img_rgb.shape[:2]
        inputs = processor(images=img_rgb, return_tensors="pt")
        pv = inputs["pixel_values"].to(device)
        pm = inputs["pixel_mask"].to(device) if "pixel_mask" in inputs else None

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(pixel_values=pv, pixel_mask=pm)
            result = processor.post_process_instance_segmentation(
                outputs,
                target_sizes=[(h, w)],
                threshold=score_thresh,
            )[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        seg_map = result["segmentation"].cpu().numpy()
        img_segm_preds, img_bbox_preds, img_vis_preds = [], [], []
        for seg_info in result["segments_info"]:
            seg_id = int(seg_info["id"])
            bin_mask = (seg_map == seg_id).astype(np.uint8)
            if bin_mask.sum() == 0:
                continue

            score = float(seg_info["score"])
            coco_cat_id = idx_to_cat[int(seg_info["label_id"])]
            rle = coco_mask.encode(np.asfortranarray(bin_mask))
            rle_json = {"size": [int(h), int(w)], "counts": rle["counts"].decode("utf-8")}
            bbox_xywh = [float(v) for v in coco_mask.toBbox(rle).tolist()]

            img_segm_preds.append(
                {
                    "image_id": int(rec["id"]),
                    "category_id": int(coco_cat_id),
                    "segmentation": rle_json,
                    "score": score,
                }
            )
            img_bbox_preds.append(
                {
                    "image_id": int(rec["id"]),
                    "category_id": int(coco_cat_id),
                    "bbox": bbox_xywh,
                    "score": score,
                }
            )
            img_vis_preds.append(
                {
                    "mask": bin_mask,
                    "bbox": bbox_xywh,
                    "score": score,
                    "label_idx": int(seg_info["label_id"]),
                }
            )

        if apply_postproc and img_bbox_preds:
            img_bbox_preds, img_segm_preds, img_vis_preds = filter_and_nms_predictions(
                img_bbox_preds,
                img_w=w,
                img_h=h,
                segm_preds=img_segm_preds,
                vis_preds=img_vis_preds,
                iou_threshold=nms_iou_threshold,
                border_margin_ratio=border_margin_ratio,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            )

        segm_preds.extend(img_segm_preds)
        bbox_preds.extend(img_bbox_preds)
        preds_by_image[rec["id"]] = img_vis_preds

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return segm_preds, bbox_preds, latencies_ms, preds_by_image


def evaluate_deformable_detr_test(
    checkpoint_dir: Path,
    processor,
    test_records: list[dict],
    img_root: Path,
    idx_to_cat: dict[int, int],
    device: torch.device,
    score_thresh: float = 0.05,
    clahe_clip_limit: float = 2.0,
    clahe_grid_size: int = 8,
    warmup_iters: int = 5,
    apply_postproc: bool = False,
    nms_iou_threshold: float = 0.65,
    border_margin_ratio: float = 0.04,
    min_area_ratio: float = 0.0004,
    max_area_ratio: float = 0.12,
):
    """Deformable DETR en iyi modelini test kumesinde olcer; xywh bbox tahminleri ve saf gecikme dondurur."""
    try:
        from tqdm.auto import tqdm
        from transformers import DeformableDetrForObjectDetection
    except ImportError as exc:
        raise ImportError(
            "Deformable DETR testi icin 'transformers' ve 'tqdm' gereklidir."
        ) from exc

    model = DeformableDetrForObjectDetection.from_pretrained(checkpoint_dir).to(device)
    model.eval()

    bbox_preds = []
    latencies_ms = []
    preds_by_image = {}

    first_rgb = apply_clahe_rgb(
        cv2.cvtColor(cv2.imread(str(img_root / test_records[0]["file_name"])), cv2.COLOR_BGR2RGB),
        clip_limit=clahe_clip_limit,
        grid_size=clahe_grid_size,
    )
    warm_inputs = processor(images=first_rgb, return_tensors="pt")
    warm_pv = warm_inputs["pixel_values"].to(device)
    warm_pm = warm_inputs["pixel_mask"].to(device) if "pixel_mask" in warm_inputs else None
    with torch.no_grad():
        for _ in range(max(0, warmup_iters)):
            _ = model(pixel_values=warm_pv, pixel_mask=warm_pm)
    if device.type == "cuda":
        torch.cuda.synchronize()

    for rec in tqdm(test_records, desc="[Test] Deformable DETR"):
        img_rgb = apply_clahe_rgb(
            cv2.cvtColor(cv2.imread(str(img_root / rec["file_name"])), cv2.COLOR_BGR2RGB),
            clip_limit=clahe_clip_limit,
            grid_size=clahe_grid_size,
        )
        h, w = img_rgb.shape[:2]
        inputs = processor(images=img_rgb, return_tensors="pt")
        pv = inputs["pixel_values"].to(device)
        pm = inputs["pixel_mask"].to(device) if "pixel_mask" in inputs else None
        target_sizes = torch.tensor([[h, w]], device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model(pixel_values=pv, pixel_mask=pm)
            result = processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=score_thresh,
            )[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        img_bbox_preds, img_vis_preds = [], []
        boxes_xyxy = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        labels = result["labels"].cpu().numpy()

        for box, score, lbl_idx in zip(boxes_xyxy, scores, labels):
            bbox_xywh = xyxy_to_xywh(box.tolist())
            if bbox_xywh[2] < 1.0 or bbox_xywh[3] < 1.0:
                continue
            coco_cat_id = idx_to_cat[int(lbl_idx)]

            img_bbox_preds.append(
                {
                    "image_id": int(rec["id"]),
                    "category_id": int(coco_cat_id),
                    "bbox": bbox_xywh,
                    "score": float(score),
                }
            )
            img_vis_preds.append(
                {
                    "bbox": bbox_xywh,
                    "score": float(score),
                    "label_idx": int(lbl_idx),
                }
            )

        if apply_postproc and img_bbox_preds:
            img_bbox_preds, _, img_vis_preds = filter_and_nms_predictions(
                img_bbox_preds,
                img_w=w,
                img_h=h,
                segm_preds=None,
                vis_preds=img_vis_preds,
                iou_threshold=nms_iou_threshold,
                border_margin_ratio=border_margin_ratio,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            )

        bbox_preds.extend(img_bbox_preds)
        preds_by_image[rec["id"]] = img_vis_preds

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return bbox_preds, latencies_ms, preds_by_image


def build_summary_dataframe(rows: list[dict], out_csv_path: Path) -> pd.DataFrame:
    """Nicel karsilastirma tablosunu olusturur ve CSV olarak diske yazar."""
    df = pd.DataFrame(rows)
    out_csv_path = Path(out_csv_path)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv_path, index=False, encoding="utf-8-sig")
    return df
