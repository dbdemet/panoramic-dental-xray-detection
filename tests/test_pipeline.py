"""Panoramik dis rontgeni boru hatti icin birim ve entegrasyon testleri."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data_converter import (
    build_category_mappings,
    extract_patient_group,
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
    build_test_coco_gt_dict,
    filter_and_nms_predictions,
    select_display_threshold,
    xyxy_to_xywh,
)
from src.preprocessing import ann_to_binary_mask, apply_clahe_rgb, mask_to_coco_bbox
from src.visualizer import plot_loss_curves, plot_v1_vs_v2_comparison, visualize_clahe_sanity_check


def _write_synthetic_xray(path: Path, width: int = 200, height: int = 100) -> None:
    rng = np.random.default_rng(123)
    img = rng.integers(30, 180, size=(height, width, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


class _MockMask2FormerProcessor:
    def __init__(self, target_h: int = 64, target_w: int = 128):
        self.target_h = target_h
        self.target_w = target_w

    def __call__(self, images, return_tensors="pt"):
        arr = cv2.resize(images, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
        return {"pixel_values": tensor}


class _MockDeformableDetrProcessor:
    def __init__(self, target_h: int = 64, target_w: int = 128):
        self.target_h = target_h
        self.target_w = target_w

    def __call__(self, images, annotations=None, return_tensors="pt"):
        arr = cv2.resize(images, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
        anns = (annotations or {}).get("annotations", [])
        if len(anns) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32)
            labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.long)
        return {
            "pixel_values": tensor,
            "labels": [{"boxes": boxes, "class_labels": labels, "image_id": torch.tensor([annotations["image_id"]])}],
        }


class PipelineTestSuite(unittest.TestCase):
    def test_supervisely_to_coco_and_single_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            (raw_dir / "img").mkdir(parents=True)
            (raw_dir / "ann").mkdir(parents=True)

            for idx, name in enumerate(["patient_01_a.png", "patient_01_b.png", "patient_02.png", "patient_03.png"]):
                _write_synthetic_xray(raw_dir / "img" / name)
                sv_json = {
                    "objects": [
                        {
                            "classTitle": "11" if idx % 2 == 0 else "21",
                            "points": {"exterior": [[20, 20], [50, 20], [50, 60], [20, 60]]},
                        },
                        {
                            "classTitle": "12",
                            "points": {"exterior": [[70, 25], [95, 25], [95, 65], [70, 65]]},
                        },
                    ]
                }
                with open(raw_dir / "ann" / f"{name}.json", "w", encoding="utf-8") as f:
                    json.dump(sv_json, f)

            coco_multi = prepare_dental_coco_dataset(raw_dir, tmp_path / "coco_multi", single_class_mode=False)
            self.assertIn("info", coco_multi)
            self.assertIn("licenses", coco_multi)
            self.assertEqual(len(coco_multi["images"]), 4)
            self.assertEqual(len(coco_multi["annotations"]), 8)
            self.assertEqual([c["id"] for c in coco_multi["categories"]], [1, 2, 3])
            for ann in coco_multi["annotations"]:
                self.assertGreater(ann["area"], 0.0)
                self.assertGreater(ann["bbox"][2], 0.0)
                self.assertGreater(ann["bbox"][3], 0.0)

            coco_single = prepare_dental_coco_dataset(raw_dir, tmp_path / "coco_single", single_class_mode=True)
            self.assertEqual(coco_single["categories"], [{"id": 1, "name": "tooth", "supercategory": "dental"}])
            self.assertTrue(all(a["category_id"] == 1 for a in coco_single["annotations"]))

    def test_labelme_yolo_mask_and_coco_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1) LabelMe JSON
            lm_dir = tmp_path / "labelme"
            lm_dir.mkdir()
            _write_synthetic_xray(lm_dir / "scan1.png")
            with open(lm_dir / "scan1.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "shapes": [
                            {"label": "molar", "points": [[10, 10], [40, 10], [40, 50], [10, 50]]},
                        ]
                    },
                    f,
                )
            lm_coco = prepare_dental_coco_dataset(lm_dir, tmp_path / "out_lm")
            self.assertEqual(len(lm_coco["annotations"]), 1)
            self.assertEqual(lm_coco["categories"][0]["name"], "molar")

            # 2) YOLO polygon .txt
            yolo_dir = tmp_path / "yolo"
            yolo_dir.mkdir()
            _write_synthetic_xray(yolo_dir / "scan2.png", width=200, height=100)
            (yolo_dir / "classes.txt").write_text("incisor\ncanine\n", encoding="utf-8")
            (yolo_dir / "scan2.txt").write_text("0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
            yolo_coco = prepare_dental_coco_dataset(yolo_dir, tmp_path / "out_yolo")
            self.assertEqual(len(yolo_coco["annotations"]), 1)
            self.assertEqual(yolo_coco["categories"][0]["name"], "incisor")

            # 3) Binary PNG mask
            mask_root = tmp_path / "masks_ds"
            (mask_root / "images").mkdir(parents=True)
            (mask_root / "human_masks").mkdir(parents=True)
            _write_synthetic_xray(mask_root / "images" / "scan3.png", width=200, height=100)
            m = np.zeros((100, 200), dtype=np.uint8)
            m[20:60, 30:70] = 255
            cv2.imwrite(str(mask_root / "human_masks" / "scan3.png"), m)
            mask_coco = prepare_dental_coco_dataset(mask_root, tmp_path / "out_mask")
            self.assertEqual(len(mask_coco["annotations"]), 1)

            # 4) Existing COCO JSON
            existing_coco = prepare_dental_coco_dataset(tmp_path / "out_lm", tmp_path / "out_reimport")
            self.assertEqual(len(existing_coco["images"]), 1)
            self.assertEqual(len(existing_coco["annotations"]), 1)

    def test_patient_group_and_leakage_free_split(self):
        self.assertEqual(extract_patient_group("00001_patient_001_a.jpg"), "patient_001")
        self.assertEqual(extract_patient_group("patient_001_b.jpg"), "patient_001")
        self.assertNotEqual(extract_patient_group("2023_01_001.jpg"), extract_patient_group("2023_01_002.jpg"))

        images = [
            {"id": 1, "file_name": "images/00001_patient_01_a.png", "orig_file_name": "patient_01_a.png"},
            {"id": 2, "file_name": "images/00002_patient_01_b.png", "orig_file_name": "patient_01_b.png"},
            {"id": 3, "file_name": "images/00003_patient_02.png", "orig_file_name": "patient_02.png"},
            {"id": 4, "file_name": "images/00004_patient_03.png", "orig_file_name": "patient_03.png"},
            {"id": 5, "file_name": "images/00005_patient_04.png", "orig_file_name": "patient_04.png"},
            {"id": 6, "file_name": "images/00006_patient_05.png", "orig_file_name": "patient_05.png"},
        ]
        splits = split_dataset_leakage_free(images, seed=42)
        split_groups = {
            k: {extract_patient_group(r["orig_file_name"]) for r in v}
            for k, v in splits.items()
        }
        self.assertTrue(split_groups["train"].isdisjoint(split_groups["val"]))
        self.assertTrue(split_groups["train"].isdisjoint(split_groups["test"]))
        self.assertTrue(split_groups["val"].isdisjoint(split_groups["test"]))

        total_imgs = sum(len(v) for v in splits.values())
        self.assertEqual(total_imgs, len(images))

    def test_clahe_and_mask_bbox_roundtrip(self):
        img = np.full((80, 160, 3), 100, dtype=np.uint8)
        img[20:60, 40:120] = 200
        clahe_img = apply_clahe_rgb(img)
        self.assertEqual(clahe_img.shape, img.shape)
        self.assertEqual(clahe_img.dtype, np.uint8)

        ann_poly = {"segmentation": [[30, 20, 70, 20, 70, 50, 30, 50]], "bbox": [30, 20, 40, 30]}
        mask = ann_to_binary_mask(ann_poly, 80, 160)
        self.assertGreater(int(mask.sum()), 0)
        bbox = mask_to_coco_bbox(mask)
        self.assertIsNotNone(bbox)
        self.assertAlmostEqual(bbox[0], 30.0, delta=1.0)
        self.assertAlmostEqual(bbox[1], 20.0, delta=1.0)

        ann_bbox_only = {"bbox": [10, 10, 20, 15]}
        mask_b = ann_to_binary_mask(ann_bbox_only, 80, 160)
        self.assertEqual(int(mask_b.sum()), 20 * 15)

    def test_datasets_and_collate_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            img_dir.mkdir()
            _write_synthetic_xray(img_dir / "a.png", width=200, height=100)
            _write_synthetic_xray(img_dir / "b.png", width=200, height=100)

            records = [
                {"id": 1, "file_name": "images/a.png", "width": 200, "height": 100},
                {"id": 2, "file_name": "images/b.png", "width": 200, "height": 100},  # 0-instance image
            ]
            anns = [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": [[20.0, 20.0, 80.0, 20.0, 80.0, 60.0, 20.0, 60.0]],
                    "bbox": [20.0, 20.0, 60.0, 40.0],
                    "area": 2400.0,
                    "iscrowd": 0,
                }
            ]
            maps = build_category_mappings([{"id": 1, "name": "tooth"}])

            # 50x100 -> 32'nin kati olan 64x128'e pad edilmeli
            m2f_ds = Mask2FormerDentalDataset(
                records, anns, tmp_path, _MockMask2FormerProcessor(50, 100), maps["cat_id_to_idx"]
            )
            m2f_batch = next(iter(DataLoader(m2f_ds, batch_size=2, collate_fn=collate_mask2former)))
            self.assertEqual(tuple(m2f_batch["pixel_values"].shape), (2, 3, 64, 128))
            self.assertEqual(tuple(m2f_batch["pixel_mask"].shape), (2, 64, 128))
            self.assertEqual(int(m2f_batch["pixel_mask"][0, 49, 99].item()), 1)
            self.assertEqual(int(m2f_batch["pixel_mask"][0, 63, 127].item()), 0)
            self.assertEqual(tuple(m2f_batch["mask_labels"][0].shape), (1, 64, 128))
            self.assertEqual(tuple(m2f_batch["mask_labels"][1].shape), (0, 64, 128))

            detr_ds = DeformableDetrDentalDataset(
                records, anns, tmp_path, _MockDeformableDetrProcessor(50, 100), maps["cat_id_to_idx"]
            )
            detr_batch = next(iter(DataLoader(detr_ds, batch_size=2, collate_fn=collate_deformable_detr)))
            self.assertEqual(tuple(detr_batch["pixel_values"].shape), (2, 3, 64, 128))
            self.assertEqual(len(detr_batch["labels"]), 2)
            self.assertEqual(detr_batch["labels"][0]["boxes"].shape[0], 1)
            self.assertEqual(detr_batch["labels"][1]["boxes"].shape[0], 0)

    def test_evaluator_helpers(self):
        self.assertEqual(xyxy_to_xywh([10.0, 20.0, 50.0, 80.0]), [10.0, 20.0, 40.0, 60.0])
        self.assertEqual(xyxy_to_xywh([30.0, 40.0, 10.0, 20.0]), [30.0, 40.0, 0.0, 0.0])

        gt = build_test_coco_gt_dict(
            test_records=[{"id": 2, "file_name": "b.png", "width": 100, "height": 100}],
            all_annotations=[
                {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0},
                {"id": 2, "image_id": 2, "category_id": 1, "iscrowd": 0},
                {"id": 3, "image_id": 2, "category_id": 1, "iscrowd": 1},
            ],
            categories_list=[{"id": 1, "name": "tooth"}],
        )
        self.assertIn("info", gt)
        self.assertIn("licenses", gt)
        self.assertEqual(len(gt["annotations"]), 1)
        self.assertEqual(gt["annotations"][0]["id"], 2)

    def test_visualizer_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            img_dir = tmp_path / "images"
            img_dir.mkdir()
            _write_synthetic_xray(img_dir / "vis.png", width=200, height=100)

            sample_rec = {"id": 1, "file_name": "images/vis.png", "width": 200, "height": 100}
            anns = [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": [[20, 20, 70, 20, 70, 60, 20, 60]],
                    "bbox": [20, 20, 50, 40],
                }
            ]
            clahe_png = visualize_clahe_sanity_check(
                sample_rec, anns, tmp_path, tmp_path / "clahe.png", show=False
            )
            self.assertTrue(clahe_png.exists() and clahe_png.stat().st_size > 0)

            loss_png = plot_loss_curves(
                {
                    "Mask2Former": {"train_loss": [20.0, 12.0], "val_loss": [22.0, 14.0]},
                    "Deformable DETR": {"train_loss": [3.0, 1.8], "val_loss": [3.2, 2.0]},
                },
                tmp_path / "loss.png",
                show=False,
            )
            self.assertTrue(loss_png.exists() and loss_png.stat().st_size > 0)

    def test_postprocessing_nms_and_border_filter(self):
        # 200x100 goruntude: 1 gecerli dis, 1 cakisan kopya (NMS ile elenmeli),
        # 1 kenar artefakti (border_margin ile elenmeli), 1 dev kutu (max_area ile elenmeli)
        bboxes = [
            {"image_id": 1, "category_id": 1, "bbox": [40.0, 20.0, 20.0, 40.0], "score": 0.90},
            {"image_id": 1, "category_id": 1, "bbox": [41.0, 21.0, 20.0, 40.0], "score": 0.70},
            {"image_id": 1, "category_id": 1, "bbox": [0.0, 20.0, 6.0, 40.0], "score": 0.85},
            {"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 180.0, 80.0], "score": 0.80},
        ]
        segms = [{"id": i} for i in range(4)]
        vis = [{"score": b["score"], "bbox": b["bbox"]} for b in bboxes]

        out_b, out_s, out_v = filter_and_nms_predictions(
            bboxes, img_w=200, img_h=100, segm_preds=segms, vis_preds=vis, iou_threshold=0.65
        )
        self.assertEqual(len(out_b), 1)
        self.assertEqual(out_b[0]["score"], 0.90)
        self.assertEqual(out_s[0]["id"], 0)
        self.assertEqual(len(out_v), 1)

        self.assertEqual(select_display_threshold({1: [{"score": 0.22}]}, default_thresh=0.40), 0.20)
        self.assertEqual(select_display_threshold({1: [{"score": 0.55}]}, default_thresh=0.40), 0.40)

    def test_v1_vs_v2_comparison_plot(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rows_v1 = [
                {"Model": "Mask2Former (Swin-Tiny)", "Gorev": "Instance Maske (segm)", "AP (%)": 42.0, "AP50 (%)": 80.0, "AP75 (%)": 35.0, "AR100 (%)": 49.0},
                {"Model": "Mask2Former (Swin-Tiny)", "Gorev": "Kutu (bbox - maskeden)", "AP (%)": 47.0, "AP50 (%)": 88.0, "AP75 (%)": 39.0, "AR100 (%)": 57.0},
                {"Model": "Deformable DETR (ResNet-50)", "Gorev": "Kutu (bbox)", "AP (%)": 23.0, "AP50 (%)": 46.0, "AP75 (%)": 18.0, "AR100 (%)": 48.0},
            ]
            rows_v2 = [
                {"Model": "Mask2Former (Swin-Tiny)", "Gorev": "Instance Maske (segm)", "AP (%)": 46.0, "AP50 (%)": 83.0, "AP75 (%)": 41.0, "AR100 (%)": 53.0},
                {"Model": "Mask2Former (Swin-Tiny)", "Gorev": "Kutu (bbox - maskeden)", "AP (%)": 51.0, "AP50 (%)": 90.0, "AP75 (%)": 45.0, "AR100 (%)": 60.0},
                {"Model": "Deformable DETR (ResNet-50)", "Gorev": "Kutu (bbox)", "AP (%)": 31.0, "AP50 (%)": 58.0, "AP75 (%)": 25.0, "AR100 (%)": 55.0},
            ]
            c1, c2 = tmp_path / "v1.csv", tmp_path / "v2.csv"
            pd.DataFrame(rows_v1).to_csv(c1, index=False)
            pd.DataFrame(rows_v2).to_csv(c2, index=False)

            out_png = plot_v1_vs_v2_comparison(c1, c2, tmp_path / "v1_v2.png", show=False)
            self.assertTrue(out_png.exists() and out_png.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
