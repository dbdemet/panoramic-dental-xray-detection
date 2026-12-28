"""Veri seti indirme, evrensel COCO donusturucu ve sizintisiz hasta bazli bolunme."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import shutil
import tarfile
import zipfile

import cv2
import numpy as np

try:
    from pycocotools import mask as coco_mask
except ImportError:
    coco_mask = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def natural_sort_key(text: str):
    """Sayisal sinif adlarini (orn. '1', '2', '10') dogal sirada siralar."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(text))]


def polygon_area_and_bbox(points: list, width: int, height: int):
    """Poligon noktalarindan duzlestirilmis COCO segmentasyonu, alan ve [x, y, w, h] kutusu uretir."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
        return None
    pts = pts[:, :2]
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(width))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(height))

    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * float(np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
    if area < 4.0:
        return None

    x_min = float(np.min(x))
    y_min = float(np.min(y))
    x_max = float(np.max(x))
    y_max = float(np.max(y))
    bw = x_max - x_min
    bh = y_max - y_min
    if bw < 2.0 or bh < 2.0:
        return None

    flat_poly = [round(float(v), 2) for v in pts.reshape(-1).tolist()]
    return [flat_poly], area, [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)]


def is_mask_image_path(path: Path, root_dir: Path | None = None) -> bool:
    """Maske veya gizli onbellek klasorundeki dosyalari ham rontgen goruntulerinden ayirir."""
    if root_dir is not None:
        try:
            dir_parts = [p.lower() for p in path.relative_to(root_dir).parts[:-1]]
        except ValueError:
            dir_parts = [p.lower() for p in path.parts[:-1]]
    else:
        dir_parts = [path.parent.name.lower()]

    stem_lower = path.stem.lower()
    if any(p.startswith(".") or "__macosx" in p for p in dir_parts):
        return True
    mask_dir_names = {
        "mask",
        "masks",
        "human_masks",
        "machine_masks",
        "masks_human",
        "masks_machine",
        "labels",
        "label",
    }
    if any(p in mask_dir_names for p in dir_parts):
        return True
    if stem_lower.endswith("_mask") or stem_lower.endswith("-mask"):
        return True
    return False


def extract_archives_in_dir(target_dir: Path) -> None:
    """Dizin icindeki .zip ve .tar* arsivlerini (daha once acilmadiysa) cikarir."""
    target_dir = Path(target_dir)
    for archive in sorted(target_dir.glob("*.zip")):
        marker = target_dir / f".extracted_{archive.stem}"
        if marker.exists():
            continue
        print(f"Arsiv aciliyor: {archive}")
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(target_dir)
        marker.touch()

    for archive in sorted(list(target_dir.glob("*.tar")) + list(target_dir.glob("*.tar.gz")) + list(target_dir.glob("*.tgz"))):
        marker = target_dir / f".extracted_{archive.stem}"
        if marker.exists():
            continue
        print(f"Arsiv aciliyor: {archive}")
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(target_dir)
        marker.touch()


def download_huggingface_dataset(hf_dataset_id: str, raw_dir: Path) -> Path:
    """Hugging Face veri setini yerel dizine indirir; gerekirse parquet/arrow'dan disa aktarir."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Hugging Face veri seti indirmek icin 'huggingface_hub' gereklidir. "
            "Kurulum icin: pip install -r requirements.txt"
        ) from exc

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Hugging Face veri seti indiriliyor: {hf_dataset_id} -> {raw_dir}")
    snapshot_download(
        repo_id=hf_dataset_id,
        repo_type="dataset",
        local_dir=str(raw_dir),
        ignore_patterns=["*.md", "*.git*"],
    )
    extract_archives_in_dir(raw_dir)

    direct_imgs = [
        p
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_mask_image_path(p, raw_dir)
    ]
    if len(direct_imgs) == 0:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "Parquet/Arrow veri setini acmak icin 'datasets' paketi gereklidir. "
                "Kurulum icin: pip install -r requirements.txt"
            ) from exc

        print("Ham goruntu dogrudan bulunamadi; `datasets.load_dataset` ile disa aktariliyor...")
        ds_dict = load_dataset(hf_dataset_id)
        export_img_dir = raw_dir / "exported_images"
        export_mask_dir = raw_dir / "exported_masks"
        export_img_dir.mkdir(parents=True, exist_ok=True)
        export_mask_dir.mkdir(parents=True, exist_ok=True)
        counter = 0
        for split_name, ds in ds_dict.items():
            for row in ds:
                img_obj = row.get("image") or row.get("img")
                if img_obj is None:
                    continue
                fname = f"{split_name}_{counter:05d}.png"
                img_obj.convert("RGB").save(export_img_dir / fname)
                mask_obj = row.get("mask") or row.get("label") or row.get("human_mask")
                if hasattr(mask_obj, "save"):
                    mask_obj.save(export_mask_dir / fname)
                ann_obj = row.get("annotations") or row.get("json")
                if isinstance(ann_obj, (dict, list, str)):
                    ann_data = json.loads(ann_obj) if isinstance(ann_obj, str) else ann_obj
                    with open(export_img_dir / f"{Path(fname).stem}.json", "w", encoding="utf-8") as jf:
                        json.dump(ann_data, jf)
                counter += 1

    print(f"Veri seti hazir: {raw_dir}")
    return raw_dir


def _extract_polygons_from_per_image_json(data, width: int, height: int) -> list[tuple]:
    """Supervisely, LabelMe veya genel poligon JSON semalarini ayristirir."""
    parsed = []
    if isinstance(data, dict):
        if isinstance(data.get("objects"), list):
            for obj in data["objects"]:
                pts_block = obj.get("points", {})
                exterior = pts_block.get("exterior") if isinstance(pts_block, dict) else pts_block
                if not exterior:
                    continue
                label = str(obj.get("classTitle") or obj.get("label") or obj.get("category") or "tooth")
                res = polygon_area_and_bbox(exterior, width, height)
                if res is not None:
                    parsed.append((label, res[0], res[1], res[2]))

        elif isinstance(data.get("shapes"), list):
            for shape in data["shapes"]:
                pts = shape.get("points")
                if not pts:
                    continue
                label = str(shape.get("label") or shape.get("classTitle") or "tooth")
                res = polygon_area_and_bbox(pts, width, height)
                if res is not None:
                    parsed.append((label, res[0], res[1], res[2]))

        elif isinstance(data.get("annotations"), list):
            for obj in data["annotations"]:
                pts = obj.get("points") or obj.get("polygon") or obj.get("exterior")
                if not pts and isinstance(obj.get("segmentation"), list) and len(obj["segmentation"]) > 0:
                    flat = obj["segmentation"][0]
                    pts = [[flat[i], flat[i + 1]] for i in range(0, len(flat) - 1, 2)]
                if not pts:
                    continue
                label = str(obj.get("class_label") or obj.get("label") or obj.get("category_id") or "tooth")
                res = polygon_area_and_bbox(pts, width, height)
                if res is not None:
                    parsed.append((label, res[0], res[1], res[2]))

    elif isinstance(data, list):
        for obj in data:
            if not isinstance(obj, dict):
                continue
            pts = obj.get("points") or obj.get("polygon")
            if not pts:
                continue
            label = str(obj.get("label") or obj.get("class_label") or obj.get("classTitle") or "tooth")
            res = polygon_area_and_bbox(pts, width, height)
            if res is not None:
                parsed.append((label, res[0], res[1], res[2]))

    return parsed


def _extract_polygons_from_mask(mask_path: Path, width: int, height: int) -> list[tuple]:
    """Ikili veya instance PNG maskelerinden dis kontur poligonlarini cikarir."""
    mask_img = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_img is None:
        return []
    if mask_img.ndim == 3:
        mask_img = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    if mask_img.shape[:2] != (height, width):
        mask_img = cv2.resize(mask_img, (width, height), interpolation=cv2.INTER_NEAREST)

    unique_vals = [int(v) for v in np.unique(mask_img) if v > 0]
    parsed = []
    if len(unique_vals) == 1:
        binary = (mask_img > 0).astype(np.uint8)
        num_labels, cc_map = cv2.connectedComponents(binary)
        iter_masks = [(cc_map == cid).astype(np.uint8) for cid in range(1, num_labels)]
    else:
        iter_masks = [(mask_img == val).astype(np.uint8) for val in unique_vals]

    for inst_mask in iter_masks:
        contours, _ = cv2.findContours(inst_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts = cnt.reshape(-1, 2).tolist()
            res = polygon_area_and_bbox(pts, width, height)
            if res is not None:
                parsed.append(("tooth", res[0], res[1], res[2]))
    return parsed


def _bbox_and_area_from_seg(seg, h: int, w: int) -> tuple[list[float], float]:
    """Mevcut COCO JSON icinde eksik olan bbox veya area alanlarini hesaplar."""
    if isinstance(seg, list) and len(seg) > 0:
        if coco_mask is not None:
            rles = coco_mask.frPyObjects(seg, h, w)
            rle = coco_mask.merge(rles)
            return [round(float(v), 2) for v in coco_mask.toBbox(rle).tolist()], float(coco_mask.area(rle))
        pts = np.asarray(seg[0], dtype=np.float32).reshape(-1, 2)
        res = polygon_area_and_bbox(pts.tolist(), w, h)
        if res is not None:
            return res[2], float(res[1])
        return [0.0, 0.0, 0.0, 0.0], 0.0

    if isinstance(seg, dict):
        if coco_mask is None:
            raise ImportError(
                "RLE COCO etiketlerini okumak icin 'pycocotools' gereklidir. "
                "Kurulum icin: pip install -r requirements.txt"
            )
        rle = coco_mask.frPyObjects(seg, h, w) if isinstance(seg.get("counts"), list) else seg
        return [round(float(v), 2) for v in coco_mask.toBbox(rle).tolist()], float(coco_mask.area(rle))

    return [0.0, 0.0, 0.0, 0.0], 0.0


def prepare_dental_coco_dataset(
    source_dir: Path,
    output_coco_dir: Path,
    single_class_mode: bool = False,
    max_images: int | None = None,
) -> dict:
    """
    Kaynak dizindeki etiket bicimini otomatik algilar (COCO JSON, Supervisely, LabelMe,
    YOLO poligon veya PNG maske) ve birlesik `_annotations.coco.json` uretir.
    """
    source_dir = Path(source_dir)
    extract_archives_in_dir(source_dir)
    output_coco_dir = Path(output_coco_dir)
    out_img_dir = output_coco_dir / "images"
    if out_img_dir.exists():
        shutil.rmtree(out_img_dir)
    out_img_dir.mkdir(parents=True, exist_ok=True)

    coco_json_candidates = []
    for jp in sorted(source_dir.rglob("*.json")):
        if jp.name.startswith("."):
            continue
        try:
            with open(jp, "r", encoding="utf-8") as f:
                probe = json.load(f)
            if (
                isinstance(probe, dict)
                and isinstance(probe.get("images"), list)
                and isinstance(probe.get("annotations"), list)
            ):
                coco_json_candidates.append((jp, probe))
        except Exception:
            continue

    all_image_files = sorted(
        p
        for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not is_mask_image_path(p, source_dir)
    )
    img_by_name = {}
    for p in all_image_files:
        img_by_name.setdefault(p.name, p)

    raw_records = []

    if coco_json_candidates:
        print(f"COCO formatli JSON bulundu ({len(coco_json_candidates)} dosya). Birlestiriliyor...")
        for jp, probe in coco_json_candidates:
            cat_lookup = {c["id"]: str(c["name"]) for c in probe.get("categories", [])}
            anns_by_img = {}
            for ann in probe["annotations"]:
                if ann.get("iscrowd", 0) == 0:
                    anns_by_img.setdefault(ann["image_id"], []).append(ann)

            for im_rec in probe["images"]:
                fname = im_rec["file_name"]
                candidates = [
                    jp.parent / fname,
                    jp.parent / "images" / fname,
                    source_dir / fname,
                    img_by_name.get(Path(fname).name),
                ]
                src_path = next((c for c in candidates if c is not None and Path(c).exists()), None)
                if src_path is None:
                    continue
                img_bgr = cv2.imread(str(src_path))
                if img_bgr is None:
                    continue
                h, w = img_bgr.shape[:2]
                parsed_anns = []
                for ann in anns_by_img.get(im_rec["id"], []):
                    seg = ann.get("segmentation")
                    if not seg:
                        continue
                    label_name = cat_lookup.get(ann["category_id"], str(ann["category_id"]))
                    bbox = ann.get("bbox")
                    area = ann.get("area")
                    if bbox is None or area is None:
                        bbox, area = _bbox_and_area_from_seg(seg, h, w)
                    if area >= 4.0 and bbox[2] >= 2.0 and bbox[3] >= 2.0:
                        parsed_anns.append((label_name, seg, float(area), bbox))
                if len(parsed_anns) > 0:
                    raw_records.append((src_path, w, h, parsed_anns))
    else:
        all_jsons = {p.name: p for p in source_dir.rglob("*.json")}
        all_jsons_by_stem = {}
        for p in source_dir.rglob("*.json"):
            stem_clean = p.name
            for ext in IMAGE_EXTS:
                if stem_clean.lower().endswith(ext + ".json"):
                    stem_clean = stem_clean[: -(len(ext) + 5)]
                    break
            else:
                stem_clean = p.stem
            all_jsons_by_stem.setdefault(stem_clean, p)

        all_txts = {p.stem: p for p in source_dir.rglob("*.txt") if p.name.lower() != "classes.txt"}
        yolo_classes = {}
        for cp in source_dir.rglob("classes.txt"):
            lines = [ln.strip() for ln in cp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            yolo_classes = {i: name for i, name in enumerate(lines)}
            break

        mask_files = [
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and is_mask_image_path(p, source_dir)
        ]
        mask_by_stem = {}
        for mp in sorted(mask_files, key=lambda x: (0 if "human" in str(x).lower() else 1, str(x))):
            clean_stem = re.sub(r"(_mask|-mask)$", "", mp.stem, flags=re.IGNORECASE)
            mask_by_stem.setdefault(clean_stem, mp)

        print(
            f"Goruntu sayisi: {len(all_image_files)} | JSON: {len(all_jsons)} | "
            f"YOLO txt: {len(all_txts)} | Maske: {len(mask_by_stem)}"
        )
        for img_path in all_image_files:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            h, w = img_bgr.shape[:2]
            parsed_anns = []

            jp = all_jsons.get(img_path.name + ".json") or all_jsons_by_stem.get(img_path.stem)
            if jp is not None:
                with open(jp, "r", encoding="utf-8") as f:
                    jdata = json.load(f)
                parsed_anns = _extract_polygons_from_per_image_json(jdata, w, h)

            elif img_path.stem in all_txts:
                txt_path = all_txts[img_path.stem]
                for line in txt_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    cls_id = int(float(parts[0]))
                    coords = [float(x) for x in parts[1:]]
                    pts = np.asarray(coords, dtype=np.float32).reshape(-1, 2)
                    if np.max(pts) <= 1.0 + 1e-5:
                        pts[:, 0] *= float(w)
                        pts[:, 1] *= float(h)
                    label_name = yolo_classes.get(cls_id, str(cls_id + 1))
                    res = polygon_area_and_bbox(pts.tolist(), w, h)
                    if res is not None:
                        parsed_anns.append((label_name, res[0], res[1], res[2]))

            elif img_path.stem in mask_by_stem:
                parsed_anns = _extract_polygons_from_mask(mask_by_stem[img_path.stem], w, h)

            if len(parsed_anns) > 0:
                raw_records.append((img_path, w, h, parsed_anns))

    if len(raw_records) == 0:
        raise RuntimeError(f"'{source_dir}' icinde gecerli etiketli goruntu bulunamadi!")

    raw_records.sort(key=lambda r: str(r[0]))
    if max_images is not None and max_images > 0:
        raw_records = raw_records[:max_images]

    if single_class_mode:
        categories = [{"id": 1, "name": "tooth", "supercategory": "dental"}]
        label_to_coco_id = None
    else:
        unique_labels = sorted(
            {lbl for _, _, _, anns in raw_records for lbl, _, _, _ in anns},
            key=natural_sort_key,
        )
        categories = [
            {"id": idx + 1, "name": str(lbl), "supercategory": "dental"}
            for idx, lbl in enumerate(unique_labels)
        ]
        label_to_coco_id = {str(lbl): idx + 1 for idx, lbl in enumerate(unique_labels)}

    images_coco = []
    annotations_coco = []
    ann_id = 1

    for img_idx, (src_path, w, h, parsed_anns) in enumerate(raw_records, start=1):
        unique_name = f"{img_idx:05d}_{src_path.name}"
        dst_path = out_img_dir / unique_name
        shutil.copy2(src_path, dst_path)

        images_coco.append(
            {
                "id": img_idx,
                "file_name": f"images/{unique_name}",
                "orig_file_name": src_path.name,
                "width": int(w),
                "height": int(h),
            }
        )

        for label_name, seg, area, bbox in parsed_anns:
            cat_id = 1 if single_class_mode else label_to_coco_id[str(label_name)]
            annotations_coco.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "category_id": int(cat_id),
                    "segmentation": seg,
                    "area": float(area),
                    "bbox": [float(v) for v in bbox],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco_dict = {
        "info": {"description": "Panoramic Dental X-Ray COCO Dataset", "version": "1.0"},
        "licenses": [],
        "images": images_coco,
        "annotations": annotations_coco,
        "categories": categories,
    }
    coco_out_path = output_coco_dir / "_annotations.coco.json"
    with open(coco_out_path, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f)

    print(
        f"COCO donusumu tamamlandi -> Goruntu: {len(images_coco)} | "
        f"Ornek (Instance): {len(annotations_coco)} | Sinif sayisi: {len(categories)}"
    )
    return coco_dict


def extract_patient_group(file_name: str) -> str:
    """
    Ayni hastaya ait farkli kesit/kirpim dosyalarini tek grupta toplar.
    Ornegin 'patient_001_a.jpg' ve 'patient_001_b.jpg' -> 'patient_001',
    ancak '2023_01_001.jpg' ve '2023_01_002.jpg' ayri kalir.
    """
    stem = Path(file_name).stem
    stem = re.sub(r"^\d{5}_", "", stem)
    m = re.match(r"^((?:patient|case|subj|subject|pat|p)[_-]?\d+)(?:[_-].*)?$", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower()
    stripped = re.sub(
        r"([_-](?:slice|crop|view|aug|part)\d*|[_-][a-z])$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    return stripped.lower()


def split_dataset_leakage_free(
    images: list[dict],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, list[dict]]:
    """Hasta/goruntu grubu bazinda veri sizintisiz 70/15/15 bolunmesi uretir."""
    groups = {}
    for rec in images:
        grp = extract_patient_group(rec.get("orig_file_name", rec["file_name"]))
        groups.setdefault(grp, []).append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    if n_groups < 3:
        raise ValueError(f"Train/val/test bolunmesi icin en az 3 benzersiz grup gerekir, mevcut: {n_groups}")

    n_train = max(1, int(round(train_ratio * n_groups)))
    n_val = max(1, int(round(val_ratio * n_groups)))
    if n_train + n_val >= n_groups:
        n_train = max(1, n_groups - 2)
        n_val = 1

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train : n_train + n_val])
    test_keys = set(group_keys[n_train + n_val :])

    assert train_keys.isdisjoint(val_keys)
    assert train_keys.isdisjoint(test_keys)
    assert val_keys.isdisjoint(test_keys)

    splits = {
        "train": [r for k in train_keys for r in groups[k]],
        "val": [r for k in val_keys for r in groups[k]],
        "test": [r for k in test_keys for r in groups[k]],
    }
    for sp_name in splits:
        splits[sp_name].sort(key=lambda r: r["id"])

    train_ids = {r["id"] for r in splits["train"]}
    val_ids = {r["id"] for r in splits["val"]}
    test_ids = {r["id"] for r in splits["test"]}
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)
    return splits


def build_category_mappings(categories: list[dict]) -> dict:
    """COCO 1-indeksli sinif ID'leri ile modelin 0-indeksli bitisik siniflari arasinda esleme kurar."""
    sorted_cats = sorted(categories, key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: idx for idx, c in enumerate(sorted_cats)}
    idx_to_coco_cat_id = {idx: c["id"] for idx, c in enumerate(sorted_cats)}
    id2label = {idx: str(c["name"]) for idx, c in enumerate(sorted_cats)}
    label2id = {str(c["name"]): idx for idx, c in enumerate(sorted_cats)}
    return {
        "categories": sorted_cats,
        "cat_id_to_idx": cat_id_to_idx,
        "idx_to_coco_cat_id": idx_to_coco_cat_id,
        "id2label": id2label,
        "label2id": label2id,
    }
