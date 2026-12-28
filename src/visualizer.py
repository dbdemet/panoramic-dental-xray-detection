"""CLAHE on izleme, kayip egrileri ve nitel/zorlu hata ornekleri gorsellestirmesi."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

from src.datasets import group_annotations_by_image
from src.preprocessing import ann_to_binary_mask, apply_clahe_rgb, mask_to_coco_bbox


def _get_pyplot(show: bool):
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    return plt, patches


def visualize_clahe_sanity_check(
    sample_rec: dict,
    annotations: list[dict],
    img_root: Path,
    out_path: Path,
    clip_limit: float = 2.0,
    grid_size: int = 8,
    seed: int = 42,
    show: bool = False,
) -> Path:
    """Ham goruntu, CLAHE uygulanmis goruntu ve GT maske/kutu bindirmesini kaydeder."""
    plt, patches = _get_pyplot(show)
    img_path = Path(img_root) / sample_rec["file_name"]
    raw_rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    clahe_rgb = apply_clahe_rgb(raw_rgb, clip_limit=clip_limit, grid_size=grid_size)
    h, w = raw_rgb.shape[:2]

    anns = [a for a in annotations if a["image_id"] == sample_rec["id"]]
    overlay = clahe_rgb.copy().astype(np.float32)
    rng = np.random.default_rng(seed)
    boxes = []
    for a in anns:
        m = ann_to_binary_mask(a, h, w)
        if m.sum() == 0:
            continue
        color = rng.integers(60, 255, size=3, dtype=np.uint8)
        overlay[m > 0] = 0.55 * overlay[m > 0] + 0.45 * color
        bbox = mask_to_coco_bbox(m)
        if bbox is not None:
            boxes.append(bbox)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].imshow(raw_rgb)
    axes[0].set_title("Ham Panoramik Rontgen")
    axes[1].imshow(clahe_rgb)
    axes[1].set_title("CLAHE On Isleme Sonrasi")
    axes[2].imshow(overlay.astype(np.uint8))
    for bx, by, bw, bh in boxes:
        axes[2].add_patch(
            patches.Rectangle((bx, by), bw, bh, linewidth=1.2, edgecolor="lime", facecolor="none")
        )
    axes[2].set_title(f"CLAHE + Ground Truth ({len(boxes)} dis)")
    for ax in axes:
        ax.axis("off")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def plot_loss_curves(histories_dict: dict, out_path: Path, show: bool = False) -> Path:
    """Her model icin egitim ve dogrulama kayip egrilerini yan yana alt grafiklerde cizer."""
    plt, _ = _get_pyplot(show)
    names = list(histories_dict.keys())
    fig, axes = plt.subplots(1, max(1, len(names)), figsize=(6.5 * max(1, len(names)), 4.5))
    if len(names) <= 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        hist = histories_dict[name]
        epochs_x = np.arange(1, len(hist["train_loss"]) + 1)
        ax.plot(epochs_x, hist["train_loss"], marker="o", linewidth=2, label="Egitim Kaybi (Train)")
        ax.plot(epochs_x, hist["val_loss"], marker="s", linestyle="--", linewidth=2, label="Dogrulama Kaybi (Val)")
        ax.set_title(f"{name} — Kayip Egrisi")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
        ax.legend()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.suptitle("Egitim ve Dogrulama Kayip Karsilastirmasi", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def _draw_vis_panel(
    ax,
    patches_mod,
    img_rgb: np.ndarray,
    items: list[dict],
    title: str,
    draw_masks: bool = False,
    color_seed: int = 42,
) -> None:
    canvas = img_rgb.copy().astype(np.float32)
    rng = np.random.default_rng(color_seed)
    if draw_masks:
        for it in items:
            m = it.get("mask")
            if m is not None and m.sum() > 0:
                col = rng.integers(70, 255, size=3, dtype=np.uint8)
                canvas[m > 0] = 0.55 * canvas[m > 0] + 0.45 * col

    ax.imshow(canvas.astype(np.uint8))
    for it in items:
        bx, by, bw, bh = it["bbox"]
        ax.add_patch(
            patches_mod.Rectangle((bx, by), bw, bh, linewidth=1.3, edgecolor="cyan", facecolor="none")
        )
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def visualize_predictions_and_hard_cases(
    test_records: list[dict],
    all_annotations: list[dict],
    img_root: Path,
    m2f_preds_map: dict,
    detr_preds_map: dict,
    out_dir: Path,
    vis_threshold: float = 0.40,
    top_k: int = 3,
    clip_limit: float = 2.0,
    grid_size: int = 8,
    seed: int = 42,
    show: bool = False,
    m2f_vis_threshold: float | None = None,
    detr_vis_threshold: float | None = None,
) -> tuple[Path, Path]:
    """Temsili test orneklerini ve en yuksek sayim sapmali zorlu hata orneklerini cizer."""
    plt, patches = _get_pyplot(show)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    anns_by_img = group_annotations_by_image(all_annotations)

    m2f_th = vis_threshold if m2f_vis_threshold is None else float(m2f_vis_threshold)
    detr_th = vis_threshold if detr_vis_threshold is None else float(detr_vis_threshold)

    scored_records = []
    for rec in test_records:
        gt_count = len(anns_by_img.get(rec["id"], []))
        m2f_high = [p for p in m2f_preds_map.get(rec["id"], []) if p["score"] >= m2f_th]
        detr_high = [p for p in detr_preds_map.get(rec["id"], []) if p["score"] >= detr_th]
        discrepancy = abs(gt_count - len(m2f_high)) + abs(gt_count - len(detr_high))
        scored_records.append((discrepancy, gt_count, rec, m2f_high, detr_high))

    rep_subset = scored_records[: min(top_k, len(scored_records))]
    hard_subset = sorted(scored_records, key=lambda x: (-x[0], -x[1]))[: min(top_k, len(scored_records))]

    saved_paths = []
    specs = [
        (rep_subset, out_dir / "qualitative_comparison.png", "Temsili Test Ornekleri — Nitel Karsilastirma"),
        (hard_subset, out_dir / "hard_error_cases.png", "Zorlu Ornekler ve Hata Analizi (En Yuksek Sayim Sapmasi)"),
    ]
    for subset, out_path, fig_title in specs:
        n_rows = max(1, len(subset))
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4.2 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        for r_idx, (_, _, rec, m2f_high, detr_high) in enumerate(subset):
            img_rgb = apply_clahe_rgb(
                cv2.cvtColor(cv2.imread(str(Path(img_root) / rec["file_name"])), cv2.COLOR_BGR2RGB),
                clip_limit=clip_limit,
                grid_size=grid_size,
            )
            h, w = img_rgb.shape[:2]

            gt_items = []
            for ann in anns_by_img.get(rec["id"], []):
                m = ann_to_binary_mask(ann, h, w)
                bbox = mask_to_coco_bbox(m)
                if bbox is not None:
                    gt_items.append({"mask": m, "bbox": bbox})

            _draw_vis_panel(
                axes[r_idx, 0],
                patches,
                img_rgb,
                gt_items,
                f"CLAHE + GT ({len(gt_items)} dis) | ID:{rec['id']}",
                draw_masks=True,
                color_seed=seed,
            )
            _draw_vis_panel(
                axes[r_idx, 1],
                patches,
                img_rgb,
                m2f_high,
                f"Mask2Former Maske+Kutu ({len(m2f_high)} tahmin, skor>={m2f_th:.2f})",
                draw_masks=True,
                color_seed=seed + 1,
            )
            _draw_vis_panel(
                axes[r_idx, 2],
                patches,
                img_rgb,
                detr_high,
                f"Deformable DETR Kutu ({len(detr_high)} tahmin, skor>={detr_th:.2f})",
                draw_masks=False,
                color_seed=seed + 2,
            )

        plt.suptitle(fig_title, fontsize=14, y=1.01)
        plt.tight_layout()
        plt.savefig(out_path, dpi=180, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths[0], saved_paths[1]


def plot_v1_vs_v2_comparison(
    v1_csv: Path,
    v2_csv: Path,
    out_path: Path,
    show: bool = False,
) -> Path:
    """Baseline (v1) ve Optimize (v2) sonuclarini COCO metrikleri bazinda karsilastirir."""
    import pandas as pd

    plt, _ = _get_pyplot(show)
    df1 = pd.read_csv(v1_csv)
    df2 = pd.read_csv(v2_csv)

    tasks = [
        ("Mask2Former\n(Segm)", "Mask2Former", "segm"),
        ("Mask2Former\n(BBox)", "Mask2Former", "bbox"),
        ("Deformable DETR\n(BBox)", "Deformable DETR", "bbox"),
    ]
    metrics = ["AP (%)", "AP50 (%)", "AP75 (%)", "AR100 (%)"]

    def _pick(df: pd.DataFrame, model_kw: str, task_kw: str) -> pd.Series:
        sub = df[df["Model"].str.contains(model_kw, case=False) & df["Gorev"].str.contains(task_kw, case=False)]
        return sub.iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    x = np.arange(len(metrics))
    width = 0.35

    for ax, (title, m_kw, t_kw) in zip(axes, tasks):
        r1 = _pick(df1, m_kw, t_kw)
        r2 = _pick(df2, m_kw, t_kw)
        vals1 = [float(r1[m]) for m in metrics]
        vals2 = [float(r2[m]) for m in metrics]

        b1 = ax.bar(x - width / 2, vals1, width, label="Baseline (v1)", color="#7f8c8d", edgecolor="#34495e")
        b2 = ax.bar(x + width / 2, vals2, width, label="Optimize (v2)", color="#1f6feb", edgecolor="#0d3b66")

        for idx, (rect1, rect2) in enumerate(zip(b1, b2)):
            v1, v2 = vals1[idx], vals2[idx]
            diff = v2 - v1
            sign = "+" if diff >= 0 else ""
            ax.text(rect1.get_x() + rect1.get_width() / 2, v1 + 1.2, f"{v1:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(
                rect2.get_x() + rect2.get_width() / 2,
                v2 + 1.2,
                f"{v2:.1f}\n({sign}{diff:.1f})",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#0b5394" if diff >= 0 else "#990000",
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["AP", "AP50", "AP75", "AR100"], fontsize=9.5)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Skor (%)", fontsize=10.5)
    axes[0].legend(loc="upper right")
    plt.suptitle("Baseline (v1) vs. Optimize (v2) — COCO Performans Karsilastirmasi", fontsize=13.5, fontweight="bold", y=1.02)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path
