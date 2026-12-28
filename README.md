# Panoramik Diş Röntgenlerinde Diş Tespiti ve Segmentasyonu

Bu proje, panoramik diş röntgenlerinde tek sınıflı diş bulma görevinde **Mask2Former (Swin-Base)** ile **Deformable DETR (ResNet-50)** modellerini karşılaştırır. Mask2Former her diş için piksel düzeyinde maske, Deformable DETR ise dikdörtgen kutu üretir.

> **Araştırma prototipidir; klinik olarak doğrulanmış bir tanı aracı değildir.** Sonuçlar tek bir açık veri kaynağı ve tek bir eğitim/doğrulama/test bölünmesine aittir.

## Sonuçların özeti

Deneyde kalite kontrolünden geçmiş 595 görüntü ve 15.313 diş etiketi kullanılmıştır. Bölünme: 416 eğitim, 89 doğrulama ve 90 test görüntüsü; test kümesinde 2.481 diş etiketi vardır.

| Model ve görev | COCO AP | AP50 (IoU 0,50) | AP75 (IoU 0,75) | AR100 |
|---|---:|---:|---:|---:|
| Mask2Former — maske | 58,29 | 96,43 | 69,52 | 63,34 |
| Mask2Former — maskeden türetilmiş kutu | 61,54 | 96,65 | 71,17 | 67,97 |
| **Deformable DETR — kutu** | **66,19** | **97,78** | **80,61** | **72,89** |

**AP50, “dişlerin yüzde kaçı bulundu?” demek değildir.** AP50, gerçek etiketle en az %50 IoU örtüşme şartında Precision–Recall eğrisini özetleyen puandır. Bulunan/kaçırılan diş sayısı için Recall ve TP/FP/FN sayılarına bakılmalıdır. Sabit confidence eşiği 0,40'ta Deformable DETR 2.366 dişi eşleştirmiş, 45 yanlış kutu üretmiş ve 115 dişi kaçırmıştır (Precision %98,13; Recall %95,36; F1 %96,73). Deney AP50 ve AP75 hesaplar; AP70 hesaplanmamıştır.

Literatür taraması, yöntem, metriklerin sade anlatımı, ayrıntılı sonuçlar, sınırlılıklar ve kaynakça için [Türkçe araştırma raporunu](PROJE_RAPORU.md) inceleyin.

## Depo yapısı

```text
.
├── kaggle_dental_gpu_training.ipynb  # Bağımsız Kaggle eğitim notebook'u
├── run_experiment.py                 # Yerel/GPU eğitim ve değerlendirme CLI
├── compute_f1_scores.py              # TP/FP/FN, precision, recall ve F1 analizi
├── requirements.txt
├── PROJE_RAPORU.md                   # Ayrıntılı araştırma makalesi biçiminde rapor
├── src/
│   ├── config.py
│   ├── data_converter.py
│   ├── datasets.py
│   ├── evaluator.py
│   ├── preprocessing.py
│   ├── trainer.py
│   └── visualizer.py
└── tests/
    └── test_pipeline.py
```

Veri setleri, checkpoint'ler, önbellekler ve üretilmiş/sunum çıktıları depoya dahil edilmez. Deneyi çalıştırmak için veri ve model ağırlıklarını özgün kaynaklarından edinmeniz gerekir.

## Kaggle üzerinde çalıştırma

1. `kaggle_dental_gpu_training.ipynb` dosyasını Kaggle'a aktarın.
2. GPU hızlandırıcı seçin. Raporlanan tam deney tek bir Tesla T4 üzerinde çalıştırılmıştır.
3. Notebook hücrelerini sırayla çalıştırın. Notebook açık veri setini indirip hazırlar.

## Yerel ortamda çalıştırma

Bağımlılıkları yükleyin:

```bash
python -m pip install -r requirements.txt
```

CUDA destekli GPU'da tek sınıflı tam deneyi çalıştırın:

```bash
python run_experiment.py --data-source huggingface --single-class \
  --epochs 20 --batch-size 2 --grad-accum 2 \
  --lr 1.5e-4 --backbone-lr 2e-5 --warmup-ratio 0.15 \
  --clahe-clip-limit 1.5 --img-height 512 --img-width 1024 \
  --apply-postproc --nms-iou 0.65
```

Hızlı bir boru hattı kontrolü için `--max-images 12 --epochs 1` kullanın. Tam eğitim için CUDA GPU önerilir; CPU çalıştırmaları küçük denemeler içindir.

## Testler

```bash
python -m unittest discover -s tests -v
```

## Veri, ağırlıklar ve atıf

- Veri seti: [`SRCantona/panoramic_x-ray_tooth`](https://huggingface.co/datasets/SRCantona/panoramic_x-ray_tooth)
- Mask2Former başlangıç ağırlıkları: [`facebook/mask2former-swin-base-coco-instance`](https://huggingface.co/facebook/mask2former-swin-base-coco-instance)
- Deformable DETR başlangıç ağırlıkları: [`SenseTime/deformable-detr`](https://huggingface.co/SenseTime/deformable-detr)
- Ayrıntılı kaynakça ve ölçüt tanımları: [PROJE_RAPORU.md](PROJE_RAPORU.md)

Veri seti ve önceden eğitilmiş ağırlıklar üçüncü taraf kaynaklardır; kullanmadan önce kendi kullanım koşullarını kontrol edin. Bu depo röntgen görüntülerini veya model checkpoint'lerini yeniden dağıtmaz.
