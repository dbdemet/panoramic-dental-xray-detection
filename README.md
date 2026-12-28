# Panoramik Diş Röntgenlerinde Diş Tespiti ve Segmentasyonu

Bu araştırma projesi, panoramik diş röntgenlerinde görünen dişleri otomatik bulmak için iki Transformer tabanlı modeli karşılaştırır:

- **Mask2Former (Swin-Base):** Dişleri piksel düzeyinde maskeler; dişlerin şeklini ve sınırını gösterir.
- **Deformable DETR (ResNet-50):** Dişleri dikdörtgen kutularla bulur; kutu tespiti için daha hızlı bir alternatiftir.

## Projenin amacı

Panoramik röntgende pek çok diş ve çene yapısı tek bir görüntüde üst üste görünür. Dişlerin yerini tek tek işaretlemek ve sınırlarını çizmek zaman alır. Bu çalışmanın amacı, önceden öğrenilmiş görüntü modellerini diş örneklerine uyarlayıp şu iki çıktıyı karşılaştırmaktır:

1. **Diş nerede?** Dikdörtgen kutu ile konum tespiti.
2. **Dişin şekli ne?** Piksel düzeyinde örnek segmentasyonu.

Model tüm dişleri tek bir **“diş” sınıfı** olarak tespit eder. Diş numarasını (1–32) veya çürük gibi bir hastalığı sınıflandırmaz. Bu bir araştırma prototipidir; klinik olarak doğrulanmış bir tanı aracı değildir.

## Deneyde ne yaptık?

| Aşama | Uygulama |
|---|---|
| Veri | `SRCantona/panoramic_x-ray_tooth` açık veri kümesi |
| Kalite kontrolü | Boş görüntüler ve geçersiz poligon etiketleri çıkarıldı |
| Kullanılan veri | 595 görüntü, 15.313 diş etiketi |
| Veri bölünmesi | 416 eğitim, 89 doğrulama, 90 test görüntüsü |
| Test kapsamı | 90 röntgen, 2.481 gerçek diş etiketi |
| Ön işleme | LAB parlaklık kanalında CLAHE kontrast iyileştirme |
| Girdi çözünürlüğü | 512 × 1024 piksel |
| Eğitim | 20 epoch; önceden öğrenilmiş ağırlıklardan ince ayar |
| Donanım | Kaggle Tesla T4 GPU |

Veri kümesinde doğrulanmış hasta kimlikleri kullanılmadığı için rapordaki bölme, dosya adlarından türetilen görüntü/grup anahtarlarına dayanır; hasta düzeyinde bağımsızlık garantisi olarak yorumlanmamalıdır.

## Görsel sonuçlar

İlk grafik, test kümesindeki modellerin COCO AP ve çıkarım süresi dengesini ve F1 sonuçlarını karşılaştırır. Deformable DETR kutu tespitinde **%66,19 COCO AP** ve görüntü başına **163 ms** ölçülmüştür. Mask2Former'ın maske çıktısı **%58,29 COCO AP** ve görüntü başına **334 ms** ölçülmüştür.

![Tesla T4 testinde model metrikleri: COCO AP, çıkarım süresi ve F1 karşılaştırması](docs/images/model-metrics-comparison.png)

İkinci görsel, temsili bir panoramik test röntgeninde Mask2Former'ın piksel maskesini ve Deformable DETR'nin kutu tahminlerini gösterir. Bu örnekte iki model de 0,40 güven eşiğinde 32 diş tahmini üretmiştir. Görsel tek bir örnektir; tüm test kümesindeki başarıyı tek başına temsil etmez.

![Temsili panoramik test görüntüsünde Mask2Former maskeleri ve Deformable DETR kutuları](docs/images/panoramic-tooth-model-predictions.jpg)

Örnek tahmin görseli, veri kümesinin test bölümündeki bir görüntüden üretilmiştir; çekim tarihi/cihaz yazıları görselden çıkarılmıştır. Veri kaynağı ve koşulları için [veri kümesi sayfasına](https://huggingface.co/datasets/SRCantona/panoramic_x-ray_tooth) bakın.

## Test sonuçları

| Model ve görev | COCO AP | AP50 (IoU 0,50) | AP75 (IoU 0,75) | AR100 |
|---|---:|---:|---:|---:|
| Mask2Former — maske | 58,29 | 96,43 | 69,52 | 63,34 |
| Mask2Former — maskeden türetilmiş kutu | 61,54 | 96,65 | 71,17 | 67,97 |
| **Deformable DETR — kutu** | **66,19** | **97,78** | **80,61** | **72,89** |

Sabit 0,40 güven eşiğinde ve IoU≥0,50 koşulunda Deformable DETR **2.366** gerçek dişi eşleştirmiş, **45** yanlış kutu üretmiş ve **115** dişi kaçırmıştır (Precision %98,13; Recall %95,36; F1 %96,73).

### AP50 ne demektir?

**AP50, “dişlerin yüzde kaçı bulundu?” demek değildir.** AP50, tahmin ile gerçek etiket arasında en az 0,50 IoU örtüşmesi arayarak, güven puanı değiştikçe oluşan Precision–Recall eğrisini özetler. “Kaç diş yakalandı?” sorusu için Recall ve TP/FP/FN sayıları daha doğrudan anlaşılır. AP75 daha sıkı, IoU=0,75 örtüşme koşulundaki AP değeridir. COCO AP, 0,50–0,95 arasındaki on örtüşme eşiğinin ortalamasıdır. Bu deney AP50 ve AP75 hesaplar; **AP70 hesaplanmamıştır**.

Grafikteki F1@IoU50 ve F1@IoU75, bu deney değerlendirmesinde en iyi F1 değerini veren güven eşiğinde hesaplanmıştır. Eşik test kümesinde arandığından, bu F1 değerleri bağımsız testte sabitlenmiş dağıtım eşiği performansı değildir. Ayrıntılı metrik açıklaması ve yorum sınırları için [araştırma raporunu](PROJE_RAPORU.md) okuyun.

## Sonuçları nasıl yorumlamalı?

- **Diş konumu/kutu tespiti gerekiyorsa:** Bu deneyde Deformable DETR daha yüksek kutu COCO AP'si ve daha kısa model çıkarım süresi elde etti.
- **Dişin piksel düzeyinde sınırı gerekiyorsa:** Mask2Former maske üretir; DETR'nin dikdörtgen kutusu aynı tür çıktı değildir.
- **Diş numarası veya hastalık sınıflandırması gerekiyorsa:** Bu projedeki tek sınıflı model bu görevleri yapmaz; farklı etiketlerle ayrı deney gerekir.

Bu sonuçlar tek veri kümesi ve tek bölünmeye aittir; başka cihazlara, kliniklere veya hasta gruplarına genellenebilirliği göstermez. Çıkarım süresi, Kaggle Tesla T4 üzerindeki model değerlendirme ölçümüdür; uçtan uca klinik iş akışı süresi değildir.

## Depo yapısı

```text
.
├── kaggle_dental_gpu_training.ipynb  # Bağımsız Kaggle eğitim notebook'u
├── run_experiment.py                 # Yerel/GPU eğitim ve değerlendirme CLI
├── compute_f1_scores.py              # TP/FP/FN, precision, recall ve F1 analizi
├── requirements.txt
├── PROJE_RAPORU.md                   # Literatür, yöntem, sonuç ve kaynakça içeren rapor
├── docs/images/                      # README'de kullanılan iki sonuç görseli
├── src/                              # Veri hazırlama, eğitim ve değerlendirme modülleri
└── tests/test_pipeline.py            # Pipeline testleri
```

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

Veri kümesi ve önceden eğitilmiş ağırlıklar üçüncü taraf kaynaklardır; kullanmadan önce kendi kullanım koşullarını kontrol edin. Depoda ham veri kümesi ve model checkpoint'leri bulunmaz.
