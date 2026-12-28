# Panoramik Diş Röntgenlerinde Otomatik Diş Bulma ve Sınır Çizme

## Mask2Former ve Deformable DETR'nin Karşılaştırılması

**Makale türü:** Deneysel araştırma raporu  
**Konu:** Panoramik dental radyografilerde tek sınıflı diş tespiti ve örnek segmentasyonu  
**Veri:** `SRCantona/panoramic_x-ray_tooth`  
**Deney donanımı:** Kaggle Tesla T4 GPU

## Özet

**Amaç:** Panoramik dental radyografilerde her dişin konumunu bulma ve sınırını çizme görevleri için Mask2Former ile Deformable DETR modellerinin sonuçlarını karşılaştırmak.

**Yöntem:** Kalite kontrolü sonrasında 595 görüntü ve 15.313 diş etiketi kullanılmış; veri 416 eğitim, 89 doğrulama ve 90 test görüntüsüne ayrılmıştır. Tek sınıflı (“diş”) modeller 512 × 1024 çözünürlükte 20 epoch eğitilmiş ve COCO AP ölçütleriyle değerlendirilmiştir.

**Bulgular:** Deformable DETR'nin kutu çıktısı COCO AP=%66,19, AP50=%97,78 ve AP75=%80,61; Mask2Former'ın maske çıktısı ise sırasıyla %58,29, %96,43 ve %69,52 üretmiştir. Confidence ≥0,40 ve IoU≥0,50 koşulunda Deformable DETR 2.366 doğru eşleşme (TP), 45 yanlış alarm (FP) ve 115 kaçırılan diş (FN) vermiştir; F1 %96,73'tür.

**Sonuç:** Bu veri bölünmesi ve deney ayarlarında Deformable DETR kutu tespitinde daha yüksek COCO AP ve daha kısa çıkarım süresi göstermiştir; Mask2Former ise piksel düzeyinde diş maskesi üretir. Modellerin çıktıları farklı olduğundan seçim kullanım amacına göre yapılmalıdır. Deney, klinik kullanımı ya da farklı merkezlere genellenebilirliği doğrulamaz.

**Önemli ölçüt açıklaması:** AP50, “dişlerin yüzde 97,78'i bulundu” demek değildir. Bu, IoU=0,50 eşleşme koşulundaki Precision–Recall eğrisi puanıdır. Gerçek dişlerden kaçının bulunduğunu Recall ve TP/FN sayıları daha doğrudan anlatır. Bu deneyde AP50 ve AP75 hesaplanmıştır; AP70 hesaplanmamıştır.

**Anahtar kelimeler:** Panoramik röntgen, diş tespiti, örnek segmentasyonu, Mask2Former, Deformable DETR, IoU, COCO AP.

## 1. Giriş

Bir bilgisayara “bu resimde diş var mı?” diye sormakla, “her dişi ayrı ayrı bul, yerini belirt ve çevresini çiz” demek aynı problem değildir. Bu proje ikinci problemi inceler:

1. **Nesne tespiti:** Dişin bulunduğu dikdörtgen bölgeyi işaretlemek.
2. **Örnek segmentasyonu:** Her bir dişin gerçek şeklini piksel düzeyinde ayrı bir maske olarak çizmek.

Bu ayrım neden önemlidir? Bir diş sayımında kutu yeterli olabilir. Kök-kron biçimini incelemek veya bir dişin komşusundan nerede ayrıldığını görmek içinse maske daha fazla ayrıntı sağlar. Buna karşılık maskeyi doğru çizmek, yalnızca kutu çizmeye göre daha zor ve daha maliyetlidir.

Panoramik görüntülerde dişler dar, uzun ve birbirine yakındır. Bazı kökler üst üste görünür; metal dolgular görüntüde parlak lekeler oluşturabilir. Bu nedenle sadece tek bir küçük parçaya bakan yöntemler komşu dişleri karıştırabilir. Transformer modellerinin dikkat mekanizması, görüntünün farklı bölgelerindeki bilgiyi birlikte kullanır. Bu çalışmada bir maske modeli ile bir kutu modeli aynı veri bölünmesi ve ön işleme koşullarında incelenmiştir.

### Çalışmanın soruları

- İki model, görülmemiş test röntgenlerinde dişleri ne ölçüde bulabiliyor?
- Dişin sınırını daha sıkı çizmeyi isteyen ölçütlerde başarı nasıl değişiyor?
- Bir uygulama kutu mu, piksel maskesi mi istiyorsa hangi model daha uygun?
- AP50 ve AP75 sonuçları, TP/FP/FN, Precision, Recall ve F1 ile nasıl birlikte okunmalı?

## 2. Literatür Taraması

### 2.1 Diş röntgenlerinde otomatik analiz

Panoramik radyografilerde diş bulma ve segmentasyon, tıbbi görüntü analizinde uzun süredir çalışılan konulardandır. Yöntemler evrişimsel sinir ağlarından (CNN) başlayıp nesne buluculara ve segmentasyon modellerine uzanır. Bonfanti-Gris ve arkadaşlarının sistematik derleme ve meta-analizi, bu alandaki yayınlarda çok sayıda farklı model, veri ve ölçüt kullanıldığını bildirir. Bu çeşitlilik, iki makaledeki yüzdeleri doğrudan karşılaştırmanın neden sakıncalı olduğunu gösterir: aynı adı taşıyan bir ölçüt bile veri, etiket, görev ve değerlendirme protokolü değişince farklı anlam taşıyabilir [1].

Budagam ve arkadaşları panoramik röntgenlerde diş sınıflandırması ve örnek segmentasyonu için YOLOv8 ile U-Net bileşenlerini birleştiren BB-UNet yaklaşımını önermiştir. Çalışma 425 görüntü üzerinde kutu ve poligon etiketleri kullanır [2]. Bu çalışma ile burada raporlanan deneyin veri kümeleri ve kurulumları aynı değildir; dolayısıyla sonuç puanları bir “kim daha iyi?” sıralaması olarak okunmamalıdır. İlgili çalışma, diş numarası tanıma ile dişin yerini/şeklini bulmanın birlikte ele alınabildiğine örnek oluşturur.

### 2.2 Karşılaştırılan model aileleri

**DETR**, nesne tespitini Transformer ile uçtan uca kuran bir yaklaşımdır. Nesneler, modelin ürettiği tahmin yuvaları ile eşleştirilir [3]. İlk DETR'nin eğitimde yavaş yakınsama ve küçük nesnelerde zorlanma gibi sınırlamaları üzerine **Deformable DETR**, görüntü özelliklerinin tamamına bakmak yerine öğrenilen referans noktalarının çevresindeki az sayıda örnekleme noktasına odaklanır [4]. Bu yaklaşım, küçük nesne ve eğitim verimliliği açısından önemlidir.

**Mask2Former**, görüntü segmentasyonu için maskeli dikkat mekanizması kullanır: modelin ilgili nesne için tahmin ettiği maske, sonraki dikkat adımlarının nerelere yoğunlaşacağını sınırlar [5]. Bu mimari örnek, anlamsal ve panoptik segmentasyon gibi farklı görevlerde kullanılabilir. Bu projede Mask2Former her diş için piksel maskesi üretmiş; maskeden türetilen kutular ayrıca kutu tespitiyle kıyaslanmıştır.

### 2.3 Değerlendirme standardı

COCO değerlendirmesi, tahmin kutusu veya maskesi ile gerçek etiket arasındaki **IoU** örtüşmesini kullanır. COCO'nun temel AP ölçütü IoU eşiklerini 0,50'den 0,95'e 0,05 adımlarla tarar; ayrıca IoU=0,50 ve IoU=0,75 için ayrı AP değerleri raporlar [6]. Böylece yalnızca “nesne kabaca bulundu mu?” değil, “sınırı ne kadar iyi yerleştirildi?” sorusu da ölçülür.

## 3. Gereç ve Yöntem

### 3.1 Veri kaynağı ve kalite kontrolü

`SRCantona/panoramic_x-ray_tooth` veri setinin ham arşivinde 598 görüntü ve 15.318 nesne kaydı bulunuyordu. Ön işlemede etiketi olmayan 3 görüntü ve alanı sıfır/geçersiz olan 5 poligon çıkarıldı. Son veri kümesi **595 görüntü ve 15.313 geçerli diş etiketi** oldu. Veri kaynağının açıklamasında panoramik röntgenler, diş sınırlarına ait poligonlar ve etiket dosyaları yer alır [7].

Bu deney bütün dişleri **tek “diş” sınıfı** olarak ele alır. Yani model “bu 11 numaralı diştir” demez; her bir diş nesnesinin yerini veya maskesini bulmaya çalışır. Sonuçlar diş numarası sınıflandırması ya da hastalık teşhisi olarak yorumlanmamalıdır.

### 3.2 Veri bölünmesi ve olası sızıntı

Rasgelelik tohumu 42 olarak sabitlenmiştir. Veri, dosya adlarından oluşturulan görüntü/grup anahtarları kullanılarak eğitim (%70), doğrulama (%15) ve test (%15) kümelerine ayrılmıştır:

| Küme | Görüntü | Amaç |
|---|---:|---|
| Eğitim | 416 | Model ağırlıklarını öğrenmek |
| Doğrulama | 89 | Eğitim sırasında performansı izlemek |
| Test | 90 | Son performansı ölçmek |
| **Toplam** | **595** | Tüm bölünmelerde 15.313 diş etiketi |

Test kümesinde ayrıca **2.481 gerçek diş etiketi** bulunur.

Kodda grupları ayıran bir mekanizma vardır; ancak veri setinde güvenilir hasta kimlikleriyle doğrulanmış bir alan bulunmadığından bu bölünmeye kesin bir “hasta bazlı bağımsızlık” garantisi verilemez. Rapor bu nedenle yöntemi **dosya adlarından türetilen grup bazlı bölünme** olarak adlandırır. Gelecek doğrulamada gerçek hasta kimlikleri veya bağımsız dış merkez verisi kullanılmalıdır.

### 3.3 Ön işleme

Gri tonlu röntgenin yerel kontrastını iyileştirmek için görüntü LAB renk uzayına çevrilmiş, yalnızca parlaklık kanalına **CLAHE** uygulanmıştır (clip limit=1,5; karo ızgarası=8×8). CLAHE, farklı küçük bölgelerin kontrastını ayrı ayrı iyileştirir; clip limit aşırı parlamayı sınırlar [8]. Görüntüler 512×1024 boyutuna ölçeklenmiştir. Eğitimde yatay çevirme, anatomik diş numaralarının anlamını bozabileceğinden çok sınıflı senaryoda kapalı tutulmuştur.

Değerlendirme için alan/sınır filtreleri ve sınıftan bağımsız NMS (IoU=0,65) uygulanmıştır. **NMS**, aynı dişe ait çok benzer birden fazla kutudan daha yüksek skorlu olanı tutmaya çalışır. Bu son işlem sonuçları etkileyebileceği için metrikler, bu ayarlarla elde edilen model çıktıları için geçerlidir.

Eğitim görüntülerinde tek sınıflı deney için yatay çevirme (%50 olasılıkla), küçük ölçekleme (0,95–1,05), döndürme (−5° ile +5°), öteleme (her eksende en çok görüntünün %3'ü) ve parlaklık/kontrast değişimi kullanılmıştır. Bu dönüşümler modelin röntgen görünümündeki küçük farklılıklara dayanıklı olmasını hedefler; doğrulama ve test görüntülerine eğitim artırmaları uygulanmaz.

### 3.4 Modeller ve eğitim düzeni

| Özellik | Mask2Former | Deformable DETR |
|---|---|---|
| Omurga | Swin-Base | ResNet-50 |
| Çıktı | Her diş için piksel maskesi; maskeden kutu türetilebilir | Her diş için dikdörtgen kutu |
| Başlatma ağırlıkları | `facebook/mask2former-swin-base-coco-instance` | `SenseTime/deformable-detr` |
| Giriş | 512×1024 | 512×1024 |

Her iki model önceden öğrenilmiş ağırlıklardan başlatılmıştır. Eğitim 20 epoch, batch size=2, gradient accumulation=2 ve seed=42 ayarlarıyla yürütülmüştür. Başlık öğrenme oranı 1,5×10⁻⁴; omurga öğrenme oranı 2×10⁻⁵; ağırlık azalımı 1×10⁻⁴ ve öğrenme oranı ısınma oranı 0,15'tir. AdamW iyileştiricisi ve ısınma sonrasında cosine öğrenme oranı çizelgesi kullanılmıştır. Her epoch sonunda doğrulama kaybı izlenmiş ve en düşük doğrulama kaybına sahip checkpoint seçilmiştir.

Mask2Former'ın piksel maskesi sonucu **maske metrikleriyle** değerlendirilmiş; aynı maskeden ayrıca bir kutu türetilerek kutu metrikleri de hesaplanmıştır. Deformable DETR doğrudan kutu üretir. Böylece iki modelin kutu çıktıları karşılaştırılabilir; ancak maske sonucu ile DETR kutu sonucu aynı görev değildir ve tek bir sıralamada birleştirilmemelidir.

### 3.5 Metrikler: ilk kez duyanlar için

#### IoU: iki şeklin ne kadar örtüştüğü

Modelin çizdiği şekil ile gerçek etiket üst üste getirilir:

**IoU = ortak kaplanan alan / iki şeklin birleşik alanı**

Hiç örtüşme yoksa IoU=0; şekiller tamamen üst üste geliyorsa IoU=1 olur. Örneğin IoU=0,50, tahmin ile gerçek şeklin kesişiminin birleşim alanına oranının %50 olduğu anlamına gelir. Bu, “dişin yüzde 50'si bulundu” ifadesiyle aynı şey değildir.

**Basit kutu örneği:** Gerçek kutu 40×100 piksel olsun. Model aynı boyutta, yatayda 10 piksel kaymış bir kutu çizsin. Kesişim 30×100=3.000 piksel, birleşim 5.000 pikseldir; IoU=3.000/5.000=0,60 olur. Bu eşleşme IoU=0,50 koşulunu geçer, IoU=0,75 koşulunu geçmez.

#### Confidence: model tahminine ne kadar güveniyor?

Her tahmine bir güven puanı verilir. Düşük puanlı tahminleri yok sayarsak genellikle yanlış alarm azalır, ama bazı gerçek dişler de kaçabilir. Güven eşiği bu dengeyi değiştirir.

#### TP, FP ve FN

- **TP (doğru eşleşme):** Bir tahmin, bir gerçek dişle belirlenen IoU eşiğini geçerek eşleşir.
- **FP (yanlış alarm):** Tahminin eşleştiği gerçek diş yoktur.
- **FN (kaçırılan diş):** Gerçek diş için eşleşen tahmin bulunamamıştır.

#### Precision, Recall ve F1

- **Precision = TP / (TP + FP):** Model “diş buldum” dediğinde ne sıklıkta haklı?
- **Recall = TP / (TP + FN):** Gerçek dişlerin ne kadarını bulabildi?
- **F1 = Precision ve Recall'un harmonik ortalaması:** İki değeri birlikte özetler.

Bu metriklerde bir tahminin TP sayılması için IoU eşiği ve güven eşiği gerekir. Buradaki F1 için IoU=0,50 veya 0,75 olarak sabitlenir; güven eşiği ya sabit 0,40 seçilir ya da test sonuçları üzerinde F1'i en yüksek yapan değer aranır. İkinci yöntem test kümesine göre eşik ayarı yaptığı için iyimser olabilir; bu nedenle sabit 0,40 sonuçları ayrıca verilmiştir.

#### AP50 ve AP75: “bulma yüzdesi” değil, sıralama puanı

AP (Average Precision), tahminler yüksek confidence'tan düşüğe sıralandığında Precision–Recall (Kesinlik–Yakalama) eğrisinin altındaki alanı özetler. COCO bu puanı sabit bir IoU eşiğinde hesaplar:

| Metrik | Bir tahmin ne zaman eşleşebilir? | Kolay anlatım |
|---|---|---|
| **AP50** | IoU ≥ 0,50 | Daha esnek sınır koşulunda Precision–Recall eğrisi puanı |
| **AP75** | IoU ≥ 0,75 | Daha sıkı sınır koşulunda Precision–Recall eğrisi puanı |
| **COCO AP** | IoU 0,50; 0,55; …; 0,95 | On farklı örtüşme eşiğindeki AP değerlerinin ortalaması |

Bir “not defteri” benzetmesiyle: IoU eşiği sınavın zorluğunu, AP ise modelin güven puanları değiştikçe kesinlik ve yakalama dengesinin genel puanını anlatır. **AP50, testte bulunan dişlerin yüzdesi değildir.** “Kaç gerçek diş yakalandı?” sorusuna Recall ve TP/FN sayıları cevap verir. COCO AP, COCOeval'in standart 101 recall noktalı eğri hesaplamasını kullanır [6].

> **Bu projedeki adlandırma:** Sonuç dosyalarında AP50 ve AP75 vardır; **AP70 diye ölçülmüş bir değer yoktur.** Kullanıcı arayüzünde daha yalın adlandırma tercih edilecekse “daha esnek sınır puanı (IoU≥0,50)” ve “daha sıkı sınır puanı (IoU≥0,75)” yazılabilir; teknik adları tabloda korumak yeniden üretilebilirliği sağlar.

### 3.6 Değerlendirme ve zaman ölçümü

COCOeval varsayılan eşikleri ile test verisinde kutu ve maske metrikleri hesaplanmıştır. Güven puanı 0,05 altındaki tahminler modele ait metrik girdisine alınmamıştır. F1 için tahminler tek tek gerçeklerle eşleştirilip TP/FP/FN sayılmıştır. Testte F1'i en yüksek yapan confidence eşiği ayrıca aranmış; bu değer modelin test kümesi dışında genellenmiş optimum eşiği değildir.

Çıkarım gecikmesi GPU ısındırma tekrarları ve senkronizasyon ile ölçülmüştür. Süreye model ileri geçişi ve model sonrası çözümleme dahildir; dosya okuma ve CLAHE dahil uçtan uca kullanıcı süresi değildir. Bu nedenle hızlar yalnızca bu donanım ve ölçüm protokolüne ait karşılaştırmalı değerlerdir.

## 4. Bulgular

### 4.1 COCO AP sonuçları

| Model ve görev | COCO AP | AP50 (IoU≥0,50) | AP75 (IoU≥0,75) | AR100 |
|---|---:|---:|---:|---:|
| Mask2Former — maske | 58,29 | 96,43 | 69,52 | 63,34 |
| Mask2Former — maskeden türetilmiş kutu | 61,54 | 96,65 | 71,17 | 67,97 |
| **Deformable DETR — kutu** | **66,19** | **97,78** | **80,61** | **72,89** |

Yüzdeler COCOeval puanlarının yüzde biçimidir. Bu tabloda AP50'nin 97,78 olması “2.481 dişin %97,78'i bulundu” anlamına gelmez. Bu model için sabit güven eşiğindeki bulunma oranını görmek üzere aşağıdaki Recall/TP/FN değerlerine bakılmalıdır.

![Üç model çıktısının COCO AP ve çıkarım süresinin karşılaştırması; ayrıca F1 puanları](docs/images/model-metrics-comparison.png)

**Şekil 1.** Tesla T4 üzerindeki deneyde ölçülen COCO AP, çıkarım süresi ve F1 sonuçlarının görsel özeti. F1 için test kümesinde en iyi değeri veren confidence eşiği aranmıştır; bu nedenle bu F1 değerleri bağımsız bir dağıtım eşiği performansı olarak yorumlanmamalıdır.

### 4.2 Sabit güven eşiğinde: gerçek sayım ve hata türleri

Aşağıdaki tablo **confidence ≥0,40** ve ilgili görevde **IoU≥0,50** ile hesaplanmıştır. Her satırın “gerçek diş sayısı” 2.481'dir.

| Model ve görev | TP (doğru eşleşen) | FP (fazladan) | FN (kaçan) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Mask2Former — maske | 2.384 | 106 | 97 | %95,74 | %96,09 | %95,92 |
| Mask2Former — kutu | 2.406 | 84 | 75 | %96,63 | %96,98 | %96,80 |
| **Deformable DETR — kutu** | **2.366** | **45** | **115** | **%98,13** | **%95,36** | **%96,73** |

Örnek: Deformable DETR bu eşikte 2.481 gerçek dişin 2.366'sını doğru eşleştirmiş, 115'ini kaçırmış ve 45 fazladan kutu üretmiştir. Bu yüzden Recall %95,36'dır. “Kaç diş bulundu?” sorusunun anlaşılır cevabı budur; AP50 bunun yerine geçmez.

![Tek bir panoramik test röntgeninde Mask2Former maske ve Deformable DETR kutu tahminleri](docs/images/panoramic-tooth-model-predictions.jpg)

**Şekil 2.** Aynı test görüntüsünde iki modelin örnek çıktısı: Mask2Former renkli piksel maskeleri, Deformable DETR ise dikdörtgen kutular üretir. Bu tek görüntü, tüm test kümesindeki başarıyı temsil etmez; nicel değerlendirme için tablolar esas alınmalıdır.

### 4.3 Sınır sıkılaştığında ne değişiyor?

IoU koşulunu 0,50'den 0,75'e çıkarmak, “diş yaklaşık olarak bulundu mu?” koşulundan “çizilen sınır daha iyi oturdu mu?” koşuluna geçiştir. Confidence eşiği testte en iyi F1'i verecek şekilde ayrı ayrı arandığında:

| Model ve görev | En iyi F1, IoU=0,50 | En iyi F1, IoU=0,75 |
|---|---:|---:|
| Mask2Former — maske | %96,30 | %77,73 |
| Mask2Former — kutu | %96,95 | %79,28 |
| **Deformable DETR — kutu** | **%97,18** | **%86,26** |

Bu F1 değerleri AP75 değildir. F1, belirli bir confidence eşiğinde TP/FP/FN sayımından çıkar; AP75 ise confidence sıralamasındaki Precision–Recall eğrisini özetler ve her eşleşme için IoU≥0,75 ister. İki ölçüt aynı IoU katılığını kullanabilir ama aynı şeyi ölçmez.

**Görsel anlatım önerisi:** Sonuç sunumunda AP adlarını tek başına bırakmak yerine şu sırayı kullanın:

1. **Bulunan/kaçan/fazladan nesne:** `TP / FN / FP` — günlük dilde en doğrudan yorum.
2. **Recall ve Precision:** kaçırma ile yanlış alarm dengesini gösterir.
3. **F1@IoU50 ve F1@IoU75:** confidence eşiği sabit veya açıkça belirtilmiş olmalı.
4. **AP50 / AP75 / COCO AP:** benchmark karşılaştırması için, açıklama metni ve IoU koşuluyla birlikte.

### 4.4 Hız ve eğitim

| Model | Ortalama model çıkarımı | Yaklaşık hız | Eğitim süresi |
|---|---:|---:|---:|
| Mask2Former | 333,61 ms/görüntü | 3,00 görüntü/sn | yaklaşık 130 dk |
| Deformable DETR | 163,43 ms/görüntü | 6,12 görüntü/sn | yaklaşık 70 dk |

Bu ölçüm uçtan uca röntgen işleme süresi değildir ve başka GPU/CPU'larda aynı sonucu garanti etmez. Kullanılan test ortamında Deformable DETR, kutu görevi için daha kısa model çıkarım süresi göstermiştir.

### 4.5 Pilot deneyler nasıl okunmalı?

Önceki CPU pilotları 24 görüntü ve yalnızca 54 test dişi, daha küçük giriş çözünürlükleri ve Mask2Former için farklı omurga içeriyordu. Tam GPU deneyi 595 görüntü, 2.481 test dişi, 512×1024 ve Swin-Base kullandı. Bu yüzden pilot ile tam deney arasındaki puan farkı yalnızca “daha iyi eğitim” etkisi değildir; veri miktarı, model omurgası, çözünürlük ve deney kurulumu birlikte değişmiştir. Pilot sonuçları keşif amaçlıdır; bağımsız, kontrollü model karşılaştırması gibi sunulmamalıdır.

## 5. Tartışma

Bu veri bölünmesi ve kurulumda, kutu tespiti için Deformable DETR daha yüksek COCO AP, AP75 ve daha kısa model çıkarım süresi elde etmiştir. Aynı zamanda Mask2Former'ın F1 değeri ve piksel maskesi üretme kabiliyeti, sınır şeklinin gerektiği uygulamalarda önemlidir. Bu nedenle tek bir “en iyi model” yerine kullanım amacına göre seçim yapılmalıdır:

- **Diş yeri ve sayımı, dikdörtgen kutu yeterliyse:** Bu deneyde Deformable DETR uygun adaydır.
- **Dişin piksel düzeyinde biçimi gerekiyorsa:** Mask2Former bu çıktı türünü sağlar; DETR'nin kutusu onun yerine geçmez.
- **Diş numarası veya hastalık tespiti gerekiyorsa:** Bu deney tek sınıflıdır; ek veri, etiket ve ayrı değerlendirme gerekir.

AP50'nin yüksek, COCO AP'nin daha düşük olması çelişki değildir. AP50 yalnızca IoU=0,50 koşulunu ölçerken COCO AP on eşiğin ortalamasıdır; daha sıkı eşiklerde sınır hataları puanı düşürebilir. Bununla birlikte farkın nedenini yalnızca “dişler küçük olduğu için” veya “uzman etiketleri hatalı olduğu için” açıklamak doğru olmaz. Bu çalışmada per-threshold AP eğrileri, etiketleyiciler arası uyum ve hata nedenleri sistematik olarak ölçülmemiştir.

## 6. Sınırlılıklar ve Güvenli Yorum

1. **Tek veri kaynağı:** Sonuçlar farklı hastanelere, cihazlara veya nüfuslara genellenemez.
2. **Hasta kimliği doğrulanmış değil:** Bölme dosya adlarından çıkarılan gruplara dayanır; gerçek hasta kimlikleriyle bağımsızlık doğrulanmamıştır.
3. **Tek sınıf:** Diş numaraları (1–32) ve hastalık sınıfları tahmin edilmemiştir.
4. **Eşik seçimi:** En iyi F1 confidence eşiği test kümesinde arandığından iyimser yanlılık riski vardır. Dağıtıma uygun eşik doğrulama kümesinde belirlenip testte bir kez raporlanmalıdır.
5. **Tek rastgele tohum ve tek eğitim:** Güven aralıkları, tekrarlı eğitimler ve istatistiksel anlamlılık analizi yoktur.
6. **Model farkları:** Omurga, parametre sayısı ve çıktı türü aynı değildir; iki mimari saf bir tek-değişkenli deneyle kıyaslanmamıştır.
7. **Klinik doğrulama yok:** Bu araştırma prototipidir; tanı veya tedavi kararında kullanılmamalıdır.
8. **Hız ölçümü sınırlı:** Röntgen okuma, CLAHE ve ön/son işlemenin tamamı ölçüme dahil değildir.

## 7. Sonuç

Bu proje, 595 panoramik diş röntgeni üzerinde iki farklı Transformer yaklaşımını karşılaştıran ve çalıştırılabilir eğitim/değerlendirme kodu sağlayan bir prototip sunmuştur. Deformable DETR kutu çıktısında COCO AP=%66,19 ve AP75=%80,61; Mask2Former maske çıktısında COCO AP=%58,29 ve AP75=%69,52 elde edilmiştir. Sabit 0,40 confidence eşiğindeki sayımlar, modelin gerçek dişlerden kaçını bulduğunu ve kaçını kaçırdığını AP50'den daha doğrudan açıklar.

En önemli iletişim düzeltmesi şudur: **AP50 bir “bulunan diş yüzdesi” değildir.** AP50 ve AP75, farklı IoU koşullarında hesaplanan Precision–Recall eğrisi alanlarıdır; Recall ise yakalanan gerçek nesnelerin oranıdır. AP sonuçları teknik benchmark özeti olarak saklanmalı; TP/FP/FN, Precision, Recall ve F1 ile birlikte açıklanmalıdır.

Gelecek çalışmada gerçek hasta kimlikleriyle grup bazlı bölme, en az üç farklı seed ile tekrarlı eğitim, confidence eşiğinin yalnızca doğrulama kümesinde seçilmesi, bağımsız kurumdan dış test ve diş numarası sınıflandırması önerilir. Klinik kullanımdan önce radyoloji uzmanlarıyla hata analizi ve prospektif doğrulama gerekir.

## Veri ve kod kullanılabilirliği

Deney kodu, Kaggle notebook'u, yapılandırma ve yeniden üretim notları GitHub deposunda yayımlanmıştır [9]. Veri seti ve önceden eğitilmiş model ağırlıkları üçüncü taraf kaynaklardan gelir; bu depo bunları kopyalamaz. Çalıştırmak için gerekli veri ve checkpoint'ler README'deki yönergelere göre ilgili kaynaklardan edinilmelidir.

## Kaynakça

1. Bonfanti-Gris, M., Herrera, A., Salido Rodríguez-Manzaneque, M. P., Martínez-Rus, F., & Pradíes, G. (2025). *Deep learning for tooth detection and segmentation in panoramic radiographs: a systematic review and meta-analysis.* BMC Oral Health. https://doi.org/10.1186/s12903-025-06349-9
2. Budagam, D., Kumar, A., Ghosh, S., Shrivastav, A., Imanbayev, A. Z., Akhmetov, I. R., Kaplun, D., Antonov, S., Rychenkov, A., Cyganov, G., & Sinitca, A. (2024). *Instance Segmentation and Teeth Classification in Panoramic X-rays.* arXiv:2406.03747. https://arxiv.org/abs/2406.03747
3. Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., & Zagoruyko, S. (2020). *End-to-End Object Detection with Transformers.* ECCV, 213–229. https://arxiv.org/abs/2005.12872
4. Zhu, X., Su, W., Lu, L., Li, B., Wang, X., & Dai, J. (2021). *Deformable DETR: Deformable Transformers for End-to-End Object Detection.* ICLR. https://arxiv.org/abs/2010.04159
5. Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., & Girdhar, R. (2022). *Masked-Attention Mask Transformer for Universal Image Segmentation.* CVPR, 1290–1299. https://doi.org/10.1109/CVPR52688.2022.00135
6. Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context.* ECCV, 740–755. https://arxiv.org/abs/1405.0312. COCO değerlendirme ölçütleri: https://cocodataset.org/dataset/detection-eval.htm
7. SRCantona. *Panoramic X-ray Tooth Segmentation Dataset.* Hugging Face Datasets. https://huggingface.co/datasets/SRCantona/panoramic_x-ray_tooth
8. Zuiderveld, K. (1994). *Contrast Limited Adaptive Histogram Equalization.* In Graphics Gems IV, 474–485. https://doi.org/10.1016/B978-0-12-336156-1.50061-6
9. Bolat, D. *Panoramic Dental X-ray: Tooth Detection and Segmentation* [source code and experiment notebook]. GitHub. https://github.com/dbdemet/panoramic-dental-xray-detection
