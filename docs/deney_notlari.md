# Deney Notları

> **Okuma sırası:** bölümler yapılış sırasındadır; eski bölümlerdeki "nihai" o günkü durumdur. Güncel ayar ve sonuçlar:
> "Güncel melez sonuçları (25 Aralık)". DUT'un eğitim ve test sahneleri kısmen ortaktır: "Eğitim ve test sahnelerinin
> örtüşmesi (DUT)".

## Veri seti istatistikleri (DUT Anti-UAV)

| Bölüm | Görüntü | Kutu | <16 px | 16–32 | 32–64 | ≥64 |
|---|---|---|---|---|---|---|
| train | 5200 | 5243 | 40 | 1351 | 2399 | 1453 |
| val | 2600 | 2620 | 23 | 695 | 1171 | 731 |
| test | 2200 | 2245 | 15 | 385 | 843 | 1002 |

- Boyut = kutunun uzun kenarı, orijinal çözünürlükte. Çözünürlükler 1920×1080, 1280×720 ve daha küçükleri.
- Takip alt kümesi: 20 video, 83–2635 kare. Drone uzun kenarının ortancası 43–158 px, en küçüğü 25 px.
- **Çıkarım:** DUT'ta 16 px'ten küçük drone neredeyse yok (~%1). "Çok küçük hedef" analizi 16–32 px grubuyla yapılmalı.

## Arka plan ayrımı

Her drone kutusunun çevresindeki halkada (her yönden kutu boyu kadar) ortalama Sobel büyüklüğü
hesaplanır (görüntü 640 genişliğe indirilerek). Dağılım iki tepeli; vadi 12–20 arasında.
Eşik 16 seçildi: **sade** (gökyüzü) < 16 ≤ **karmaşık** (ağaç, bina). Val örneğinde drone'ların ~%50'si sade.
Bu ölçüt aday üreticiden bağımsızdır.

## H2: Aday üretimi ablasyonu (DUT val, eşit aralıklı 400 görüntü, tek kare / top-hat)

**Yakalama kuralı (sıkı):** IoU > 0,1, ya da kutulardan birinin merkezi diğerinin içinde VE uzun kenar oranı ≤ 4.
Oran koşulu, ağaçların tamamını kaplayan dev bir adayın içindeki drone'u "yakalanmış" saymayı engeller
(öyle bir kırpıntıda drone 64×64'te birkaç piksele düşer). Kare başına en fazla 20 aday. Çalışma genişliği 960.

| # | Yapılandırma | Toplam | **Sade** | Karmaşık | Aday/kare | FPS* |
|---|---|---|---|---|---|---|
| A | Temel: black/top-hat SE=15, sigma k=5, max_area 4000 | %33,4 | %45,2 | %20,7 | 17,3 | 32,9 |
| B | A + max_area 20000 | %33,7 | %45,7 | %20,7 | 17,4 | 29,8 |
| C | B + gökyüzü maskesi (Sobel → ortalama → log → Otsu → açma/kapama) | %55,6 | %85,1 | %23,8 | 18,6 | 22,6 |
| **D** | **C + görüntü piramidi (3 seviye, her seviye ayrı eşik) — varsayılan** | **%60,8** | **%92,3** | %26,9 | 19,1 | **20,1** |
| E | D + sigma k=4 | %59,6 | %91,8 | %24,9 | 19,0 | 19,9 |
| F | E + parlaklık koşulu (gökyüzü = dokusuz VE parlak) | %55,9 | %90,4 | %18,7 | 19,1 | 19,2 |
| G | E, gökyüzü maskesi kapalı | %42,1 | %54,8 | %28,5 | 19,6 | 23,3 |

\* Python, tek çekirdek, görüntü okuma hariç.

Çalışma çözünürlüğü (D yapılandırması ile aynı mantık, sigma k=4):

| Genişlik | Sade | Karmaşık | FPS |
|---|---|---|---|
| 1280 | %93,3 | %25,9 | 9,6 |
| 960 | %91,8 | %24,9 | 21,3 |
| 640 | %88,9 | %26,4 | 48,3 |

Gözlemler:
- **Gökyüzü maskesi en büyük katkı** (B → C: sade %45,7 → %85,1). Ağaç ve bina kenarları top-hat'ta güçlü yanıt verip
  20 adaylık kotayı dolduruyordu; maske gökyüzüyle çevrili adayları öne alıyor ve eşik istatistiğini yalnız gökyüzünden hesaplıyor.
- **Piramit** (C → D) büyük drone'ların parçalanmasını önlüyor (+7 puan).
- **Parlaklık koşulu** faydasız; **gökyüzü maskesi kapalı** (G) sade arka planda %55'e düşüyor.
- 960 genişlik, ≥%90 yakalama ve ≥15 FPS hedeflerini birlikte karşılayan en düşük çözünürlük.
- Karmaşık arka plandaki drone'lar (ağaç/bina önünde) klasik yöntemin doğal sınırı (~%25). Proje kapsamı gökyüzündeki drone'lar,
  bu yüzden ana ölçüt **sade** sütunu. Karmaşık arka plan YOLO karşılaştırmasında ayrıca raporlanacak.

### Geliştirme sırasında karşılaşılan sorunlar (raporda "hata analizi" için)

- **Çok ölçekli SE ile yanıtların maksimumu:** std'yi büyütüp sigma eşiğini yükseltti, aday sayısı 19'dan 7'ye düştü ve
  yakalama yarıya indi. Çözüm: piramitte her seviyeyi ayrı eşiklemek.
- **Gökyüzü maskesi tam çözünürlükte:** büyük çekirdekli morfoloji 1,7 FPS'e düşürdü. Çözüm: maskeyi 1/4 çözünürlükte hesaplamak.
- **Otsu'nun ufuk çizgisine kilitlenmesi:** kenar yoğunluğu histogramında ufuk çizgisindeki aşırı değerler baskın olunca
  Otsu ağaçların içini "gökyüzü" saydı. Çözüm: Otsu'dan önce log dönüşümü (Ders 5).
- **Gevşek değerlendirme kuralı:** ilk kuralda (yalnız "merkez içinde") 640 genişlikte toplam %93,5 ölçüldü. Sebep,
  düşük çözünürlükte bulunan adayların orijinal boyuta büyütülünce dev kutulara dönüşmesiydi. Oran koşulu eklenince
  gerçek değer %58,9 çıktı. Önceki ölçümler bu yüzden geçersiz sayıldı.

## H2: Takip videoları (hareket kaynağı ve kamera telafisi)

### Kamera hareketi

Her videoda 12 ardışık kare çiftinde faz korelasyonuyla kayma ölçüldü (1080p piksel cinsinden):

- **video01–08: hareketli kamera.** Kare başına ortanca 2–10 px, en fazla 77 px.
- **video09–20: sabit kamera.** Ortanca ~0 px.

Bir 2026 makalesinde DUT takip videolarının hareketli kamerayla çekildiği yazıyordu; bu yalnızca ilk 8 video için doğru.

### Sabit kamera: video03, 13, 16, 19 (her 3. kare)

video03 hafif hareketli; diğer üçü sabit.

| Hareket kaynağı | Toplam | Sade | Karmaşık | FPS |
|---|---|---|---|---|
| Kapalı (yalnız top-hat) | %33,5 | %100 | %4,6 | 15,7 |
| **Açık, telafisiz (varsayılan)** | **%56,0** | **%100** | **%36,9** | 14,2 |
| Açık, telafili | %56,0 | %100 | %36,9 | 8,5 |

### Hareketli kamera: video02, 04, 05, 06 (her 2. kare)

| Hareket kaynağı | Toplam | Sade | Karmaşık (n=62) | FPS |
|---|---|---|---|---|
| Kapalı (yalnız top-hat) | %94,6 | %98,3 | %66,1 | 9,5 |
| Açık, telafisiz | %95,9 | %99,2 | %71,0 | 6,1 |
| Açık, telafili | %97,0 | %98,3 | %87,1 | 4,7 |

Gözlemler:
- **Gökyüzü önündeki drone'larda** tek kare top-hat yolu tek başına yeterli (%98–100). Hareket kaynağı burada ek katkı vermiyor.
- **Ağaç/bina önünde** hareket kaynağı belirleyici: sabit kamerada %4,6 → %36,9. Top-hat dokulu arka planda drone'u ayıramıyor,
  ama kare farkı hareket eden drone'u buluyor.
- **Kamera telafisi** sabit kamerada etkisiz (zaten hareket yok), hareketli kamerada karmaşık arka planda %71 → %87.
  Örnek sayısı küçük (62), ve hız ciddi biçimde düşüyor (ORB + homografi). Telafiyi yalnız kamera hareket ettiğinde çalıştırmak
  ya da ORB'yi daha düşük çözünürlükte hesaplamak denenebilir.
- Bu videolar 1080p olduğu için FPS değerleri val setinden (20 FPS) düşük.

## H1: Kırpıntı veri seti

`scripts/make_crops.py`: DUT'un train/val/test bölümü korunur (aynı görüntü iki bölüme düşmez).
Kırpıntı: kutu kare yapılır, her yönden %50 genişletilir (en az 24 px), orijinal çözünürlükten kesilip 64×64'e ölçeklenir.

- **drone:** her etiket kutusundan bir kırpıntı
- **background:** aday üreticinin bulduğu ve hiçbir drone ile örtüşmeyen adaylar (görüntü başına en fazla 3); sistemin gerçekte
  karşılaşacağı "zor negatifler"
- **bird:** FBD-SV-2024 (CC BY 4.0) ile eklenecek

| Bölüm | Drone | Arka plan | Toplam |
|---|---|---|---|
| train | 5.243 | 15.486 | 20.729 |
| val | 2.620 | 7.742 | 10.362 |
| test | 2.245 | 6.526 | 8.771 |
| **Toplam** | **10.108** | **29.754** | **39.862** |

## H3: Hafif CNN (iki sınıf: drone / arka plan)

**Model** (`src/drone/model.py`): 4 blok × [Conv3×3 → BN → ReLU] ×2 → MaxPool; kanallar 32-64-128-128; global average pooling →
dropout 0,3 → tam bağlı. **583 bin parametre, 2,33 MB.**

**Eğitim** (`configs/cnn.yaml`): AdamW (lr 1e-3, ağırlık sönümü 1e-4), kosinüs öğrenme oranı, batch 256, sınıf ağırlıklı çapraz entropi
(drone 1,98 / arka plan 0,67), veri artırma (yatay çevirme, ±15° döndürme, %10 öteleme, 0,85–1,15 ölçek, parlaklık/kontrast/doygunluk).
Erken durdurma: doğrulama kaybı 6 epoch iyileşmezse dur. RTX 4060'ta epoch başına ~63 sn.

Sonuç: 31. epoch'ta durdu, **en iyi epoch 25** (doğrulama kaybı 0,0467, makro F1 0,980). Eğriler: `runs/cnn2/curves.png`.
Eğitim ve doğrulama kaybı birlikte düşüyor; son epoch'larda doğrulama kaybı düzleşirken eğitim kaybı düşmeye devam ediyor (aşırı öğrenmenin başlangıcı),
erken durdurma burada devreye girdi.

**Test sonuçları** (8.771 kırpıntı, `runs/cnn2/eval_test.md`):

| | Tahmin: drone | Tahmin: arka plan |
|---|---|---|
| **Gerçek: drone** | 2.211 | 34 |
| **Gerçek: arka plan** | 179 | 6.347 |

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| **drone** | 0,925 | 0,985 | **0,954** (hedef ≥ 0,90 ✓) |
| arka plan | 0,995 | 0,973 | 0,984 |

Drone duyarlılığı: 16–32 px %99,5 · 32–64 px %99,3 · ≥64 px %97,4 · sade arka plan %99,4 · karmaşık arka plan %97,6.

Hız: model 2,33 MB (hedef < 10 MB ✓). Kare başına 20 aday: **GPU 5,4 ms**, **CPU (4 iş parçacığı) 88,8 ms**.

**Hata analizi** (`runs/cnn2/errors_test.png`, en emin 48 yanlış):
- "Arka plan → drone" yanlışlarının bir kısmı **DUT'ta etiketlenmemiş gerçek drone'lar** (yerdeki drone, askıdaki drone vb.).
  Gerçek kesinlik ölçülenden biraz yüksek.
- Bir kısmı videoya gömülü **logolar** ("CCTV", "JR/C", "DJI PRO"): küçük, keskin kenarlı, gökyüzü önünde. Aday üreticiyi de kandırıyorlar.
- Direk lambaları, kuleler ve sokak lambası grupları drone'a benziyor (dağınık küçük koyu parçalar).
- "Drone → arka plan" kaçırmalarının çoğu görüntü kenarında kesilmiş ya da çok büyük ve yakın drone'lar.

## H3/H4: Dar model ve CPU hızı

**Dar model** (`configs/cnn.yaml`, varsayılan): kanallar 16-32-64-64, **146 bin parametre, 0,59 MB**. Geniş model (`configs/cnn_wide.yaml`)
32-64-128-128, 583 bin parametre, 2,33 MB. Aynı eğitim ayarları.

| Model (iki sınıf) | Drone F1 (test) | Drone duyarlılığı | Arka plan F1 | En iyi epoch |
|---|---|---|---|---|
| Geniş | 0,954 | %98,5 | 0,984 | 25 |
| **Dar** | **0,958** | %98,2 | 0,985 | 26 |

Dar model yaklaşık 4 kat daha az işlemle aynı başarıyı veriyor; varsayılan yapıldı.

**Uçtan uca CPU hızı** (`scripts/bench_pipeline.py`): DUT video13 (sabit) + video04 (hareketli), kareler 640×480'e ölçeklendi,
300 kare, kare okuma hariç. Aday üretimi + kırpma + CNN, kare başına ~20 aday.

| Model | Arka uç | İş parçacığı | Aday | CNN | Toplam | **FPS** |
|---|---|---|---|---|---|---|
| Geniş | PyTorch | 4 | 17,3 ms | 39,8 ms | 58,3 ms | 17,2 |
| Geniş | OpenCV DNN | 4 | 14,1 ms | 18,2 ms | 33,3 ms | 30,1 |
| Geniş | ONNX Runtime | 4 | 15,8 ms | 18,0 ms | 34,9 ms | 28,6 |
| Dar | PyTorch | 4 | 17,1 ms | 16,0 ms | 34,2 ms | 29,3 |
| **Dar** | **OpenCV DNN** | **4** | 13,9 ms | 5,7 ms | 20,6 ms | **48,6** |
| Dar | ONNX Runtime | 4 | 17,3 ms | 6,1 ms | 24,7 ms | 40,4 |
| Dar | ONNX Runtime | 2 | 14,2 ms | 7,4 ms | 22,6 ms | 44,3 |
| Dar | ONNX Runtime | 1 | 14,4 ms | 14,2 ms | 29,5 ms | 33,9 |

- Hedef "CPU'da 640×480 videoda ≥ 15 FPS" **karşılandı**; tek iş parçacığında bile 33,9 FPS.
- PyTorch, ONNX Runtime ve OpenCV DNN aynı olasılıkları veriyor (en büyük fark 10⁻⁶, tahminler %100 aynı).
- Varsayılan arka uç: **OpenCV DNN** (ek kütüphane gerektirmez, dersin kütüphanesi).
- Önceki "CPU'da ~7 FPS" ölçümü: PyTorch + geniş model + `np.percentile` ile kontrast germe + 1080p girişti. Histogram/CDF tabanlı
  kontrast germe (Ders 6) ön işlemeyi 5,9 ms'den 0,6 ms'ye indirdi (çıktı birebir aynı).

## H1: Kuş sınıfı (FBD-SV-2024)

FBD-SV-2024 (Sun vd., CC BY 4.0, yalnız öğrenme ve araştırma amaçlı): 483 gözetleme videosu, 1280×720, 25 FPS, kare başına VOC XML.
Bölümleme video bazında: FBD train videoları → %85 train / %15 val, FBD val videoları → test. Her 3. kare.
Her örnek karede aday üreticiden en fazla 1 arka plan kırpıntısı (kuşla örtüşmeyen).

| Bölüm | Kuş | Arka plan (FBD) | Drone (DUT) | Arka plan (DUT) |
|---|---|---|---|---|
| train | 6.755 | 6.860 | 5.243 | 15.486 |
| val | 1.346 | 1.292 | 2.620 | 7.742 |
| test | 1.459 | 1.602 | 2.245 | 6.526 |

Kuş boyutları (train): <16 px 168, 16–32 px 1.802, 32–64 px 3.530, ≥64 px 1.255.

**Önemli alan farkı:** FBD'deki kuşlar gökyüzünde değil. Çoğu dalda, telde ya da tarlada; kameralar bitki örtüsüne bakıyor.
Arka plan ölçütüne göre kuşların ~%100'ü "karmaşık" arka planda. Projenin hedefi ise gökyüzündeki nesneler. Risk: model
"gökyüzü → drone, bitki → kuş" kısayolunu öğrenebilir ve gökyüzündeki bir kuşa drone diyebilir. Test setinde gökyüzündeki kuş
olmadığı için bu risk FBD ile ölçülemez.

## H3: Üç sınıflı dar model (drone / kuş / arka plan)

`runs/cnn3`: dar model, sınıf ağırlıkları drone 2,18 / kuş 1,69 / arka plan 0,51. En iyi epoch 24 (doğrulama makro F1 0,951).

Test (11.832 kırpıntı):

| | → drone | → kuş | → arka plan |
|---|---|---|---|
| **drone** | 2.207 | 3 | 35 |
| **kuş** | 19 | 1.348 | 92 |
| **arka plan** | 301 | 207 | 7.620 |

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| **drone** | 0,873 | 0,983 | **0,925** (hedef ≥ 0,90 ✓) |
| kuş | 0,865 | 0,924 | 0,894 |
| arka plan | 0,984 | 0,938 | 0,960 |

CPU (4 iş parçacığı, PyTorch): 20 aday 12,4 ms. Model 0,59 MB.

**Veri seti kısayolu kontrolü** (gerçek sınıf ve kaynağa göre tahmin oranı):

| Gerçek | Kaynak | → drone | → kuş | → arka plan |
|---|---|---|---|---|
| arka plan | DUT | 0,042 | 0,004 | 0,954 |
| arka plan | FBD | 0,015 | 0,113 | 0,872 |
| kuş | FBD | 0,013 | 0,924 | 0,063 |
| drone | DUT | 0,983 | 0,001 | 0,016 |

Gözlemler:
- **Drone ↔ kuş karışması çok az** (3 ve 19). Ama bu kısmen yanıltıcı: drone'lar hep DUT'tan, kuşlar hep FBD'den geliyor ve iki veri seti
  görünüm olarak çok farklı (gökyüzü / bitki). Model ayrımın bir kısmını içerikten değil sahneden yapıyor olabilir.
- Kısayolun izi: **FBD arka planlarının %11,3'ü kuş** sanılıyor, DUT arka planlarında bu oran %0,4. Yani model "FBD tarzı sahne → kuş"
  eğilimi kazanmış. Ters yönde DUT arka planları %4,2 oranında drone sanılıyor.
- İki sınıflı modele göre **drone kesinliği düştü** (0,935 → 0,873): DUT arka planından drone'a geçen örnek 154'ten ~274'e çıktı.
  Olası neden: arka plan sınıfının ağırlığı 0,67'den 0,51'e indi. Karar eşiği ya da sınıf ağırlıkları ayarlanabilir.
- Hata ızgarasında (`runs/cnn3/errors_test.png`) "arka plan → drone" yanlışlarının bir kısmı yine etiketlenmemiş gerçek drone'lar
  (gökyüzündeki ve kardaki drone). "Arka plan ↔ kuş" karışmalarının çoğu dalların arasında yarı gizli kuşlar ve büyük olasılıkla
  etiketlenmemiş kuşlar.
- **Asıl soru ölçülemiyor:** gökyüzündeki bir kuşa model ne diyor? Bunun için gökyüzündeki kuş örnekleri gerekiyor.

## H1: Mendeley "Drone vs. Bird" (gökyüzündeki kuşlar için)

Srivastav vd., Mendeley Data, DOI 10.17632/6ghdz52pd7.5, CC BY 4.0. 3,18 GB; Pexels videolarından, Roboflow ile 640×640'a gerilerek
(stretch) dışa aktarılmış.

İnceleme bulguları:
- **Eğitim bölümü kullanılamaz:** 18.323 görüntünün tamamı 4'lü mozaik ve ağır artırma içeriyor (gri ton, renk kayması, siyah kare yama,
  ±34° döndürme, bulanıklık). Kırpıntılar gerçekçi olmaz.
- **Valid + test bölümleri temiz** (2.629 görüntü). Gökyüzünde uçan kuşlar ve drone'lar var.
- **Sınıf numaraları güvenilmez** (kuş görüntülerinde de çoğunlukla "0"). Sınıf dosya adından alındı: `B…` kuş, `D…` drone.
- Etiketler kutu ve çokgen karışık; çokgenler kapsayan kutuya çevrildi.
- **Tekrarlı kareler:** aynı videodan çok sayıda kare var. dHash (8×8 parlaklık farkı imzası) ile Hamming ≤ 8 olan kareler birleşim-bul ile
  gruplandı: 2.629 görüntü → **119 grup** (en büyüğü 234 kare). Bölümleme grup bazında (60/15/25). Tohum, sınıf oranlarını hedefe en
  yakın tutan değer olarak seçildi (model sonucuna bakılmadan): 126.

| Bölüm | Kuş (gökyüzü) | Drone (gökyüzü) | Arka plan |
|---|---|---|---|
| train | 667 (285) | 848 (378) | 1.455 |
| val | 143 (6) | 233 (117) | 372 |
| test | 312 (82) | 485 (218) | 782 |

### Kısayol doğrulaması: Mendeley'i hiç görmemiş `cnn3` modeli

| Gerçek | Kaynak | Arka plan | Adet | → drone | → kuş | → arka plan |
|---|---|---|---|---|---|---|
| kuş | FBD | karmaşık | 1.457 | 0,013 | **0,924** | 0,063 |
| kuş | Mendeley | karmaşık | 230 | **0,678** | 0,217 | 0,104 |
| kuş | Mendeley | **gökyüzü** | 82 | 0,159 | **0,061** | **0,780** |
| drone | DUT | gökyüzü | 1.132 | 0,996 | 0,000 | 0,004 |
| drone | Mendeley | gökyüzü | 218 | 0,991 | 0,000 | 0,009 |
| arka plan | Mendeley | – | 782 | 0,114 | 0,003 | 0,884 |

**Sonuç:** FBD ile eğitilen model "kuşu" değil "FBD sahnesini" öğrenmiş. Gökyüzündeki kuşların yalnız %6'sına kuş diyor; çoğunu arka plan,
%16'sını drone sanıyor. Drone sınıfı ise yeni kaynağa iyi genelleşiyor (%98–99). FBD test setindeki kuş F1 = 0,894 yanıltıcı derecede iyimserdi.

### Üç modelin karşılaştırması (aynı test seti, 12.411 kırpıntı)

- `cnn3`: DUT + FBD
- `cnn3m`: DUT + FBD + Mendeley, sınıf ağırlıklı kayıp
- `cnn3mb`: DUT + FBD + Mendeley, **kaynak dengeli örnekleme** (her kaynak-sınıf grubu eşit sıklıkta) + **uzaklık benzetimi**
  (kırpıntı %50 olasılıkla 16–48 px'e küçültülüp 64'e büyütülür)

Gruplara göre tahmin oranı:

| Gerçek | Kaynak / arka plan | Ölçüt | cnn3 | cnn3m | **cnn3mb** |
|---|---|---|---|---|---|
| kuş | Mendeley / gökyüzü (82) | → kuş | 0,061 | 0,463 | **0,707** |
| kuş | Mendeley / gökyüzü (82) | → drone | 0,159 | 0,098 | **0,012** |
| kuş | Mendeley / karmaşık (230) | → drone | 0,678 | 0,730 | **0,130** |
| kuş | FBD / karmaşık (1.457) | → kuş | 0,924 | 0,879 | 0,763 |
| kuş | FBD / karmaşık (1.457) | → drone | 0,013 | 0,046 | **0,008** |
| drone | DUT / gökyüzü (1.132) | → drone | 0,996 | 0,999 | 0,995 |
| drone | DUT / karmaşık (1.113) | → drone | 0,969 | 0,969 | 0,931 |
| drone | Mendeley (485) | → drone | 0,986 | 1,000 | 0,926 |
| arka plan | FBD (1.602) | → kuş | 0,113 | 0,205 | **0,061** |
| arka plan | Mendeley (782) | → drone | 0,114 | 0,160 | 0,233 |

Sınıf bazında F1 (tüm test):

| Model | Drone F1 | Kuş F1 | Arka plan F1 | Doğruluk |
|---|---|---|---|---|
| cnn3m | 0,884 | 0,763 | 0,939 | 0,904 |
| **cnn3mb** | **0,905** ✓ | 0,754 | 0,932 | 0,905 |

(`cnn3`'ün F1 değerleri Mendeley'siz test setinde ölçüldüğü için bu tabloya konmadı.)

Gözlemler:
- **Kuş → drone yanlış alarmı neredeyse sıfırlandı:** gökyüzündeki kuşlarda %15,9 → %1,2; karmaşık Mendeley kuşlarında %67,8 → %13.
  Bir drone tespit sistemi için en önemli hata türü bu (kuşa drone alarmı vermek).
- **Bedeli:** kuşların bir kısmı artık "arka plan" sanılıyor (FBD kuşlarında %23, karmaşık Mendeley kuşlarında %74). Drone sistemi açısından
  kuşu kaçırmak alarm üretmediği için kabul edilebilir; ama kuş duyarlılığı düşük.
- Drone duyarlılığı hafif düştü (DUT karmaşık %96,9 → %93,1).
- Mendeley arka planlarının %23'ü drone sanılıyor; incelenmeli (etiketlenmemiş nesneler olabilir).
- Doğrulama kaybı DUT arka planlarının ağırlığıyla hesaplanıyor; model seçimi de kaynak dengeli yapılabilir.
- **Varsayılan model: `runs/cnn3mb`.**

## H4: Uçtan uca sistem (aday + CNN) — bizim sistem

`scripts/eval_e2e.py`. Model `cnn3mb`, drone olasılık eşiği 0,5, OpenCV DNN. Eşleşme kuralı aday değerlendirmesindeki gibi
(IoU > 0,1 ya da merkez içeride ve uzun kenar oranı ≤ 4); ayrıca IoU ≥ 0,5 ile katı eşleşme.

Ek son işlemler:
- **Birleştirme:** her yönden %50 genişletilmiş kutuları kesişen drone tespitleri tek kutuda birleştirilir (büyük drone'un parçaları
  tek tespit olsun diye; kutu düzeyinde kapama).
- **Zamansal doğrulama (yalnız video):** tespit, son 5 karenin en az 3'ünde merkezine yakın bir tespit varsa onaylanır.

| Küme / ölçüt | Ham | + birleştirme | + birleştirme + zamansal 3/5 |
|---|---|---|---|
| DUT test: drone duyarlılığı (gevşek) | 0,604 | 0,553 | – |
| DUT test: 16–32 px duyarlılık | 0,665 | 0,660 | – |
| DUT test: görüntü başına yanlış alarm | 0,646 | 0,399 | – |
| Mendeley: drone duyarlılığı | 0,800 | 0,757 | – |
| Mendeley: görüntü başına yanlış alarm | 6,89 | 1,21 | – |
| Mendeley: kuşa drone tespiti | 0,106 | 0,119 | – |
| DUT takip (6 video, 2.100 kare): duyarlılık | – | 0,690 | 0,671 |
| DUT takip: kare başına yanlış alarm | – | 0,777 | 0,498 |
| FBD (83 video, 3,1 dk): yanlış alarm / dk | 225,6 | 196,3 | **109,1** |
| FBD: **kuş kaynaklı** alarm / dk | 11,8 | 8,6 | **0,3** |

Gözlemler:
- **Zamansal doğrulama kuş kaynaklı alarmı neredeyse sıfırlıyor** (8,6 → 0,3 / dk), drone duyarlılığından yalnız ~2 puan götürüyor.
  Kuş hızlı hareket edip şekil değiştirdiği için ardışık karelerde aynı yerde drone olarak sınıflanmıyor.
- Kalan yanlış alarmların çoğu **sabit bitki örtüsü** (aynı dal ucu birçok karede drone sanılıyor). Zamansal filtre bunu eleyemez,
  çünkü sabit nesne her karede aynı yerde. Ek bir "hareket ediyor mu" koşulu denenebilir.
- Birleştirme yanlış alarmı belirgin düşürüyor ama duyarlılıktan da götürüyor (bazen drone'u yakındaki dağınık ayrıntıyla birleştirip
  kutuyu büyütüyor).
- IoU ≥ 0,5 duyarlılığı düşük: kutular aday bileşeninden geliyor ve sıkı değil. Sistem "nerede bir drone var"ı buluyor, kutuyu
  hassas çizmiyor. Bu, tasarımın bilinen sınırı; raporda iki ölçüt birlikte verilmeli.

## H4: YOLO11n ile karşılaştırma

**Eğitim:** Ultralytics YOLO11n (COCO ön eğitimli), 2 sınıf (drone, kuş), `scripts/make_yolo_dataset.py` ile kurulan `data/yolo`.
Kaynaklar ve bölümler CNN ile **aynı**: DUT tespit train/val/test, FBD videoları manifest'teki video bölümüyle (her 3. kare, kuşsuz
kareler dahil), Mendeley benzerlik grubu bölümüyle. 640 px, 60 epoch, batch 32, RTX ekran kartında ~1,7 dk/epoch.
(4. epoch'ta ekran kartı bir oyunla paylaşılırken cuDNN hatası; `last.pt` ile kaldığı yerden sürdürüldü.)

Doğrulama (son, en iyi ağırlık): drone P 0,959 / R 0,811 / **mAP50 0,869** / mAP50-95 0,559; kuş P 0,938 / R 0,639 / mAP50 0,721.

**Uçtan uca karşılaştırma** (`scripts/eval_e2e.py`, iki sistem aynı kümelerde, aynı eşleşme kuralıyla; YOLO güven eşiği 0,25):

| Küme / ölçüt | Bizim (+birleştirme) | YOLO11n | Bizim + zamansal 3/5 | YOLO11n + zamansal 3/5 |
|---|---|---|---|---|
| DUT test: drone duyarlılığı (gevşek) | 0,553 | **0,908** | – | – |
| DUT test: **< 32 px** duyarlılığı (400 drone) | 0,668 (267/400) | **0,885** (354/400) | – | – |
| DUT test: 32–64 / ≥ 64 px | 0,505 / 0,547 | **0,872 / 0,947** | – | – |
| DUT test: IoU ≥ 0,5 duyarlılığı | 0,406 | **0,886** | – | – |
| DUT test: görüntü başına yanlış alarm | 0,399 | **0,036** | – | – |
| Mendeley: drone duyarlılığı | 0,757 | **0,946** | – | – |
| Mendeley: kuşa drone tespiti | 0,119 | **0,000** | – | – |
| DUT takip (6 video, 2.100 kare): duyarlılık | 0,690 | **0,795** | 0,671 | 0,774 |
| DUT takip: kare başına yanlış alarm | 0,777 | 0,115 | 0,498 | **0,089** |
| FBD (83 video, 3,1 dk): drone yanlış alarmı / dk | 196,3 | **0,0** | 109,1 | **0,0** |
| FBD: kuş kaynaklı alarm / dk | 8,6 | **0,0** | 0,3 | **0,0** |
| Model dosyası | **0,59 MB** | 5,3 MB (ONNX 10,0 MB) | | |

(< 32 px satırı: <16 px 15 + 16–32 px 385 drone'un ağırlıklı ortalaması.)

**CPU hızı** (640×480, DUT video13 + video04, 300 kare, kare okuma hariç; `scripts/bench_pipeline.py`, `scripts/bench_yolo.py`).
YOLO süresi ön işleme + çıkarım + NMS'i içerir.

| Sistem | Arka uç | 4 iş parçacığı | 1 iş parçacığı |
|---|---|---|---|
| Bizim (aday + cnn3mb) | OpenCV DNN / ONNX Runtime | 20,8 ms → **48,2 FPS** | 30,2 ms → **33,2 FPS** |
| YOLO11n | PyTorch (Ultralytics) | 23,8 ms → 42,1 FPS | 60,2 ms → 16,6 FPS |
| YOLO11n | ONNX Runtime | 17,8 ms → **56,1 FPS** | 49,9 ms → 20,0 FPS |

- Ölçüm tuzağı: Ultralytics ilk `predict`'te torch iş parçacığı sayısını kendisi 8'e çekiyor, ONNX oturumunu da en çok 8 çekirdekle
  açıyor. İlk ölçümde "1 iş parçacığı" ile "4 iş parçacığı" aynı çıkınca fark edildi; `bench_yolo.py` torch'ta sayıyı ısınmadan sonra
  geri alıyor, ONNX'te oturumu kendisi açıyor (ön işleme ve NMS betikte; tespit sayısı Ultralytics'le aynı düzeyde: 0,89 / 0,81).
- Bizim sistemde süre aday üretiminde (~14 ms, çoğu tek iş parçacıklı morfoloji); CNN 4 iş parçacığında 5,7 ms.

**Sonuç ve yorum (raporda dürüstçe verilecek):**
- **Doğrulukta YOLO11n her kümede açık ara önde.** H4'teki "küçük (< 32 px) drone'da daha yüksek duyarlılık" ve "kuşta daha az yanlış
  alarm" beklentileri **tutmadı**: YOLO < 32 px'de 0,885'e karşı 0,668, kuş videolarında sıfır alarm.
- Nedeni tasarımda: bizim sistemde klasik aday üretici bir **darboğaz**. Aday olarak bulunamayan drone'u CNN hiç görmüyor (H2: aday
  duyarlılığı karmaşık arka planda düşük) ve CNN yalnız 64×64'lük bir pencereye bakıp bağlamı kaybediyor; sabit bitki örtüsü
  yanlış alarmları buradan geliyor. YOLO aynı veriden aday bulmayı ve sınıflandırmayı birlikte öğreniyor, tüm kareyi görüyor.
- Hız iddiası da **kısmen** tuttu: 4 iş parçacığında ONNX'e çevrilmiş YOLO11n bizden hızlı (56 / 48 FPS). Bizim sistem yalnız **tek
  iş parçacığında** (33 / 20 FPS) ve **model boyutunda** (~9 kat küçük) önde. Her iki sistem de ≥ 15 FPS hedefini geçiyor.
- Bizim sistemin gerçek artıları: eğitim maliyeti (CNN dakikalar içinde CPU'da bile eğitilebilir; YOLO ekran kartında ~1,7 saat),
  her aşamanın görselleştirilip yorumlanabilmesi (top-hat yanıtı, gökyüzü maskesi, hareket farkı) ve ders konularının (morfoloji,
  histogram, eşikleme, bağlantılı bileşenler, CNN) somut kullanımı.
- Ölçüm sınırı: YOLO'nun FBD sonucunda eğitimde aynı veri setinin (farklı videolarının) karelerini görmüş olması etkili; bizim CNN de
  FBD kırpıntılarıyla eğitildiği için koşullar eşit. DUT takip videoları ise iki sistem için de eğitimde kullanılmadı.

## H4: Hareket koşulu (sabit bitki örtüsü alarmlarına karşı)

**Çözümleme** (`scripts/analyze_alarms.py`): bizim sistemin (birleştirmeli) her tespiti için öznitelikler kaydedildi ve
doğru tespit / yanlış alarm diye ayrıldı. Zamansal 3/5 ile onaylanan tespitlerde:

| Öznitelik | Gerçek drone (takip) | Yanlış alarm (takip) | Yanlış alarm (FBD) |
|---|---|---|---|
| **Hareket oranı** m_iç / (m_halka + 1), medyan | **9,4** | 0,33 | 0,57 |
| Hareket oranı, %10'luk dilim | 2,1 | 0,0 | 0,07 |
| Halkadaki gökyüzü oranı, medyan | 0,80 | 0,33 | 0,45 |
| 25 kare önce de aynı yerde (sabit) | %9 | %54 | %30 |
| Kutu uzun kenarı, medyan | 46 px | 92 px | 88 px |

m_iç: kutu içinde ardışık kare farkı |I_t − I_{t−1}| ortalaması; m_halka: kutuyu her yönden kendi boyu kadar saran halkadaki
ortalama (960 px gri görüntüde). Uçan drone içte büyük fark, gökyüzü çevrede küçük fark üretir; sabit dal ucu farkta görünmez,
sallanan yapraklar içte ve çevrede benzer fark üretir. Sabitlik de ayırıyor ama havada asılı duran drone'u eleyeceği için seçilmedi.

**Koşul:** videoda drone tespiti ancak hareket oranı ≥ eşikse kabul edilir (`Detector(motion_min=...)`, `--motion-min`). Önceki
kare yoksa (tek görüntü) uygulanmaz; DUT test ve Mendeley sonuçları değişmez.

**Eşik seçimi ölçüm videolarından ayrı yapıldı:** DUT takip video02, 04, 07 (hareketli kamera), 09, 11, 14 (sabit) ve FBD'nin
bizim train bölümünden 40 video. Kural: gerçek drone tespitlerinin ≥ %98'ini koruyan en büyük eşik → **0,75** (ayar kümesinde
drone %98,2 korunuyor; yanlış alarmların takipte %72'si, FBD'de %53'ü kalıyor; hareketli kamerada ayrım zayıflıyor).

**Ölçüm kümelerinde sonuç** (aynı 6 takip videosu, 83 FBD test videosu):

| Ölçüt | Birleştirme | + hareket ≥ 0,75 | + zamansal 3/5 | + hareket + zamansal | YOLO11n + zamansal |
|---|---|---|---|---|---|
| Takip: drone duyarlılığı | 0,690 | 0,673 | 0,671 | 0,650 | 0,774 |
| Takip: kare başına yanlış alarm | 0,777 | 0,280 | 0,498 | **0,096** | 0,089 |
| FBD: yanlış alarm / dk | 196,3 | 97,3 | 109,1 | **34,7** | 0,0 |
| FBD: kuş kaynaklı alarm / dk | 8,6 | 8,6 | 0,3 | 0,3 | 0,0 |

- Hareket koşulu ile zamansal doğrulama birbirini tamamlıyor: takipte yanlış alarm **0,498 → 0,096 (−%81)**, FBD'de
  **109 → 35 / dk (−%68)**; duyarlılık bedeli 2 puan (0,671 → 0,650). Takip videolarında yanlış alarm YOLO düzeyine indi
  (0,096 / 0,089), duyarlılık farkı (0,650 / 0,774) sürüyor.
- Kuş kaynaklı alarmlara etkisi yok (kuş da hareket ediyor); onları zamansal filtre eliyor.
- Kalan alarmlar için olası neden (ayar kümesinde görüldü, ölçüm kümesinde ayrıca doğrulanmadı): hareketli kamerada kare farkı her
  yerde büyüdüğü için oran ayırt ediciliğini yitiriyor.
  Kamera hareketi telafisi (ORB + homografi, `motion.compensate`) ile farkı almak bir sonraki adım olabilir.
- ≥ 64 px drone'da duyarlılık düşüyor (0,473 → 0,376): büyük, yavaş görünen drone'da içteki fark küçük kalabiliyor.
- Ek süre ihmal edilebilir (kare başına bir `absdiff` ve tespit başına iki dilim toplamı).

## H5: Hata çözümlemesi, demo ve depo

### Kaçırılan drone'ların nedeni (DUT test, `scripts/error_analysis.py`)

Kaçırılan her drone için: hiçbir aday eşleşmiyorsa **"aday yok"** (klasik aşamanın hatası), bir aday eşleşip CNN drone
olasılığı < 0,5 verdiyse **"CNN reddetti"** (sınıflandırıcının hatası). Bizim sistem, birleştirmeli, tek görüntü.

| Boyut | Arka plan | Adet | Bulundu | Aday yok | CNN reddetti |
|---|---|---|---|---|---|
| < 16 | sade / karmaşık | 11 / 4 | 0,818 / 1,000 | 0,182 / 0 | 0 / 0 |
| 16–32 | sade | 266 | **0,902** | 0,083 | 0,015 |
| 16–32 | karmaşık | 119 | 0,118 | **0,857** | 0,025 |
| 32–64 | sade | 448 | **0,879** | 0,069 | 0,051 |
| 32–64 | karmaşık | 395 | 0,081 | **0,828** | 0,091 |
| ≥ 64 | sade | 407 | **0,826** | 0,047 | 0,128 |
| ≥ 64 | karmaşık | 595 | 0,356 | 0,472 | 0,171 |
| **toplam** | | 2.245 | 0,553 | **0,349** | 0,098 |

- Kaçırılan drone'ların **%78'i "aday yok"** (0,349 / 0,447): sorun büyük ölçüde klasik aday üreticide, CNN'de değil.
- **Sade arka planda sistem çalışıyor** (%82–90 duyarlılık, küçük drone'larda da), **karmaşık arka planda çöküyor** (%8–36).
  Bina, ağaç önündeki drone top-hat yanıtında çevresinden ayrışmıyor; tek görüntüde kare farkı da yok.
- CNN reddi büyük drone'da artıyor (%13–17); olası neden (doğrulanmadı): yakın drone'un 64×64 kırpıntısı eğitimdeki tipik görünümden farklı.
- Galeri (`docs/figures/hata_ornekleri.png`), satır satır: küçük drone'da aday yok, karmaşık arka planda aday yok, CNN reddi,
  DUT yanlış alarmları, FBD'de kuşa drone denmesi. Gözlemler:
  - DUT yanlış alarmlarının bir kısmı görüntüye gömülü yazı / logo, projektör direği gibi gökyüzünde kalan ince yapılar.
  - Kuşa drone denen FBD örneklerinde kuş çoğunlukla zemin ya da bitki önünde ve olasılık eşiğe yakın (0,53–0,70).

### Demo

- `scripts/demo.py`: video dosyası, görüntü klasörü, tek görüntü, web kamerası, DUT / FBD videosu. Aday, kuş, onaysız / onaylı
  drone, yer gerçeği farklı renklerde; aşama süreleri ve FPS ekranda; `--panels` ile gökyüzü maskesi, top-hat yanıtı, kare farkı.
  Varsayılan: hareket oranı ≥ 0,75 ve zamansal 3/5 açık.
- Sunum için: kaynak verilmezse (`python scripts/demo.py` ya da `demo.bat`) dosya seçme penceresi (tkinter) açılır ve
  seçilen video canlı pencerede, kaynağın kendi hızından hızlı olmadan oynatılır. Tuşlar: boşluk duraklat, `p` paneller,
  `o` başka dosya, `r` baştan, `f` tam ekran, `q` çık. Bilgi satırları görüntünün altındaki şeritte (üst köşedeki
  gökyüzü hedeflerini örtmesin diye).
- `scripts/make_demo_reel.py`: `outputs/demo/demo.mp4` (78 sn, 1280×540, H.264): açılış kartı, video19 (gökyüzünde küçük drone),
  video05 (hareketli kamera), video13 (bina önünde drone, ilk 400 karede hiç bulunamıyor — bilinen sınır), FBD bird_136 (kuş,
  drone yok), kapanışta YOLO11n ile karşılaştırmalı özet.
- 1080p girişte demo hızı 26–34 ms / kare (aday üretimi 960 px genişlikte çalışıyor), yani 29–38 FPS.

### Yer kontrol istasyonu arayüzü

- `scripts/gcs.py` (tkinter, ek bağımlılık yok), `yki.bat`. Tespit hattı demo ile aynı; üstüne basit iz takibi (merkez
  uzaklığına göre açgözlü eşleştirme, kapı = max(40 px, 2,5 × kutunun uzun kenarı), 12 kare görülmeyen iz silinir).
  Numara yalnız zamansal doğrulamadan geçen ize verilir, böylece kısa ömürlü yanlış alarmlar numara tüketmez.
- Durum: aktif onaylı hedef (son 5 karede görülmüş) varsa UYARI (yanıp söner), yalnız doğrulanmamış tespit varsa
  DOĞRULANIYOR, yoksa TEMİZ. Olay günlüğü: kaynak açıldı, HEDEF-n onaylandı (güven, konum), HEDEF-n izden düştü
  (izlenme süresi, en yüksek güven), kayıt başladı / durdu; her oturum `outputs/gcs/olay_gunlugu_*.txt`.
- Masaüstü test videosunda (DUT video19, 1280×720) hedef ilk 0,1 sn içinde HEDEF-1 olarak onaylandı ve video boyunca
  denenen ilk 160 karede aynı numarayla izlendi.
- Açısal sapma (`--hfov`): f = (W/2) / tan(hfov/2), az = atan((x − W/2) / f), el = atan((H/2 − y) / f). Mercek bozulması
  ve kamera yönelimi hesaba katılmaz.

### Aşama aşama görselleştirme

`scripts/make_pipeline_figure.py` → `docs/figures/asamalar.png`: DUT video19 kare 60'ta 12 aşama (giriş, gri ton,
kontrast germe, Gauss, Sobel, kenar yoğunluğu + log, gökyüzü maskesi, black-hat / top-hat, kare farkı, sigma eşikleme,
açma / kapama + bağlı bileşenler, adaylar + CNN), her birinde ilgili ders ve drone çevresinin büyütülmüş görüntüsü.

### IP / güvenlik kamerası (RTSP)

- `--input rtsp://...` ya da arayüzde "IP kamera": OpenCV FFmpeg arka ucu, RTSP için TCP taşıma.
- Canlı kaynakta (kamera, rtsp / rtmp / udp / srt) okuma ayrı iş parçacığında, yalnız en son kare işlenir (`LatestFrame`):
  tespit kamera hızından yavaşsa tampon dolup gecikme birikmesin. HTTP ile açılan video dosyası sırayla okunur
  (ilk denemede HTTP de canlı sayılınca yerel dosya gerçek zamandan hızlı okunduğu için 90 karenin 24'ü işlenmişti).
- Adresteki kullanıcı adı / şifre ekranda ve günlükte gizlenir (`rtsp://admin:12345@192.168.1.64:554/...` →
  `rtsp://192.168.1.64:554/...`).
- Doğrulama: yerel HTTP üzerinden MPEG-TS akışı (Python http.server MP4'te aralık isteğini desteklemediği için TS).
  Gerçek bir IP kamerayla denenmedi.

### Kalman filtresiyle iz takibi

`src/drone/tracking.py`: sabit hız modeli, durum [cx, cy, vx, vy], ölçüm tespit merkezi; eşleştirme kapısı tahmin edilen
konuma kurulur ve konum belirsizliğiyle (3σ) genişler; görülmeyen karelerde iz tahmin edilen konumda sürer. Arayüzde
hız (piksel / sn), yön (0° = yukarı, saat yönünde) ve 1 sn'lik tahmini rota gösterilir.

`scripts/eval_tracking.py`: 6 DUT takip videosu (her biri 400 kare), aynı tespitler iki takipçiye verilir.

| Koşul | Takipçi | İzlenen kare oranı | İz kopması | Drone başına numara | Yanlış iz | Yanlış iz / kare |
|---|---|---|---|---|---|---|
| temiz (cnn3mb) | Kalman'sız | 0,718 | 13 | 1,67 | 25 | 0,280 |
| | Kalman | 0,716 | **7** | 1,83 | 25 | 0,275 |
| kar 2 (tüm hava) | Kalman'sız | 0,570 | 3 | 1,33 | 14 | 0,241 |
| | Kalman | 0,570 | 3 | 1,33 | **11** | 0,228 |
| gece 2 (tüm hava) | Kalman'sız | 0,600 | 0 | 0,83 | 5 | 0,089 |
| | Kalman | 0,601 | 0 | 0,83 | 5 | 0,088 |

- Kazanç küçük ama tutarlı: temiz havada iz kopması %46 azaldı (13 → 7), karda yanlış iz 14 → 11. İzlenen kare
  oranı değişmedi: iki takipçi de görülmeyen karelerde izi 5 kare aktif tutuyor ve gevşek eşleşme kuralında son konum
  da çoğunlukla yetiyor. Temiz havada drone başına numara 1,67 → 1,83 (bir videoda iz bir kez daha yeniden başladı).
- Asıl katkı arayüzde: hız / yön ve tahmini rota. Kalman kapatılabilir: `python scripts/gcs.py --no-kalman`.

### Depo

- Varsayılan model depoda: `models/cnn3mb/` (`best.pt` 0,6 MB, `model.onnx`); veri seti indirmeden demo çalışır.
  YOLO11n ağırlıkları eklenmedi (Ultralytics AGPL-3.0); eğitim komutu README'de.
- Grafikler `scripts/make_figures.py` ile `outputs/figures/`, README'de kullanılanların kopyası `docs/figures/`.
- Regresyon denetimi (melez mod eklendikten sonra, 4 Aralık): sentetik test, H2 aday üretimi, H3 iki CNN, H4 uçtan uca
  (`ours_merge`, `ours_merge_m075_t35`), kötü hava başlangıç / nihai / YOLO11n hava ve iz takibi yeniden çalıştırıldı.
  Hepsi kayıtlı sonuçlarla birebir aynı; tek fark nihai kötü hava ölçümünde kar / yağmurda ±0,001 (1.100 karede 1
  kare). Aynı kod iki kez çalıştırıldığında da kar-1 0,580 / 0,579 verdi: kaynak kod değişikliği değil, çok iş
  parçacıklı işlemdeki küçük belirsizlik.

## Bina ve ağaç önündeki drone'lar: hareket kotası

Sorun: DUT testte kaçırılan drone'ların %78'inde aday yok. Bina / ağaç kenarları 20 adaylık kotayı dolduruyor ve
gökyüzü dışındaki adayların puanı 0,2 ile çarpılıyor (gökyüzündeki drone için iyi, bina önündeki için kötü).
Sabit kamerada hareket kaynağının bina / ağaç önünde yakalamayı %5 → %37'ye çıkardığı biliniyordu.

Eklenen seçenekler (`src/drone/candidates.py`, hepsi `configs/default.yaml`'da kapalı):
- `filter.motion_quota`: NMS her kaynakta ayrı yapılır, kotanın bu kadarı hareket adaylarına ayrılır, kalanı top-hat
  adaylarından (hareket adaylarıyla örtüşmeyenler) doldurulur.
- `motion.sky_weight`: false ise hareket adaylarına gökyüzü ağırlığı uygulanmaz.
- `motion.method`: diff (ardışık kare farkı) | bg (kayan ortalama arka plan, B ← (1−α)B + αI, kare farkı ortalaması
  6'yı aşınca, yani kamera hareket edince, sıfırlanır) | both.
- Takip destekli aday (`Detector(frame, hints)`, `Tracker.hints()`): onaylı izin Kalman tahmini kotaya sayılmadan CNN'e
  ek aday olarak verilir.

### Ayar videoları (video09, 11, 14; temiz; cnn3mb; 557 drone karesi)

| Ayar | Aday yakalama | Duyarlılık | Sade | Karmaşık | YA / kare |
|---|---|---|---|---|---|
| A: temel | 0,625 | 0,596 | 0,968 | 0,450 | 0,047 |
| yalnız gökyüzü ağırlığı kapalı | 0,966 | 0,943 | 0,968 | 0,932 | 0,092 |
| kota 5, ağırlık kapalı | 0,964 | 0,944 | 0,987 | 0,927 | 0,072 |
| kota 8, ağırlık kapalı | 0,969 | 0,950 | 0,987 | 0,935 | 0,087 |
| **kota 8, ağırlık açık (seçilen)** | **0,973** | **0,957** | 0,987 | **0,945** | 0,075 |
| kota 8 + arka plan modeli (bg) | 0,937 | 0,815 | 0,968 | 0,755 | 0,097 |
| kota 8 + diff ve bg birlikte | 0,941 | 0,829 | 0,968 | 0,775 | 0,107 |
| kota 12 + both | 0,941 | 0,829 | 0,968 | 0,775 | 0,132 |
| kota yok, max_candidates 40 | 0,664 | 0,634 | 0,968 | 0,502 | 0,107 |

- Kazancın kaynağı hareket adaylarının kotadan atılmaması (kota ya da ağırlığı kaldırmak benzer kazanç veriyor; kota 8
  + ağırlık açık en düşük yanlış alarmla en yüksek duyarlılığı verdi).
- Kayan ortalama arka plan daha kötü: drone'un geçtiği bölge arka plana karışıp "hayalet" yanıt bırakıyor, gerçek
  drone konumuyla yarışıyor. Kotayı büyütmek yetmiyor: fazladan gelen adayları yine kenarlar dolduruyor.

### Test videoları ve diğer kümeler (kota 8)

| Ölçüt | Kotasız | Kota 8 |
|---|---|---|
| 6 test videosu, cnn3mb: aday / duyarlılık / sade / karmaşık / YA | 0,787 / 0,655 / 0,869 / 0,359 / 0,103 | 0,961 / 0,832 / 0,880 / 0,765 / 0,170 |
| Takip videoları (hareket + zamansal), cnn3mb: duyarlılık / IoU ≥ 0,5 / YA | 0,650 / 0,386 / 0,096 | 0,856 / 0,720 / 0,138 |
| aynı, tüm hava CNN | 0,636 / 0,364 / 0,119 | 0,834 / 0,703 / 0,160 |
| FBD kuş videoları: YA / dk (kuş kaynaklı), cnn3mb | 34,7 (0,3) | 60,8 (4,1) |
| aynı, tüm hava CNN | 29,3 (0,3) | 38,2 (2,2) |
| İz takibi (Kalman): izlenen kare / iz kopması / yanlış iz | 0,716 / 7 / 25 | 0,932 / 13 / 34 |

YOLO11n takip videolarında: duyarlılık 0,774, IoU ≥ 0,5 0,679, YA 0,089; kuş videolarında YA 0. Sabit kameralı
videolarda kotalı sistem YOLO11n'den daha fazla drone buluyor ve kutuları daha isabetli (IoU ≥ 0,5: 0,720 / 0,679);
bedeli yanlış alarm. Tüm hava CNN'i kuş videolarındaki artışın çoğunu geri alıyor (60,8 → 38,2 / dk).

Kötü hava (tüm hava CNN + uyarlama + kota 8, `ours_nihai_kota8`): temiz 0,821, sis 0,819 / 0,734 / 0,850, gece 0,785
/ 0,626 / 0,180, yağmur 0,606 / 0,590 / 0,566, kar 0,579 / 0,592 / 0,551; YA temiz 0,231 (kotasız 0,169).

Takip destekli aday (kota 8, temiz): izlenen kare 0,932 → 0,928 (Kalman), iz kopması Kalman'sızda 20 → 12, Kalman'da
13 → 11, yanlış iz 34 → 32, yanlış iz / kare 0,469 → 0,504. Net kazanç yok → yer kontrol istasyonunda isteğe bağlı
(`--hints`).

Karar: `configs/tum_hava.yaml` (demo, yer kontrol istasyonu) kota 8; `configs/default.yaml` kotasız (raporun H2–H4
tabloları yeniden üretilebilsin). Kota hareket bilgisine dayandığı için tek görüntüde etkisi yok; hareketli kamerada
kare farkı arka planı da yakaladığından kazanç daha az beklenir (ölçülmedi).

## YOLO11n'yi de kötü havayla eğitmek (adil karşılaştırma)

Önceki kötü hava karşılaştırmasında bizim CNN kötü hava artırmasıyla ince ayarlanmış, YOLO11n ise yalnız temiz veriyle
eğitilmişti. Aynı yol YOLO11n'ye de uygulandı (`scripts/make_yolo_weather_dataset.py`): eğitim görüntülerinin %30'una
(3.946 görüntü) rastgele yapay hava (tam karede, şiddet 1–3), doğrulama / test temiz; temiz YOLO11n'den başlayıp 15
epoch, SGD lr0 0,003 (temiz eğitimin 0,3 katı, CNN ince ayarındaki gibi), RTX 4060'ta ~50 dk. En iyi doğrulama mAP50
0,787. Fark: CNN her epoch'ta yeni rastgele hava görüyor, YOLO11n'de her görüntünün tek sabit havalı kopyası var.

Not: Ultralytics'in genel ayarındaki `runs_dir` başka bir projeye işaret ettiği için ilk çıktı oraya yazıldı; buraya
taşındı (`runs/yolo/yolo11n_hava`). Eğitimde `project=` tam yol verilmeli.

| Koşul | YOLO11n temiz → kötü hava eğitimli (duyarlılık) | YA / kare |
|---|---|---|
| temiz | 0,884 → 0,844 | 0,026 → 0,062 |
| sis 1 / 2 / 3 | 0,867 / 0,829 / 0,696 → 0,845 / 0,834 / 0,795 | → 0,11 / 0,14 / 0,12 |
| gece 1 / 2 / 3 | 0,756 / 0,155 / 0,000 → 0,814 / 0,755 / 0,470 | → 0,06 / 0,00 / 0,00 |
| yağmur 1 / 2 / 3 | 0,860 / 0,837 / 0,810 → 0,825 / 0,805 / 0,778 | → 0,05 / 0,02 / 0,02 |
| kar 1 / 2 / 3 | 0,730 / 0,539 / 0,315 → 0,770 / 0,736 / 0,678 | → 0,01 / 0,02 / 0,00 |
| bina / ağaç önü (temiz) | 0,735 → 0,639 | |

Temiz kümelerde: DUT test 0,908 → 0,904 (YA / görüntü 0,036 → 0,044); Mendeley 0,946 → 0,961; takip videoları
(zamansal 3/5) 0,774 → 0,732 (IoU ≥ 0,5 0,679 → 0,633), YA 0,089 → 0,141; FBD kuş videoları 0 → 0 / dk.

Sonuç: adil koşulda gece, kar ve yağmurda YOLO11n bizim nihai sistemden önde (gece-3: 0,470 / 0,180; kar-3: 0,678 /
0,551). Önceki "gecede ve yoğun karda bizim sistem önde" bulgusu YOLO11n'nin kötü hava görmeden eğitilmesinden
kaynaklanıyordu. Bizim sistem önde kalanlar: yoğun sis (0,850 / 0,795), bina / ağaç önü (0,770 / 0,639), sabit kameralı
takip videoları (0,856 / 0,732), model boyutu (0,59 / 5,3 MB) ve tek iş parçacığında hız (33 / 20 FPS).

## Melez mod: bizim sistem + YOLO11n (`src/drone/hybrid.py`)

Neden: adil karşılaştırmada iki sistemin güçlü yanları farklı çıktı. YOLO11n tek karede, gece / kar / yağmurda önde;
bizim sistem kare farkıyla sabit kamerada ve bina / ağaç önünde önde. İki sistemin tespitleri kare başına birleştirilir,
ardından aynı hareket koşulu ve zamansal doğrulama:

- eşleşen (gevşek kural: IoU > 0,1 ya da merkez içeride, boyut oranı ≤ 4) tespitler tek tespit: kutu YOLO11n'ninki
  (daha isabetli), puan ikisinin büyüğü, kaynak "ikisi"
- yalnız YOLO11n'nin bulduğu: olduğu gibi (güven ≥ 0,25)
- yalnız bizim sistemin bulduğu: CNN drone olasılığı ≥ `ours_only_min` ise

Sistemler: bizim = `models/cnn3mb_tumhava` + `configs/tum_hava.yaml` (uyarlama, kota 8); YOLO11n = kötü hava eğitimli
(`runs/yolo/yolo11n_hava`).

### `ours_only_min` seçimi (ayar videoları video09, 11, 14)

| ours_only_min | temiz duyarlılık / YA kare | gece-2 | kar-2 |
|---|---|---|---|
| yok | 0,989 / 0,097 | 0,817 / 0,015 | 0,975 / 0,067 |
| 0,9 | 0,989 / 0,060 | 0,817 / 0,015 | 0,975 / 0,027 |
| 0,97 | 0,989 / 0,055 | 0,808 / 0,013 | 0,975 / 0,018 |

0,9 duyarlılık kaybı olmadan yanlış alarmı düşürüyor; 0,97 gece duyarlılığını biraz düşürüyor → 0,9.

### Test sonuçları

| Koşul (duyarlılık) | Bizim, nihai | YOLO11n hava | Melez, eşiksiz | Melez, 0,9 |
|---|---|---|---|---|
| temiz (karmaşık) | 0,821 (0,770) | 0,844 (0,639) | 0,951 (0,896) | 0,921 (0,824) |
| sis 1 / 2 / 3 | 0,819 / 0,734 / 0,850 | 0,845 / 0,834 / 0,795 | 0,945 / 0,921 / 0,924 | 0,921 / 0,886 / 0,865 |
| gece 1 / 2 / 3 | 0,785 / 0,626 / 0,180 | 0,814 / 0,755 / 0,470 | 0,877 / 0,782 / 0,508 | 0,877 / 0,782 / 0,508 |
| yağmur 1 / 2 / 3 | 0,606 / 0,590 / 0,566 | 0,825 / 0,805 / 0,778 | 0,826 / 0,806 / 0,780 | 0,826 / 0,806 / 0,779 |
| kar 1 / 2 / 3 | 0,579 / 0,592 / 0,551 | 0,770 / 0,736 / 0,678 | 0,779 / 0,753 / 0,713 | 0,776 / 0,749 / 0,701 |
| YA / kare, temiz | 0,231 | 0,062 | 0,291 | 0,181 |

| Küme | YOLO11n hava | Melez, eşiksiz | Melez, 0,9 |
|---|---|---|---|
| Takip videoları (3/5): duyarlılık / IoU ≥ 0,5 / YA kare | 0,732 / 0,633 / 0,141 | 0,927 / 0,783 / 0,301 | 0,894 / 0,757 / 0,207 |
| FBD kuş videoları: drone YA | 0 / dk | 38,2 / dk | 7,3 / dk |
| DUT test: duyarlılık / YA görüntü | 0,904 / 0,044 | 0,910 / 0,553 | 0,910 / 0,259 |
| Mendeley: duyarlılık / kuşa drone | 0,961 / %0,6 | 0,998 / %14,7 | 0,992 / %2,9 |

Bizim nihai sistem (aynı model ve ayar): takip videoları 0,834 / 0,703 / 0,160, FBD 38,2 / dk, Mendeley kuşa drone %14,1.

Not: bu bölümdeki bizim sistem ve melez sayıları boyuta duyarlı birleştirmeden önce ölçüldü; güncel değerler
"Düşük kaliteli kamera ve zayıf donanım" bölümünde (bizim sistem temizde 0,821 → 0,901, siste ve takip videolarında da
yükseldi; melez neredeyse aynı).

Gözlemler:

- Gece, yağmur ve karda melez ≈ YOLO11n (+0,00–0,03): bu koşullarda bizim sistemin bulup YOLO11n'nin kaçırdığı drone az.
  Kazanç temiz, sis, bina / ağaç önü ve sabit kameralı takip videolarında.
- Eşik (0,9) bina / ağaç önündeki kazancın bir kısmını geri veriyor (karmaşık 0,896 → 0,824) ama kuş videolarındaki
  yanlış alarmı 5 kat azaltıyor (38,2 → 7,3 / dk).
- Melez yanlış alarmı yine YOLO11n'den yüksek (temiz 0,18 / 0,06 kare başına).

### Hız (640×480, `scripts/bench_pipeline.py --hybrid`)

| | Bizim | YOLO11n | Melez |
|---|---|---|---|
| CPU (4 iş parçacığı) | 22 ms (45 FPS) | 24 ms | 47 ms (21,5 FPS) |
| YOLO11n GPU'da (RTX 4060) | 20 ms (51 FPS) | 11 ms | 31 ms (32,4 FPS) |

YOLO11n PyTorch ile çalışıyor (ONNX değil); iki model aynı iş parçacığında art arda. Melez CPU'da bizim sistemin ~2,1,
GPU'lu YOLO11n'yle ~1,6 katı süre alıyor; yalnız CPU'da da 15 FPS hedefini geçiyor.
İlk ölçüm bilgisayar ~4 kat yavaş çalışırken alınmıştı (melezsiz ölçüm de 12 FPS veriyordu); makine normale dönünce
yeniden ölçüldü (yukarıdaki değerler).

Hata ve düzeltme: Ultralytics içe aktarılırken `cv2.setNumThreads(0)` çağırıyor; melez modda bizim hattın OpenCV
iş parçacıkları kapanıyor, CNN süresi ~3 kat uzuyordu (yavaş oturumda 31 → 88 ms). `YoloDetector` artık eski değeri geri yüklüyor.

Karar: ana sistem bizimki (düşük donanım, 0,59 MB, CPU'da hızlı); melez isteğe bağlı (`gcs.py --hybrid`,
`ours_only_min` 0,9) ve ekran kartlı ya da güçlü işlemcili bir yer istasyonu için. Yer kontrol istasyonunda her tespitin kaynağı (bizim sistem /
YOLO11n / ikisi de) hedef panelinde gösterilir.

## CNN kalibrasyonu: "ne kadar emin?" (`scripts/calibration.py`)

CNN her aday için üç olasılık verir (drone / kuş / arka plan, toplam 1). Soru: "%90 drone" dediği kırpıntıların
gerçekten %90'ı drone mu? Kırpıntı test seti (13.411), T ve izotonik eşleme doğrulama setinde (13.748) seçildi.

| Model | T | Doğruluk | NLL ham → T | ECE ham → T | Drone ECE ham → T → izotonik |
|---|---|---|---|---|---|
| cnn3mb | 1,19 | 0,905 | 0,307 → 0,280 | 0,047 → 0,036 | 0,026 → 0,028 → 0,015 |
| cnn3mb_tumhava | 1,13 | 0,912 | 0,315 → 0,296 | 0,035 → 0,027 | 0,033 → 0,035 → 0,010 |

- ECE düşük görünüyor çünkü kırpıntıların çoğu ~0 ya da ~1 olasılıkta ve doğru. Ama **ara değerlerde model fazla emin**:
  ham drone olasılığı 0,75 olan kırpıntıların gerçekte ~%45–50'si drone (`docs/figures/kalibrasyon.png`).
- Sıcaklık ölçekleme (tek T, tüm sınıflar) genel ECE'yi iyileştiriyor ama drone eğrisini düzeltmiyor. Drone olasılığına
  özel **izotonik regresyon** (PAV, numpy ile; ek kütüphane yok) drone ECE'yi 0,033 → 0,010'a indiriyor.
  Örnek eşleme (tüm hava): ham 0,75 → %48, 0,98 → %93.
- Kullanım: `models/<model>/calibration.json` (T + izotonik düğümler). Yer kontrol istasyonunun hedef panelinde
  kalibre üç olasılık gösterilir (`drone %48 · kuş %10 · arka plan %42`). Tespit eşikleri (0,5, gece 0,9) ham olasılığa
  uygulanmaya devam eder; ölçülen sonuçların hepsi ham olasılıkla.
- Ham 0,55 drone / 0,40 kuş olan bir aday kalibre edilince kuş %59 / drone %33 olur: sistem ham eşikle drone der ama
  kalibre olasılık kuşu daha olası bulur. Bu, gösterilmesi gereken gerçek bir belirsizlik.
- Sınır: kırpıntı setinin sınıf oranları (drone %20, kuş %13, arka plan %66) videodaki adaylarınkinden farklı
  (çoğu arka plan); kalibrasyon kırpıntı düzeyinde.

## Kötü hava ve gece (hocanın sorusu üzerine)

Soru: sistem yağmurda, karda, siste ve gece çalışır mı? Kullanılan üç veri setinin hepsi gündüz, açık / bulutlu havada
çekildi; yerden çekilmiş, açık lisanslı yağmurlu / karlı / sisli drone videosu bulunamadı (Pexels ve Pixabay'de 35 arama;
listedeki "kötü hava drone" veri setlerinin çoğu drone'dan aşağıya çekilmiş araç görüntüleri, FDD ise yapay sisli).
Bu yüzden ölçüm yapay hava ile yapıldı.

### Yöntem

- `src/drone/weather.py`: sis (atmosferik saçılma modeli, derinlik üstte büyük), gece (gama + kazanç, Gauss sensör
  gürültüsü), yağmur (her karede yeni eğik çizgiler, kontrast kaybı), kar (kareler arasında düşen / savrulan kalıcı
  tanecikler, yoğunda pus). 3 şiddet, tohumlu (aynı tohum = aynı sonuç). 1080p'de kare başına 8–80 ms.
- `scripts/eval_weather.py`: DUT takip videoları video03, 05, 13, 16, 19, 20 (her biri ilk 200 kare, toplam 1100 drone),
  hareket koşulu + zamansal 3/5. Ölçüt: aday yakalama, duyarlılık (sade / karmaşık ayrı), kare başına yanlış alarm.

### Başlangıç (cnn3mb, uyarlama yok)

| Koşul | Aday yakalama | Duyarlılık | Sade | Karmaşık | YA / kare |
|---|---|---|---|---|---|
| temiz | 0,787 | 0,655 | 0,869 | 0,359 | 0,103 |
| sis 1 / 2 / 3 | 0,786 / 0,785 / 0,789 | 0,718 / 0,682 / 0,571 | 0,902 / 0,909 / 0,842 | 0,463 / 0,365 / 0,193 | 0,14 / 0,18 / 0,11 |
| gece 1 / 2 / 3 | 0,721 / 0,667 / 0,691 | 0,655 / 0,355 / 0,000 | 0,909 / 0,502 / 0,000 | 0,302 / 0,152 / 0,000 | 0,05 / 0,07 / 0,00 |
| yağmur 1 / 2 / 3 | 0,564 / 0,576 / 0,610 | 0,474 / 0,484 / 0,436 | 0,803 / 0,820 / 0,720 | 0,015 / 0,015 / 0,041 | 0,13 / 0,13 / 0,21 |
| kar 1 / 2 / 3 | 0,515 / 0,491 / 0,492 | 0,439 / 0,415 / 0,413 | 0,753 / 0,713 / 0,705 | 0,002 / 0,002 / 0,007 | 0,14 / 0,20 / 0,15 |

- Sis bozmuyor, hatta hafif siste duyarlılık artıyor: sigma eşiği görüntünün kendi istatistiğinden hesaplandığı için
  bütün kontrast birlikte düşünce eşik de düşüyor; sis bina / ağaç kenarlarının da kontrastını azaltıp kotayı boşaltıyor.
- Gece: aday yakalama %67–72'de kalıyor ama duyarlılık sıfıra iniyor. Darboğaz CNN: karanlık, gürültülü kırpıntıyı
  hiç görmemiş.
- Yağmur / kar: tanecikler 20 adaylık kotayı dolduruyor, aday yakalama %79'dan %49–61'e düşüyor; bina / ağaç önündeki
  drone'lar tamamen kayboluyor.

### Denenenler ve sonuçları

| Deneme | Sonuç |
|---|---|
| Görüş uyarlaması, yağış: zamansal minimum min(I_t, I_{t-1}) + yalnız black-hat | hafif / orta kar ve yağmurda +11–19 puan (kar-2: 0,415 → 0,604; karmaşık 0,00 → 0,25) |
| Görüş uyarlaması, gece: medyan 5 + CLAHE | **zararlı** (gece-2: 0,355 → 0,183; CLAHE gürültüyü büyütüyor) → kapalı |
| Görüş uyarlaması, sis: CLAHE | **zararlı** (sis-3: 0,571 → 0,526) → kapalı |
| CNN'i hava artırmasıyla **sıfırdan** eğitmek (`cnn_weather.yaml`, %50 artırma) | gece-2: 0,355 → 0,602 ama temiz test drone F1 0,905 → 0,875 (H3 altı; eşik ayarı da kurtarmadı: 0,87–0,88) → kullanılmadı |
| CNN'i cnn3mb'den **ince ayar** (`cnn_weather_ft.yaml`, %30 artırma, lr 3e-4, 14 epoch) | temiz test drone F1 0,9047 (önceki 0,9046), kuş F1 0,754 → 0,777; gece-2: 0,622, gece-3: 0,347 ama gecede YA 0,28–0,46 |
| Gece eşiği (gece algılanınca CNN eşiği), ayar videoları 09, 11, 14'te seçildi | 0,5 / 0,7 / 0,8 / 0,9 → yoğun gecede YA 0,81 / 0,45 / 0,23 / **0,08**, duyarlılık 0,61 → 0,57 → **0,9 seçildi** |

Koşul tahmini (ham görüntü, 320 px): parlaklık medyanı < 75 → gece (yapay gecede %100 doğru); yer değiştiren küçük parlak
leke sayısının 9 karelik medyanı > 150 / Mpx → yağış (~%55 doğru: gökyüzü ağırlıklı videolarda beyaz tanecik açık
gökyüzünde seçilmiyor; hareketli kamerada temiz hava da yağış sanılabiliyor, ör. video01); kontrast (p99 − p1) < 150
ve parlaklık > 90 → sis. Gürültü tahmini (Immerkær) kar tanelerinden de yükseldiği için karar ölçütü olarak bırakıldı.

### Nihai: models/cnn3mb_tumhava + configs/tum_hava.yaml (uyarlama açık, gece eşiği 0,9)

| Koşul | Duyarlılık: başlangıç → nihai | YOLO11n | YA / kare: başlangıç → nihai | YOLO11n |
|---|---|---|---|---|
| temiz | 0,655 → 0,641 | 0,884 | 0,103 → 0,169 | 0,026 |
| sis 1 / 2 / 3 | 0,718 / 0,682 / 0,571 → 0,675 / 0,698 / 0,731 | 0,867 / 0,829 / 0,696 | → 0,18 / 0,16 / 0,15 | 0,08 / 0,08 / 0,06 |
| gece 1 / 2 / 3 | 0,655 / 0,355 / 0,000 → 0,674 / 0,599 / 0,177 | 0,756 / 0,155 / 0,000 | → 0,12 / 0,11 / 0,10 | 0,00 |
| yağmur 1 / 2 / 3 | 0,474 / 0,484 / 0,436 → 0,590 / 0,576 / 0,422 | 0,860 / 0,837 / 0,810 | → 0,19 / 0,18 / 0,25 | 0,01 |
| kar 1 / 2 / 3 | 0,439 / 0,415 / 0,413 → 0,577 / 0,582 / 0,433 | 0,730 / 0,539 / 0,315 | → 0,16 / 0,18 / 0,14 | 0,09 / 0,06 / 0,03 |

- YOLO11n temiz havada, sisin çoğunda, yağmurda ve hafif karda önde; **orta / yoğun gecede ve orta / yoğun karda**
  nihai sistem önde. YOLO11n de gecede çöküyor (0,155 / 0,000) ve yoğun karda düşüyor (0,315).
  (Bu karşılaştırmada YOLO11n kötü hava görmeden eğitilmişti. Adil karşılaştırmada, YOLO11n de kötü havayla
  eğitilince, gece / kar / yağmurda YOLO11n önde: bkz. "YOLO11n'yi de kötü havayla eğitmek".)
- Temiz havadaki bedel (tüm hava CNN'i, uyarlama kapalı, `eval_e2e.py`): DUT test duyarlılığı 0,553 → 0,555, görüntü
  başına YA 0,399 → 0,515; takip videoları (hareket + zamansal) duyarlılık 0,650 → 0,636, YA 0,096 → 0,119; FBD kuş
  videolarında YA 34,7 → 29,3 / dk. Bu yüzden iki model birlikte tutuldu: raporun H2–H4 sayıları cnn3mb ile, demo ve
  yer kontrol istasyonu tüm hava modeliyle.
- Hız (640×480, CPU): temiz hava ayarı 50,2 / 31,7 FPS, tüm hava ayarı 46,0 / 30,1 FPS (4 / 1 iş parçacığı; uyarlama
  kare başına ~1,7 ms). Önceki ölçüm 48,2 / 33,2 idi; ölçümden ölçüme ±2 FPS oynuyor. Gece videosunda (1080p) aday
  aşaması gürültüden çok bileşen ürettiği için iki ayarda da ~18 FPS.

### Gerçek videolar (Pexels, etiketsiz, `scripts/eval_real_videos.py`)

Kaynaklar `data/raw/pexels/KAYNAKLAR.md` (Pexels lisansı: yeniden dağıtılamaz, depoya eklenmedi). Onaylı tespit bulunan
karelerin oranı (drone her karede görünüyor):

| Video | cnn3mb (uyarlama yok) | Tüm hava (eşik 0,5, gece eşiği yok) | Nihai (gece eşiği 0,9) |
|---|---|---|---|
| 3 bulutlu, küçük drone | %92–99 | %92–99 | %92–99 |
| karla kaplı zemin (kar yağmıyor) | %96 | %94 | %94 |
| dikey akşam | %99 (kare başına ~4 onaylı: küçük bulutlar da drone sanılıyor) | %99 (~2,2) | %99 (~2,2) |
| gün batımı, yakın ve büyük drone | %51 | %19 | %19 |
| **gece, LED ışıklı drone** | **%0** | **%20** (bazı yanlış alarmlarla) | **%0** |

Gerçek gece videosunda drone 0,59–0,78 olasılıkla görülüyor; 0,9 gece eşiği bunu eliyor. Yapay gece (karartılmış gündüz)
gerçek geceyi (siyah gökyüzünde ışıklı drone) temsil etmiyor. Gece için doğru çözüm termal kamera: termal görüntüde drone
soğuk gökyüzünde sıcak bir leke olarak görünür ve top-hat tabanlı aday üretici buna doğrudan uygundur. Aday veri seti:
Anti-UAV (eşleştirilmiş termal + görünür, https://github.com/ZhaoJ9014/Anti-UAV; proje MIT, veri setinin lisansı ayrıca
belirtilmemiş). İndirilmedi.

### Sunum için

Yer kontrol istasyonunda "Yapay hava (test)" ile açık bir videoya canlı kar / yağmur / sis / gece eklenip görüş koşulunun
algılanması ve sistemin tepkisi gösterilebilir (gerçek hava olmadığı belirtilmeli).

## Düşük kaliteli kamera ve zayıf donanım (hocanın sorusu üzerine)

Soru: sistem güvenlik kamerası, bilgisayar kamerası ve düşük donanımlı bir bilgisayarla da çalışır mı? Elimizdeki
videolar iyi kameralarla 720p / 1080p çekildi; ucuz kameraların tipik bozulmaları aynı videolara yapay olarak eklendi
(`src/drone/camera.py`, kötü hava testiyle aynı yaklaşım: DUT takip test videoları, 6 video, 1100 kare, tohumlu).

### Yöntem

| Bozulma | Şiddet 1 / 2 / 3 | Neyi benzetiyor |
|---|---|---|
| JPEG sıkıştırma | kalite 40 / 20 / 10 | güvenlik kamerası akışındaki blok bozulması (H.264'ün kareler arası etkisi benzetilmez) |
| Düşük çözünürlük | 480p / 360p / 240p (INTER_AREA ile küçültme) | ucuz algılayıcı, güvenlik kamerasının alt akışı |
| Hareket bulanıklığı | 7 / 13 / 21 px (1920 px genişliğe göre, video boyunca sabit rastgele yön) | uzun pozlama, titreşim |
| Algılayıcı gürültüsü | Gauss, std 4 / 8 / 14 gri düzey | ucuz algılayıcı |
| Düşük kare hızı | her 2. / 3. / 5. kare (12,5 / 8,3 / 5 kare/sn) | ağ kamerası, yavaş bilgisayar |

Profiller birkaç bozulmayı birlikte uygular: **web kamerası** = 720p, JPEG 60, bulanıklık 5 px, gürültü 3, tam kare hızı;
**güvenlik kamerası** = 360p alt akış, JPEG 20, bulanıklık 7 px, gürültü 6, 12,5 kare/sn. Sıra gerçek kameradaki gibi:
bulanıklık → çözünürlük → gürültü → sıkıştırma. Küçük kare sisteme kendi boyutunda verilir (gerçek düşük çözünürlüklü
kamerada olduğu gibi); değerlendirme tespit kutularını ilk boyuta ölçekleyip etiketle karşılaştırır. Düşük kare hızında
yalnız tutulan kareler işlenir ve değerlendirilir. Yer kontrol istasyonunda "Yapay hava / kamera (test)" menüsünde "Web
kamerası" ve "Güvenlik kamerası" seçenekleri aynı benzetimi canlı uygular.

### Bulunan hata: büyük yanlış kutu küçük drone'u yutuyor

İlk ölçümde 360p'de bizim sistemin duyarlılığı 0,696'ya düştü; aday aşaması drone'ların %96'sını yakaladığı hâlde.
Kare kare izlemede (video13) sebep görüldü: drone'un yakınında bir bina / bulut parçası da CNN'den 0,55–0,81 drone
olasılığı alıyor (141×148 px), birleştirme (`merge_detections`, %50 pay) iki kutuyu 200×206 px'lik tek kutuya
çeviriyor ve bu kutu 20×10 px'lik drone'la eşleşmiyor. Aynı şey tam çözünürlükte de (özellikle siste) oluyormuş.

Düzeltme, **boyuta duyarlı birleştirme** (`merge.max_area_ratio: 16`, `configs/tum_hava.yaml`): alanları 16 kattan çok
farklı iki tespit birleşmez. İstisna: küçük kutu büyüğün içindeyse ve kısa kenarı işleme ölçeğinde en az 24 px ise (CNN
kırpıntısının alt sınırı) birleşir; yakın çekim drone'un pervanesi / gövde parçası böyle. Bu istisna olmadan Mendeley'deki
yakın çekim drone'lar parçalara ayrılıyordu; istisna küçük hedefler için de açılınca siste uzak drone yeniden yutuldu
(orta sis 0,915 → 0,770), bu yüzden alt sınır var.

Denenip bırakılan: dar kareyi 960×540'a büyütmek (`preprocess.upscale`, tüm piksel ayarları 960 px genişlik için
seçilmişti). Birleştirme düzeltmesinden sonra düşük çözünürlükte duyarlılığa katkısı yok (360p: büyütmeli 0,880,
büyütmesiz 0,898; güvenlik kamerası 0,676 / 0,693), ama 360p'de kareyi 2,5 kat yavaş işliyor → kapalı (seçenek kodda
duruyor). İlk denemede 640×640 Mendeley görüntülerini de 960×960'a büyütüp yakın çekim drone'ları alan sınırının
dışına itiyordu (duyarlılık 0,880 → 0,763); büyütme, kare 960×540 kutusuna sığana kadar olacak şekilde sınırlandı.
Yine denenip bırakılan: aday aşamasında `max_area`'yı kareyle ölçeklemek (360p'yi düzeltti, 240p'de birleştirme
zinciri oluşturdu).

### Düzeltmenin diğer sonuçlara etkisi

`configs/tum_hava.yaml` değiştiği için tüm hava sistemiyle ölçülen her şey yeniden ölçüldü. `configs/default.yaml`'da
sınır yok (raporun H1–H4 tabloları değişmez; sentetik test, H2 ve H4 yeniden çalıştırıldı, sonuçlar aynı).

| Bizim sistem (tüm hava CNN + `configs/tum_hava.yaml`) | Önce | Sonra |
|---|---|---|
| Kötü hava testi, temiz: duyarlılık (bina / ağaç önü) / YA kare | 0,821 (0,770) / 0,231 | **0,901 (0,822)** / 0,266 |
| Sis 1 / 2 / 3 | 0,819 / 0,734 / 0,850 | **0,909 / 0,915 / 0,892** |
| Gece 1 / 2 / 3 | 0,785 / 0,626 / 0,180 | 0,792 / 0,627 / 0,180 |
| Yağmur 1 / 2 / 3 | 0,606 / 0,590 / 0,566 | **0,657 / 0,641 / 0,623** |
| Kar 1 / 2 / 3 | 0,579 / 0,592 / 0,551 | **0,635 / 0,648 / 0,605** |
| Takip videoları (3/5): duyarlılık / IoU ≥ 0,5 / YA kare | 0,840 / 0,708 / 0,175 | **0,884 / 0,746** / 0,197 |
| FBD kuş videoları: drone YA | 36,6 / dk | 36,9 / dk |
| DUT test: duyarlılık / YA görüntü | 0,554 / 0,472 | 0,568 / 0,546 |
| Mendeley: duyarlılık / kuşa drone | 0,880 / %14,1 | 0,882 / %13,5 |

("Önce" sütunu aynı kodla yeniden ölçüldü; takip videolarında eski kayıt 0,834 / 0,703 / 0,160, FBD 38,2 / dk idi, fark
çok iş parçacıklı işlemenin küçük belirsizliği.)

Mendeley'de görüntü başına yanlış alarm 0,82'den 3,57'ye çıkıyor ama önceki sayı yanıltıcıydı: sınırsız birleştirme
yakın çekim drone ile çevresindeki her şeyi zincirleme tek kutuda topluyordu (ör. 320×80 px'lik drone için 640×552 px'lik
kutu: tek "tespit", hem drone'u hem arka planı kapsıyor). Şimdi parçalar ayrı sayılıyor.

Melez (0,9) neredeyse aynı: temiz 0,921 (YA 0,181 → 0,162), sis 0,921 / 0,886 / 0,865 → 0,926 / 0,918 / 0,879, gece /
yağmur / kar ±0,002, takip videoları 0,894 / 0,757 / 0,209, FBD 7,3 / dk, DUT 0,910 (YA 0,259 → 0,281), Mendeley 0,992
(kuşa drone %2,9 → %1,3).

### Kamera sonuçları (duyarlılık; DUT takip test videoları, zamansal doğrulama yok)

![Düşük kaliteli kamerada duyarlılık](figures/kamera.png)

| Koşul | Bizim (tüm hava) | YOLO11n (kötü hava eğitimli) | Melez (0,9) |
|---|---|---|---|
| Temiz (1080p / 720p) | 0,901 | 0,844 | **0,921** |
| JPEG kalite 40 / 20 / 10 | 0,875 / 0,857 / 0,707 | 0,822 / 0,799 / 0,732 | **0,910 / 0,885 / 0,772** |
| Çözünürlük 480p / 360p / 240p | 0,895 / 0,898 / 0,873 | 0,862 / 0,865 / 0,796 | **0,938 / 0,942 / 0,897** |
| Hareket bulanıklığı 7 / 13 / 21 px | 0,889 / **0,855 / 0,755** | 0,831 / 0,720 / 0,615 | **0,927** / 0,852 / 0,726 |
| Gürültü std 4 / 8 / 14 | 0,913 / 0,890 / 0,865 | 0,834 / 0,810 / 0,765 | **0,935 / 0,915 / 0,891** |
| Kare hızı 12,5 / 8,3 / 5 | 0,880 / 0,854 / **0,768** | 0,824 / 0,802 / 0,691 | **0,887 / 0,862** / 0,736 |
| Web kamerası profili | 0,880 | 0,830 | **0,921** |
| Güvenlik kamerası profili | 0,693 | 0,707 | **0,742** |
| YA / kare: temiz, gürültü 14, güvenlik kamerası | 0,27 / 0,57 / 0,45 | 0,06 / 0,01 / 0,02 | 0,16 / 0,23 / 0,20 |

![Bozulmaların bir drone üzerindeki görünümü (video13, 192×120 px'lik kesit)](figures/kamera_ornek.png)

Gözlemler:

- Web kamerası kalitesi sorun değil: üç sistem de temiz videoya yakın (bizim 0,901 → 0,880).
- Çözünürlük 240p'ye kadar bizim sistemde neredeyse etkisiz (0,873): drone birkaç piksele inse de kare farkı ve top-hat
  onu buluyor. YOLO11n 240p'de 0,796'ya düşüyor.
- Bizim sistem bulanıklığa ve gürültüye YOLO11n'den dayanıklı (21 px bulanıklık: 0,755 / 0,615; gürültü 14: 0,865 /
  0,765). Bedeli yanlış alarm: gürültü 14'te kare başına 0,57 (temizde 0,27).
- En zor koşullar yoğun JPEG (kalite 10: 0,707) ve güvenlik kamerası profili (0,693): bloklanma drone'u da arka planı da
  8×8 bloklara çeviriyor. Burada YOLO11n biraz önde, melez en iyi (0,742).
- Düşük kare hızı (5 kare/sn) iki sistemi de düşürüyor (0,768 / 0,691): kare farkında drone daha çok yer değiştiriyor ve
  hareket oranı / hareket kotası daha az işe yarıyor.
- Güvenlik kamerası profilinde görüş modülü karelerin %48'inde yanlışlıkla "yağış" algılıyor (gürültü + bloklanma
  tanecik gibi görünüyor; temiz videolarda %12). Uyarlama kapatılınca duyarlılık neredeyse aynı (0,700), yanlış alarm
  daha yüksek (0,56): yanlış algı zarar vermiyor ama görüş göstergesi bu kamerada güvenilir değil.

### Zayıf donanım: hız (`scripts/bench_pipeline.py`, OpenCV DNN, video13 + video04, 300 kare)

İşlemci: Intel Core i7-13620H (dizüstü). "1 iş parçacığı" zayıf bir bilgisayarın / tek çekirdeğin yaklaşık karşılığı
(Raspberry Pi gibi ARM kartlarda ölçülmedi; tek çekirdek hızı bundan birkaç kat düşük olabilir).

| Giriş (tüm hava ayarı) | İşlenen boyut | 4 iş parçacığı | 1 iş parçacığı |
|---|---|---|---|
| 426×240 | 426×240 | 11,0 ms (91 FPS) | 21,6 ms (46 FPS) |
| 640×360 (güvenlik kamerası alt akışı) | 640×360 | 14,2 ms (71 FPS) | 25,7 ms (39 FPS) |
| 640×480 (web kamerası) | 640×480 | 19,2 ms (52 FPS) | 30,1 ms (33 FPS) |
| 1280×720 ve üstü | 960×540 | 49,6 ms (20 FPS) | 63,3 ms (16 FPS) |
| 1280×720, `--set preprocess.resize_width=640` | 640×360 | 16,2 ms (62 FPS) | 26,8 ms (37 FPS) |

(Karşılaştırma: `configs/default.yaml` 640×480'de 20,0 ms / 30,9 ms, 1280×720'de 64,3 ms / 78,0 ms. Büyütme açıkken
640×360 girişte 47,8 ms / 60,6 ms idi.)

- Düşük çözünürlüklü kameralar hız açısından en kolay durum: kare küçük olduğu için tek iş parçacığında bile 33–46 FPS.
- Zor olan yüksek çözünürlüklü kaynak: 720p / 1080p kare 960×540'ta işleniyor ve aday aşaması (piramitte top-hat, kare
  farkı, gökyüzü maskesi) kare başına ~41–45 ms sürüyor. CNN süresi aday sayısına bağlı, boyuta değil (~5 / 16 ms).
- Zayıf donanım için hızlı ayar: `preprocess.resize_width: 640`. 720p kaynakta tek iş parçacığında 16 → 37 FPS;
  bedeli duyarlılık: temiz 0,901 → 0,883, web kamerası 0,880 → 0,825 (piksel ayarları 960 için seçildi, küçük
  drone 640'ta birkaç piksele iniyor).
- Melez mod zayıf donanıma uygun değil (CPU'da 640×480'de 21 FPS, iki model).

Sınırlar: bozulmalar yapay; gerçek bir güvenlik kamerası ya da web kamerasıyla çekilmiş etiketli drone videosunda
ölçülmedi. JPEG, H.264'ün yalnız kare içi bloklanmasına yaklaşıyor (kareler arası tahmin hataları, hareketli bölgede
bulanıklaşma benzetilmedi). Kamera hızı ve donanım sonuçları tek bir dizüstü bilgisayarda.

## Yanlış alarmı azaltma: zor örnekler ve kurallar (6–17 Aralık)

Melezin fazladan alarmlarının çoğu bizim CNN'in tek başına verdiği tespitlerden, kalanı YOLO11n'nin sabit nesnelere ve
kuş sürülerine verdiği kutulardan geliyordu.

**CNN'in iki tur ince ayarı.** Oda ve yüz kayıtlarında CNN gözbebeğini drone sanıyordu (arka plan sınıfı yalnız dış
mekândandı): oda kayıtlarından zor negatif kırpıntılarla `models/cnn3mb_negatif` eğitildi. Sonra eğitim görüntülerindeki
yanlış alarmlar (~3.800 zor negatif, `scripts/mine_hard_negatives.py`) ve ikinci turda kaçırılan drone'lar (1.704 drone,
631 arka plan kırpıntısı) eklenerek `models/cnn3mb_zor2` elde edildi. Demo ve yer kontrol istasyonunun varsayılanı budur.
Bedeli: kırpıntı testinde drone F1 0,905'ten 0,819'a düştü (en çok Mendeley'in yakın çekim drone'larında; melezde
bunları YOLO11n buluyor); H3 sonucu ilk model (`cnn3mb`) içindir.

**Kurallar** (`src/drone/hybrid.py`; hepsi melezde, ayar verisinde seçildi, sonuçlar test verisinde):

| Kural | Ne yapar | Etki |
|---|---|---|
| Kamera hareketi algılama (`camera_motion.py`) | faz korelasyonu; kamera dönerken kare farkı adayları ve yalnız-bizim tespitler kapanır | hareketli kamerada YA 0,259 → 0,022 / kare |
| `StaticFilter` 25/5 | yalnız YOLO'nun bulduğu, son 25 karede 5 kez aynı yerde görülen, içi hareketsiz kutu düşer | takip + FBD YA 0,121 → 0,067, duyarlılık aynı |
| `FlockFilter` det:4 | karede hareket elemesini geçen ≥ 4 aday varsa yalnız-bizim tespitler düşer | kuş videolarında alarmlı kare %13,1 → %3,3 |
| `NightMoverFilter` 25/5 | gecede eşik altında kalan ama yer değiştiren bizim tespitler eklenir | hafif gece, karmaşık 0,607 → 0,646; YA 0,045 → 0,049 |
| Dev kutu sınırı (`max_area` 0,2) | karenin %20'sinden büyük YOLO kutusu atılır (dikey çekimde dallar) | kuş videolarında %5,3 → %1,1; Mendeley 0,973 → 0,926 |
| Aday kutu sınırı (`max_box_frac` 0,25) | karenin %25'inden büyük aday bileşeni atılır | yağmur çizgisi ağından doğan tam kare kutular gider |

Sürü kuralının sınırı: aynı karede 4 ya da daha çok drone varsa bizim bulduklarımız da düşer (böyle veri olmadığı için ölçülemedi).

**Cam arkasından çekim** benzetimi (`src/drone/glass.py`: toz, damla, buğu, yansıma): camdaki leke YOLO11n'de uzak drone gibi
görünüyor (yoğun tozda YA 1,26 / kare); bizim sistem kare farkı sayesinde etkilenmiyor (0,20). `StaticFilter` bunun için de gerekli.

**Kullanılmayan deneme: CNN'e yağmur negatifi öğretmek** (3 deneme). En hafifinde yağmur alarmı neredeyse sıfırlandı ama Mendeley
YA 0,182 → 0,510, temiz havada karmaşık arka plan duyarlılığı 0,846 → 0,798. 64×64 kırpıntıda yağmur çizgisi parçası ile uzak
drone ayırt edilemiyor.

## Gerçek veriyle ve 1280 piksel girişle YOLO11n (17 Aralık)

Yapay gece gerçek geceyi temsil etmediği için YOLO11n'ye gerçek veri eklendi (`scripts/make_yolo_real_dataset.py`): Anti-UAV300
RGB (gündüz ve gece), FRED'in gece / yağmur dizileri, Halmstad'ın uçak ve helikopter videoları (boş etiketli "drone yok" örneği).
13.035 eğitim, 4.310 doğrulama görüntüsü; Anti-UAV test (3.372) ve FRED test (1.697) bölümleri eğitime girmedi. Önce 640 pikselde 50
epoch (`yolo11n_gercek`), sonra 1280 pikselde 20 epoch ince ayar (`yolo11n_gercek_1280`): uzak drone küçültmede kaybolmasın diye.

Veri listesi `data/yolo_gercek_tum.yaml` elle yazılır (`data/` depoda yok); sınıflar 0 drone, 1 bird. `train`: `yolo_hava`, `yolo_negatif`,
`yolo_kus` (üç kez yazılır, az örnekli olduğu için) ve `yolo_gercek` klasörlerinin `images/train`'i; `val`: aynı dört klasörün `images/val`'i.
İlk üçü `make_yolo_weather_dataset.py`, `make_yolo_negative_dataset.py` ve `make_yolo_bird_dataset.py` ile üretilir.

Ayar verisinde (aynı kurallar, güven 0,25, onay 3/5):

| YOLO11n girişi | Yapay hava, duyarlılık | Karmaşık | YA / kare | Anti-UAV gece / gündüz |
|---|---|---|---|---|
| 640 | 0,872 | 0,787 | 0,072 | **0,965** / 0,940 |
| **1280 (seçilen)** | **0,921** | **0,867** | 0,079 | 0,960 / 0,939 |

Denenip kullanılmayanlar: 640 ve 1280 modellerini birlikte çalıştırmak (`DualYolo`), modeli kendi hatalı örneklerinin ağırlığını
artırarak eğitmek (`scripts/make_yolo_hard_examples.py`; YA düştü ama Mendeley duyarlılığı 0,926 → 0,887).

## Yakalama odaklı ayar (19 Aralık)

Hocanın "önemli olan yakalaması" yorumu üzerine drone'u daha sık ve daha erken yakalamak hedeflendi: YOLO11n güveni 0,35 → 0,25, zamansal
onay 3/5 → 2/5. Yanlış alarm kaynağına göre ayrıldı: yalnız bizim bulduğumuz, karenin %5'inden büyük kutularda 258 yanlış alarma
karşı 2 isabet vardı. Bunları atan **düşük güven kapısı** (`LowConfGate`, `bizim:0.05`) eklendi.

| Küme (test) | Güven 0,35, onay 3/5 | Güven 0,25, onay 2/5, kapı |
|---|---|---|
| Takip + FBD: duyarlılık / YA kare | 0,896 / 0,045 | 0,929 / 0,140 |
| FBD kuş videoları: drone alarmı / dk | 0 | 2,2 |
| Hareketli kamera: duyarlılık / YA | 0,851 / 0,015 | 0,883 / 0,028 |
| Anti-UAV gerçek gece / gündüz: duyarlılık | 0,845 / 0,877 | 0,899 / 0,908 |
| FRED gündüz / karanlık (tek görüntü): duyarlılık | 0,360 / 0,258 | 0,432 / 0,328 |
| İlk onay gecikmesi (ayar verisi) | 3,3 kare | 2,3 kare |

## Yakından ikinci bakış (24 Aralık)

`src/drone/second_look.py`: ayar verisinde kaçırılan karelerin üçte ikisinde drone son 10 kare içinde bulunmuştu, yani kopmalar kısa.
İzlenen drone bir karede bulunamazsa beklendiği yerin çevresi (en az 320 piksel) kesilip büyütülerek YOLO'ya yeniden sorulur; kutu ancak
drone gerçekten görülürse (güven ≥ 0,5) eklenir. Kuralların bilerek attığı nesneler geri getirilmez. Yapay hava ortalama duyarlılığı
0,873 → 0,880 (YA 0,140 → 0,148), gerçek gece 0,899 → 0,903 (YA 0,026 → 0,044). Hiç bulunmamış drone'da ve tek görüntüde etkisi yoktur.

## Yağış benzetimi, yağmur alarmı ve hız (24–25 Aralık)

- **Benzetim hatası:** yağmur / kar yoğunluğu çözünürlüğe bağlıydı; 720p kare 1080p'nin yaklaşık üçte biri kadar yağmur alıyordu.
  Katman artık 1920 genişlikte çizilip kareye ölçekleniyor (1080p çıktısı aynı). Ölçüm zorlaştı: yoğun yağmurda YA 0,237 → 0,286. Bu
  tarihten önceki yapay yağmur / kar sayıları (yukarıdaki bölümler dahil) eski benzetimledir, sonrakilerle doğrudan karşılaştırılmaz.
- **Kapı sınırı %5 → %0,5** (`bizim:0.005`): yan yana yağmur çizgileri tek büyük cisim sanılıyordu.

| Küme (test) | Kapı 0,05 | Kapı 0,005 |
|---|---|---|
| Yoğun yağmur: duyarlılık / YA kare | 0,904 / 0,286 | 0,904 / 0,252 |
| 13 koşul ortalaması | 0,880 / 0,155 | 0,880 / 0,152 |
| DUT test (tek görüntü) | 0,932 / 0,135 | 0,931 / 0,105 |
| Mendeley (yakın çekim) | 0,905 / 0,215 | 0,897 / 0,145 |

  Yoğun yağmurda kalan 277 yanlış alarmın 193'ü video16'da (görüntü kenarındaki sabit nesne), 73'ü video05'te (çoğu elde tutulan pervaneli cisim).
- **Hız:** YOLO bizim hatla eş zamanlı çalışıyor, sıradaki kare arka planda hazırlanıyor (`src/drone/parallel.py`). Yer kontrol istasyonunda
  melez 1080p videoda 13 → 22, 720p'de ~24 kare/sn (RTX 4060 dizüstü); 810 karede tespitler eskisiyle birebir aynı. İlk
  karede YOLO'nun yüklenmesi 2–5 sn sürer.

## Güncel melez sonuçları (25 Aralık)

Ayar: `cnn3mb_zor2` + `yolo11n_gercek_1280`, güven 0,25, onay 2/5, kapı `bizim:0.005`, ikinci bakış `320:0.5`
(`python scripts/gcs.py --hybrid` varsayılanı).

| Küme (test) | Duyarlılık | Yanlış alarm |
|---|---|---|
| Takip videoları (6 video, 2100 kare) | 0,930 (IoU ≥ 0,5: 0,827) | 0,140 / kare |
| Hareketli kamera, video01–04 / 05–08 | 0,760 / 0,975 | 0,012 / 0,041 / kare |
| DUT test (tek görüntü) | 0,931 (IoU ≥ 0,5: 0,918) | 0,105 / görüntü |
| Mendeley test (yakın çekim) | 0,897 | 0,145 / görüntü; 312 kuşun 0'ına drone dendi |
| Anti-UAV gerçek gece / gündüz | 0,903 / 0,908 | 0,044 / 0,013 / kare |
| FBD kuş videoları | – | 2,2 / dk |
| Eğitime girmeyen 7 kuş videosu | – | karelerin %2,3'ü |

Yapay hava (6 video, 1100 kare; duyarlılık, parantezde karmaşık arka plan):

| Koşul | Hafif | Orta | Yoğun | YA / kare (hafif / orta / yoğun) |
|---|---|---|---|---|
| Temiz | 0,916 (0,872) | | | 0,121 |
| Sis | 0,898 (0,880) | 0,863 (0,833) | 0,820 (0,791) | 0,115 / 0,101 / 0,145 |
| Gece | 0,911 (0,796) | 0,872 (0,707) | 0,730 (0,498) | 0,168 / 0,269 / 0,208 |
| Yağmur | 0,912 (0,798) | 0,911 (0,793) | 0,904 (0,776) | 0,105 / 0,147 / 0,252 |
| Kar | 0,913 (0,798) | 0,904 (0,776) | 0,889 (0,754) | 0,102 / 0,119 / 0,117 |

En zayıf koşullar: yoğun gece, yoğun sis, 32 pikselden küçük drone (video01–04'te 45 örnekte 0,467), dallar arasındaki kuşlar
(`kustest_dallar`: karelerin %14,8'inde alarm) ve yağmurda sabit nesne alarmı.

## Zayıf yönler için eğitim: kuş, yaprak, gece (25 Aralık, kullanılmadı)

`scripts/make_yolo_weak_dataset.py`: 7.260 yeni görüntü (yapay havada kuş ~2.270, ağaç 1.932, gece / yağış altında karmaşık arka planlı
drone ~3.060) ve unutmaya karşı temel setten 8.848 görüntü. `yolo11n_gercek_1280`'den başlayıp 1280 pikselde 12 epoch (2 saat). Ayrıca iki
modelin ağırlıklarının ortalaması ("karışım", %50; oran drone içermeyen ayar videolarında, teste bakmadan seçildi) denendi.

Eğitimle ortak sahnesi olmayan 7 video (01–06, 20), 13 hava koşulu:

| | Şimdiki | Karışım | Yeni |
|---|---|---|---|
| Duyarlılık, ortalama (karmaşık) | **0,873** (0,763) | 0,863 (0,770) | 0,838 (**0,772**) |
| YA / kare, ortalama | 0,038 | 0,032 | **0,029** |
| Yoğun yağmur: duyarlılık / YA | 0,934 / 0,118 | **0,939** / 0,079 | 0,896 / **0,014** |
| Orta gece: duyarlılık / YA | 0,832 / 0,058 | 0,847 / **0,048** | **0,871** / 0,062 |
| Yoğun gece: duyarlılık / YA | 0,852 / **0,103** | 0,855 / 0,161 | **0,863** / 0,219 |
| Yoğun sis: duyarlılık / YA | **0,727** / 0,048 | 0,694 / 0,008 | 0,671 / **0,004** |

Diğer kümeler:

| | Şimdiki | Karışım | Yeni |
|---|---|---|---|
| Takip videoları (6 video): duyarlılık / YA | 0,930 / 0,140 | **0,932** / 0,120 | 0,930 / **0,085** |
| Video01–04, 16–32 piksellik drone (45 örnek) | **0,467** | 0,244 | 0,022 |
| Mendeley duyarlılığı | **0,897** | 0,889 | 0,786 |
| Anti-UAV gerçek gece duyarlılığı | 0,903 | 0,921 | **0,931** |
| FBD kuş videoları, alarm / dk | **2,2** | 2,5 | 5,1 |
| Eğitime girmeyen 7 kuş videosu, alarmlı kare | **%2,3** | %2,4 | %2,8 |

- Yağmurda yanlış alarm ve gecede yakalama düzeldi; siste, uzaktaki küçük ve yakındaki büyük drone'da yakalama geriledi.
- Kuş sorunu genellenmedi: eğitimdeki sürü videosunda alarm sıfırlandı (yoğun karda 3,06 → 0 / kare), görülmemiş kuş videolarında düzelme yok.
- Yakalama öncelikli olduğu için **şimdiki model korundu.** Zor örneklerle yapılan önceki ince ayarlar da böyle sonuçlanmıştı:
  bir koşul düzelirken başkası geriliyor. Olası nedenler (ayrıca sınanmadı): modelin küçüklüğü ve yeni görüntülerin aynı sahnelerin
  yapay havalı kopyaları olması. Kazanç için daha büyük model ya da gerçekten yeni görüntü gerekir.

## Eğitim ve test sahnelerinin örtüşmesi (DUT)

Yeni modeli denetlerken fark edildi (25 Aralık): DUT'un tespit eğitim bölümü ile test verisi ayrı dosyalardır ama kısmen aynı
**sahnelerden** gelir. Küçültülmüş gri görüntülerin korelasyonuyla ölçüldü:

- Takip videoları **11–19** eğitim görüntüleriyle aynı yerde çekilmiş (en yüksek korelasyon ≥ 0,999, bazı kareler neredeyse aynı); 07 ve 08 benzer
  (0,97). 01–06, 09, 10 ve 20'de böyle bir eşleşme yok. Yapay hava ve takip testindeki 6 videonun 3'ü (13, 16, 19) ve ayar videolarının
  09 ile 10 dışındakiler ortak sahnelidir.
- DUT'un resmi test bölümünde görüntülerin %67'si eğitimdeki bir görüntüyle ≥ 0,95 benzer.

Bölümler veri setinin kendi bölümleridir ve karşılaştırılan sistemlerin hepsi aynı veriyle eğitildi; karşılaştırmalar yine geçerlidir, ama
"test sahneleri hiç görülmedi" denemez. Sonuçlara etkisi:

| DUT test (drone duyarlılığı) | Hepsi (2245) | Ortak sahne (1501) | Farklı sahne (744) |
|---|---|---|---|
| Bizim sistem (`cnn3mb`, H4) | 0,553 | 0,518 | 0,624 |
| YOLO11n (temiz veri, H4) | 0,908 | 0,887 | 0,949 |
| Melez (güncel) | 0,931 | 0,934 | 0,926 |

Farklı sahnelerde sonuç düşmüyor; bizim sistem ve YOLO11n'de yüksek, çünkü oradaki drone'lar daha büyük. Güncel melezin yapay hava
ortalaması da ortak sahnesiz 7 videoda 0,873, standart 6 videoda 0,880. Bu 7 videonun 6'sı hareketli kameralıdır, iki küme bu yüzden
birebir karşılaştırılamaz. Örtüşme asıl **model seçiminde** yanıltıyor: yukarıdaki yeni model ayar videolarında 0,933 → 0,954
görünürken ortak sahnesiz iki ayar videosunda değişmedi (0,961 → 0,962) ve görülmemiş 7 videoda geriledi. Bundan sonra model karşılaştırması
01–06 ve 20 ile yapılmalıdır.

## Melezin parçaları tek başına (26 Aralık, final raporu için)

Melezin kazancı birleştirmeden mi, daha iyi eğitilmiş YOLO11n'den mi geliyor? Güncel iki parça ayrı ayrı, aynı test verisinde, onay 2/5 ile ölçüldü.
YOLO11n tek başına kuralsızdır (kutu sınırı yok). `eval_weather.py`'de `--system yolo` giriş boyutunu 640'a sabitliyordu; `--yolo-imgsz` ve
`--yolo-conf` artık onda da geçerli (varsayılanlar aynı, eski sonuçlar değişmez).

| Küme (test) | Bizim (`cnn3mb_zor2`) | YOLO11n 1280 | Melez |
|---|---|---|---|
| Takip videoları: duyarlılık / IoU ≥ 0,5 / YA kare | 0,861 / 0,732 / 0,064 | 0,899 / 0,796 / 0,278 | **0,930 / 0,827** / 0,140 |
| DUT test (tek görüntü): duyarlılık / YA | 0,541 / 0,405 | **0,936 / 0,055** | 0,931 / 0,105 |
| Mendeley: duyarlılık / YA; kuşa drone | – | **0,963 / 0,132**; 3 / 312 | 0,897 / 0,145; 0 / 312 |
| Anti-UAV gece · gündüz: duyarlılık / YA | – | 0,900 / 0,026 · 0,905 / 0,009 | 0,903 / 0,044 · 0,908 / 0,013 |
| FBD kuş videoları: drone alarmı / dk | 7,0 | **0** | 2,2 |

Yapay hava (duyarlılık / YA kare; hafif · orta · yoğun):

| Koşul | YOLO11n 1280 | Melez |
|---|---|---|
| Temiz | 0,886 / 0,165 | 0,916 / 0,121 |
| Sis 1 · 2 · 3 | 0,865 / 0,158 · 0,845 / 0,151 · 0,805 / 0,193 | 0,898 / 0,115 · 0,863 / 0,101 · 0,820 / 0,145 |
| Gece 1 · 2 · 3 | 0,893 / 0,177 · 0,863 / 0,258 · 0,723 / 0,197 | 0,911 / 0,168 · 0,872 / 0,269 · 0,730 / 0,208 |
| Yağmur 1 · 2 · 3 | 0,911 / 0,180 · 0,905 / 0,198 · 0,889 / 0,231 | 0,912 / 0,105 · 0,911 / 0,147 · 0,904 / 0,252 |
| Kar 1 · 2 · 3 | 0,901 / 0,154 · 0,890 / 0,144 · 0,850 / 0,139 | 0,913 / 0,102 · 0,904 / 0,119 · 0,889 / 0,117 |
| **Ortalama (13 koşul)** | 0,864 / 0,180 | **0,880 / 0,151** |

- Videoda birleştirme yakalamayı artırıp yanlış alarmı yarıya indiriyor. Tek görüntüde ve Anti-UAV'de katkısı yok (tek görüntüde YA artıyor): kazanç hareket bilgisinden.
- Hız: bilgisayar pille çalışırken 640×480'de 17,2 FPS (`cnn3mb_zor2`, 4 iş parçacığı), yer kontrol istasyonunda melez 7–8 kare/sn. Sunumda prize takılmalı.

## Açık konular

- Daha büyük model (YOLO11s, 1280 piksel) ve gerçekten yeni görüntü: gece, yağış ve kuşlu ortamda çekilmiş gerçek videolar.
- 25 Aralık hızlandırmasından sonra web kamerasıyla canlı deneme yapılmadı (canlı kaynak yolu yerel akışla sınandı); gerçek IP kamera hiç denenmedi.
- Yağmurda görüntü kenarındaki sabit nesne alarmı; ağır gecede yanlış alarm; dallar arasındaki kuşlar.
- Aynı anda çok sayıda drone: sürü kuralı bizim tespitleri düşürür, ölçülmedi.
- Hareketli kamerada kare farkı için kamera hareketi telafisi (şimdi kare farkı kapatılıyor).
- Gece için termal kamera ve termal veri.
- Kötü hava ve düşük kaliteli kamera sonuçlarının gerçek videoda doğrulanması; görüş modülünün gürültü ve JPEG
  bloklanmasını yağış sanmasını önlemek; 640 piksel işleme genişliği için ayrı ayar.
