# Gökyüzündeki Küçük İHA'ların Hareket Maskesi ve Hafif CNN ile Tespiti

YZM209 – Sayısal Görüntü İşleme, 2026-2027 Güz · Görkem Ediz Özpekmezci

İki aşamalı, CPU'da gerçek zamanlı çalışan drone tespit sistemi:

1. **Aday üretimi (klasik görüntü işleme):** gri ton → yüzdelik kontrast germe (histogram/CDF) → Gauss filtresi →
   gökyüzü maskesi (Sobel kenar yoğunluğu + Otsu + morfoloji) → yanıt haritaları (3 seviyeli piramitte top-hat/black-hat
   **ve** ardışık kare farkı) → sigma eşikleme → açma/kapama → bağlı bileşenler → NMS → kare başına en çok 20 aday.
2. **Sınıflandırma (hafif CNN):** her aday 64×64 kırpılıp *drone / kuş / arka plan* olarak sınıflandırılır
   (146 bin parametre, **0,59 MB**, OpenCV DNN ile çıkarım).
3. **Son işlemler:** yakın tespitleri birleştirme, videoda hareket oranı koşulu ve zamansal doğrulama (H4 ölçümlerinde son 5
   karenin 3'ü, güncel yer kontrol istasyonunda 2'si).
4. **İsteğe bağlı melez mod:** YOLO11n ile birleştirme; ekran kartlı bilgisayarda en yüksek yakalama.

![Tespit hattı aşama aşama](docs/figures/asamalar.png)

![Uçtan uca CPU hızı](docs/figures/hiz.png)

## Sonuçlar (özet)

Ayrıntılar, ablasyonlar ve tüm tablolar: [docs/deney_notlari.md](docs/deney_notlari.md).

**Güncel sistem (25 Aralık 2026), melez mod:** takip videolarında drone'ların %93'ünü, gerçek gece ve gündüz videolarında (Anti-UAV)
%90–91'ini buluyor; yapay kötü havada 13 koşulun ortalaması %88. Ayrıntı: [Melez mod](#melez-mod-bizim-sistem--yolo11n-isteğe-bağlı).
Aşağıdaki H1–H5 tablosu önerideki hedefler içindir ve ilk modelle (`cnn3mb`) ölçüldü.

> **Test verisi hakkında:** DUT'un eğitim ve test bölümleri ayrı dosyalardır ama kısmen aynı yerlerde çekilmiştir (takip videoları
> 11–19, test görüntülerinin ~%67'si). DUT testi ortak ve farklı sahnelere ayrılınca farklı sahnelerde sonuç düşmedi (melez
> 0,934 / 0,926). Ayrıntı: deney notlarında "Eğitim ve test sahnelerinin örtüşmesi (DUT)".

| Hedef | Ölçüt | Sonuç |
|---|---|---|
| H1 veri | ≥ 3.000 kırpıntı, %70/15/15 | 64.473 kırpıntı (DUT, FBD-SV-2024, Mendeley); video / benzerlik grubu bazında bölüm |
| H2 aday üretimi | test videolarındaki drone'ların ≥ %90'ı adayla yakalanır, ≤ 20 aday/kare | **Kısmen.** Gökyüzü önünde (sade arka plan) %92,3 (DUT val), takip videolarında %98–100; tüm drone'lar için %60,8 (DUT val). Bina / ağaç önündeki drone'lar hedefi düşürüyor. 19,1 aday/kare |
| H3 hafif CNN | drone F1 ≥ 0,90, model < 10 MB | drone F1 0,905 (3 sınıf), 0,59 MB |
| H4 uçtan uca | CPU 640×480 ≥ 15 FPS, YOLO ile karşılaştırma | 48 FPS (4 iş parçacığı), 33 FPS (1 iş parçacığı); tüm hava ayarıyla 52 / 33 FPS; düşük kaliteli kamerada (yapay JPEG, 240p, bulanıklık, gürültü, düşük kare hızı) çalışıyor, 360p güvenlik kamerası akışında tek iş parçacığıyla 39 FPS; YOLO11n tek görüntüde ve (kötü hava eğitimiyle) gece / kar / yağmurda önde; hareket kotasıyla sabit kameralı videolarda (0,856 / 0,774) ve bina / ağaç önünde bizim sistem önde (aşağıda); isteğe bağlı melez mod (bizim + YOLO11n) en yüksek duyarlılık (aşağıda), ekran kartı ister |
| H5 çözümleme, demo | hata türleri, demo videosu, yeniden üretilebilir depo | [hata çözümlemesi](docs/figures/hata_cozumlemesi.md), `scripts/demo.py` / `demo.bat`, bu depo |

**YOLO11n ile karşılaştırma** (aynı veri ve bölümlerle eğitildi, aynı eşleşme kuralıyla ölçüldü). Eşleşme kuralı:
IoU > 0,1 ya da bir kutunun merkezi diğerinin içinde ve uzun kenar oranı ≤ 4. Bizim kutular aday bileşeninden geldiği için
sıkı değil; IoU ≥ 0,5 satırı bu farkı gösteriyor.

| Ölçüt | Bizim sistem | YOLO11n |
|---|---|---|
| DUT test drone duyarlılığı (< 32 px) | 0,553 (0,668) | **0,908 (0,885)** |
| DUT test duyarlılığı, IoU ≥ 0,5 ile | 0,406 | **0,886** |
| Takip videoları: duyarlılık / kare başına yanlış alarm (hareket + zamansal) | 0,650 / 0,096 | **0,774 / 0,089** |
| Kuş videoları (drone yok): yanlış alarm / dk | 34,7 | **0** |
| CPU FPS (4 / 1 iş parçacığı) | 48 / **33** | **56** / 20 |
| Model boyutu | **0,59 MB** | 5,3 MB |

Bu tablodaki (kotasız) sistemde YOLO11n her doğruluk ölçütünde önde; hareket kotasıyla sabit kameralı videolarda durum değişiyor (aşağıda). Bizim sistemin darboğazı klasik aday üretici: aday olarak bulunamayan drone'u CNN hiç
görmüyor: DUT testte kaçırılan drone'ların %78'inde hiçbir aday yok. Sade arka planda duyarlılık %82–90, bina / ağaç önünde
%8–36 ([hata çözümlemesi](docs/figures/hata_cozumlemesi.md), [örnek kareler](docs/figures/hata_ornekleri.png)). Bizim sistemin
artıları: tek iş parçacığında daha hızlı, ~9 kat küçük model, dakikalar içinde eğitilebilen CNN ve her aşamanın
görselleştirilip yorumlanabilmesi.

![Hedef boyutuna göre duyarlılık](docs/figures/recall_boyut.png)
![Yanlış alarmlar](docs/figures/yanlis_alarm.png)

## Bina ve ağaç önündeki drone'lar: hareket kotası

Kaçırılan drone'ların çoğunda aday bile yoktu: bina / ağaç kenarları 20 adaylık kotayı dolduruyor, gökyüzü dışındaki
adaylar da bilerek geri planda tutuluyordu. **Hareket kotası** (`filter.motion_quota`) kotanın bir kısmını ardışık kare
farkından gelen adaylara ayırır: bina önünde hareket eden drone, puanı yüksek kenarlarla yarışmaz. Ayar, test
videolarından ayrı videolarda (video09, 11, 14) seçildi: kota 8. Denenen kayan ortalama arka plan modeli (drone'un izi
arka plana "hayalet" olarak karıştığı için) ve kotayı 40'a çıkarmak daha kötü sonuç verdi.

| Ölçüt (sabit kameralı DUT takip videoları) | Kotasız | Kota 8 | YOLO11n |
|---|---|---|---|
| 6 test videosu: duyarlılık (bina / ağaç önünde) | 0,655 (0,359) | **0,832 (0,765)** | 0,884 (0,735) |
| Takip videoları, hareket + zamansal: duyarlılık / IoU ≥ 0,5 | 0,650 / 0,386 | **0,856 / 0,720** | 0,774 / 0,679 |
| Takip videoları: kare başına yanlış alarm | 0,096 | 0,138 | **0,089** |
| Kuş videoları (drone yok): yanlış alarm / dk (eski CNN / tüm hava CNN) | 34,7 / 29,3 | 60,8 / 38,2 | **0** |
| İz takibi: izlenen kare oranı | 0,716 | **0,932** | – |

Kötü hava eğitimli YOLO11n takip videolarında: duyarlılık 0,732, IoU ≥ 0,5 0,633, kare başına yanlış alarm 0,141;
kuş videolarında 0 (DUT test fotoğraflarında 0,904).

Sabit kamerada artık YOLO11n'den daha fazla drone bulunuyor; bedeli yanlış alarm (özellikle sallanan ağaç ve kuşlarda).
Kota hareket bilgisine dayandığı için tek görüntüde (DUT test fotoğrafları) etkisi yoktur. Raporun H2–H4 tablolarını
yeniden üretebilmek için `configs/default.yaml`'da kapalı, demo ve yer kontrol istasyonunun kullandığı
`configs/tum_hava.yaml`'da açıktır.

## CNN ne kadar emin? Kalibrasyon

CNN her aday için drone / kuş / arka plan olasılığı verir. Ara değerlerde fazla emin: ham 0,75 drone olasılığının
gerçek karşılığı ~%48. Drone olasılığına özel izotonik regresyon (doğrulama setinde) test setinde drone ECE'yi
0,033'ten 0,010'a indiriyor; yer kontrol istasyonu hedef panelinde kalibre üç olasılığı gösterir (eşikler ham
olasılıkla çalışır). `python scripts/calibration.py`

![Kalibrasyon](docs/figures/kalibrasyon.png)

## Kötü hava ve gece

Veri setlerinin hepsi gündüz ve açık / bulutlu havada çekildi. Kötü havada nasıl davrandığını ölçmek için DUT takip
videolarına (6 video, 1100 kare) yapay sis, gece / düşük ışık, yağmur ve kar eklendi (`src/drone/weather.py`, 3 şiddet,
tohumlu). İki iyileştirme yapıldı:

1. **Görüş uyarlaması** (`src/drone/visibility.py`): her karede ham görüntüden parlaklık, kontrast ve kareler arasında
   yer değiştiren küçük parlak leke sayısı ölçülüp koşul tahmin edilir. Yağmur / kar algılanınca **zamansal minimum**
   (iki ardışık karenin piksel bazında en karanlığı) alınır: hareket eden parlak tanecik silinir, gökyüzündeki koyu
   drone kalır; tek kare yolunda yalnız koyu lekeler aranır. Gece algılanınca CNN eşiği 0,9'a çıkar.
2. **Tüm hava CNN'i** (`models/cnn3mb_tumhava`): `cnn3mb`'den başlayıp eğitim kırpıntılarının %30'una rastgele sis,
   karanlık + sensör gürültüsü, yağmur çizgisi ya da kar tanesi eklenerek ince ayar (`configs/cnn_weather_ft.yaml`).
   Temiz test setinde drone F1 korunuyor: 0,905 (önceki 0,905).

![Yapay kötü havada duyarlılık ve yanlış alarm](docs/figures/kotu_hava.png)

Nihai = tüm hava CNN'i + görüş uyarlaması + hareket kotası 8 + boyuta duyarlı birleştirme (`configs/tum_hava.yaml`;
son madde düşük kaliteli kamera testinde bulunan bir hatanın düzeltmesi, aşağıda); kotasız sonuçlar deney notlarında.

Adil karşılaştırma için YOLO11n de aynı yolla kötü havaya uyarlandı: temiz modelden başlayıp eğitim görüntülerinin
%30'una yapay hava eklenerek 15 epoch ince ayar (`scripts/make_yolo_weather_dataset.py`).

Yağmur / kar benzetimi 24 Aralık'ta düzeltildi (720p karelere az yağış düşüyordu); aşağıdaki yağmur ve kar satırları eski
benzetimledir. Güncel melez sonuçları "Melez mod" bölümünde.

| Koşul (duyarlılık) | Bizim, başlangıç | Bizim, nihai | YOLO11n (temiz veriyle) | YOLO11n (kötü hava eğitimli) |
|---|---|---|---|---|
| Temiz | 0,655 | **0,901** | 0,884 | 0,844 |
| Sis (hafif / orta / yoğun) | 0,718 / 0,682 / 0,571 | **0,909 / 0,915 / 0,892** | 0,867 / 0,829 / 0,696 | 0,845 / 0,834 / 0,795 |
| Gece (hafif / orta / yoğun) | 0,655 / 0,355 / 0,000 | 0,792 / 0,627 / 0,180 | 0,756 / 0,155 / 0,000 | **0,814 / 0,755 / 0,470** |
| Yağmur (hafif / orta / yoğun) | 0,474 / 0,484 / 0,436 | 0,657 / 0,641 / 0,623 | **0,860 / 0,837 / 0,810** | 0,825 / 0,805 / 0,778 |
| Kar (hafif / orta / yoğun) | 0,439 / 0,415 / 0,413 | 0,635 / 0,648 / 0,605 | 0,730 / 0,539 / 0,315 | **0,770 / 0,736 / 0,678** |
| Bina / ağaç önü (temiz) | 0,359 | **0,822** | 0,735 | 0,639 |

Sonuç: iki sistem de kötü havayla eğitilince **gece, kar ve yağmurda YOLO11n önde**; bizim sistem temiz havada, siste
ve bina / ağaç önündeki drone'larda önde. Kötü hava eğitimi iki modele de büyük kazanç sağladı (gece-2: bizim 0,355 → 0,626,
YOLO11n 0,155 → 0,755). Bizim yanlış alarmımız daha yüksek: temiz havada kare başına 0,27 (YOLO11n 0,06). Sınırlar:

- Hava yapay; gerçek yağmur / kar / sis videosunda doğrulanmadı (yerden çekilmiş açık lisanslı video bulunamadı).
- Gerçek bir gece videosunda (Pexels, LED ışıklı drone) tüm hava CNN'i drone'u 0,59–0,78 olasılıkla görüyor: eşik
  0,5'te karelerin %20'sinde bulundu (önceki model: %0), ama nihai ayardaki gece eşiği (0,9) bunları da eliyor (%0).
  Yapay gece (karartılmış gündüz görüntüsü) ile gerçek gece (siyah gökyüzünde ışıklı drone) farklı. Görünür ışık
  kamerasıyla gece çözülmüş sayılmaz; termal kamera ve termal veriyle eğitim gerekir.
- Yağmur / kar algılaması gökyüzü ağırlıklı videolarda zayıf (açık gökyüzünde beyaz tanecik seçilmiyor); arayüzde görüş
  modu elle de seçilebilir. Gece için medyan + CLAHE ve sis için CLAHE denendi, duyarlılığı düşürdüğü için kapalı.

Ayrıntılar: [docs/deney_notlari.md](docs/deney_notlari.md) "Kötü hava ve gece".

## Melez mod: bizim sistem + YOLO11n (isteğe bağlı)

Ölçümler iki sistemin birbirini tamamladığını gösterdi: YOLO11n tek karede, gecede ve karda güçlü; bizim sistem kare farkı
sayesinde sabit kamerada ve bina / ağaç önünde YOLO11n'nin kaçırdığı hareketli drone'ları buluyor. Melez modda iki sistem aynı
karede çalışır (`src/drone/hybrid.py`):

1. **Birleştirme:** ikisinin de bulduğu drone tek tespit olur (kutu YOLO11n'ninki). Yalnız bizim sistemin bulduğu, CNN olasılığı ≥ 0,7
   ise alınır; kamera hareket ediyorsa alınmaz.
2. **Yanlış alarm kuralları:** karenin %20'sinden büyük YOLO kutusu ve %0,5'inden büyük yalnız-bizim kutu atılır (dallar, yağmur
   çizgileri); aynı yerde duran hareketsiz nesne ve kuş sürüsü kuralları; gecede yer değiştiren zayıf tespitler eklenir.
3. **Yakından ikinci bakış:** izlenen drone kaybolursa beklendiği yerin çevresi büyütülüp yeniden aranır.
4. **Zamansal onay:** son 5 karenin 2'sinde görülen tespit onaylanır.

YOLO11n; DUT, FBD-SV ve Mendeley'e ek olarak gerçek gece / gündüz verisiyle (Anti-UAV300, FRED, Halmstad) eğitildi ve 1280 piksel girişle
ince ayarlandı. Eşikler, "önemli olan yakalaması" ilkesiyle ayar verisinde seçildi. Ana sistem yine bizimkidir (H1–H4 sonuçları).
YOLO11n ağırlıkları (AGPL-3.0) depoda yoktur, yeniden eğitilmelidir.

| Test (güncel ayar) | Duyarlılık | Yanlış alarm |
|---|---|---|
| Takip videoları (6 DUT videosu) | 0,930 | 0,140 / kare |
| Hareketli kamera, video01–04 / 05–08 | 0,760 / 0,975 | 0,012 / 0,041 / kare |
| DUT test (tek görüntü) | 0,931 | 0,105 / görüntü |
| Mendeley (yakın çekim) | 0,897 | 0,145 / görüntü |
| Gerçek gece / gündüz (Anti-UAV) | 0,903 / 0,908 | 0,044 / 0,013 / kare |
| FBD kuş videoları (drone yok) | – | 2,2 / dk |

| Yapay hava: duyarlılık (yanlış alarm / kare) | Hafif | Orta | Yoğun |
|---|---|---|---|
| Temiz | 0,916 (0,121) | | |
| Sis | 0,898 (0,115) | 0,863 (0,101) | 0,820 (0,145) |
| Gece | 0,911 (0,168) | 0,872 (0,269) | 0,730 (0,208) |
| Yağmur | 0,912 (0,105) | 0,911 (0,147) | 0,904 (0,252) |
| Kar | 0,913 (0,102) | 0,904 (0,119) | 0,889 (0,117) |

**Hız:** yer kontrol istasyonunda 1080p videoda 22, 720p'de ~24 kare/sn (YOLO11n RTX 4060 dizüstü ekran kartında). Zayıf donanımda (tek
çekirdek, Raspberry Pi gibi) ana sistem kullanılmalı.

**Bilinen sınırlar:** yoğun gece ve sis, 32 pikselden küçük uzak drone, dallar arasındaki kuşlar, yoğun yağmurda yanlış alarm. Aynı
karede 4 ya da daha çok hareketli nesne varsa yalnız bizim bulduklarımız düşer. Kuş, yaprak ve gece için ayrı bir eğitim denendi: yanlış alarmı
azalttı ama görülmemiş sahnelerde yakalamayı 0,873'ten 0,838'e düşürdüğü için kullanılmadı.

<details>
<summary>İlk melez (4–5 Aralık): bizim sistem, YOLO11n ve melez karşılaştırması</summary>

`cnn3mb_tumhava` + kötü hava eğitimli `yolo11n_hava` (640 piksel), yalnız-bizim eşiği 0,9, onay 3/5. Yağmur / kar benzetimi o
tarihten sonra düzeltildi; bu tablo yukarıdakiyle doğrudan karşılaştırılmaz.

| Ölçüt | Bizim, nihai | YOLO11n (kötü hava eğitimli) | Melez |
|---|---|---|---|
| Temiz (bina / ağaç önü) | 0,901 (0,822) | 0,844 (0,639) | **0,921 (0,824)** |
| Sis (hafif / orta / yoğun) | 0,909 / 0,915 / **0,892** | 0,845 / 0,834 / 0,795 | **0,926 / 0,918** / 0,879 |
| Gece (hafif / orta / yoğun) | 0,792 / 0,627 / 0,180 | 0,814 / 0,755 / 0,470 | **0,877 / 0,782 / 0,508** |
| Yağmur (hafif / orta / yoğun) | 0,657 / 0,641 / 0,623 | 0,825 / 0,805 / 0,778 | **0,826 / 0,806 / 0,779** |
| Kar (hafif / orta / yoğun) | 0,635 / 0,648 / 0,605 | 0,770 / 0,736 / 0,678 | **0,778 / 0,751 / 0,701** |
| Temiz, yanlış alarm / kare | 0,266 | **0,062** | 0,162 |
| Takip videoları: duyarlılık / IoU ≥ 0,5 / YA kare | 0,884 / 0,746 / 0,197 | 0,732 / 0,633 / **0,141** | **0,894 / 0,757** / 0,209 |
| Kuş videoları (FBD), drone yanlış alarmı | 36,9 / dk | **0 / dk** | 7,3 / dk |
| Kuş görüntülerine drone deme (Mendeley) | %13,5 | **%0,6** | %1,3 |
| Kare başına süre, 640×480 (bizim hat CPU, 4 iş parçacığı) | **19–22 ms (45–52 FPS)** | 24 ms (CPU) / 11 ms (GPU) | 47 ms, 21 FPS (CPU) / 31 ms, 32 FPS (YOLO11n GPU'da) |

</details>

Ayrıntılar: deney notlarında "Melez mod", "Yanlış alarmı azaltma" ve sonraki bölümler.

## Düşük kaliteli kamera ve zayıf donanım

Bu bölüm ilk melezle (5 Aralık) ölçüldü; güncel melezle yeniden ölçülmedi.

Videolar iyi kameralarla (720p / 1080p) çekildiği için güvenlik kamerası ve bilgisayar kamerasının tipik bozulmaları
aynı test videolarına yapay olarak eklendi (`src/drone/camera.py`, 3 şiddet, tohumlu): JPEG sıkıştırma (kalite 40 / 20
/ 10), düşük çözünürlük (480p / 360p / 240p), hareket bulanıklığı, algılayıcı gürültüsü, düşük kare hızı (12,5 / 8,3 / 5
kare/sn) ve iki profil: **web kamerası** (720p, JPEG 60, hafif bulanıklık ve gürültü) ve **güvenlik kamerası** (360p alt
akış, JPEG 20, bulanıklık, gürültü, 12,5 kare/sn). Küçük kare sisteme kendi boyutunda verilir.

![Bozulmaların bir drone üzerindeki görünümü](docs/figures/kamera_ornek.png)
![Düşük kaliteli kamerada duyarlılık](docs/figures/kamera.png)

| Koşul (duyarlılık) | Bizim (tüm hava) | YOLO11n (kötü hava eğitimli) | Melez |
|---|---|---|---|
| Temiz | 0,901 | 0,844 | **0,921** |
| Web kamerası profili | 0,880 | 0,830 | **0,921** |
| Güvenlik kamerası profili | 0,693 | 0,707 | **0,742** |
| 360p / 240p | 0,898 / 0,873 | 0,865 / 0,796 | **0,942 / 0,897** |
| JPEG kalite 10 | 0,707 | 0,732 | **0,772** |
| Hareket bulanıklığı 21 px | **0,755** | 0,615 | 0,726 |
| Gürültü std 14 | 0,865 | 0,765 | **0,891** |
| 5 kare/sn | **0,768** | 0,691 | 0,736 |

Web kamerası kalitesi sorun değil; bizim sistem düşük çözünürlüğe, bulanıklığa ve gürültüye YOLO11n'den dayanıklı (kare
farkı ve top-hat birkaç piksellik drone'u da buluyor), bedeli yanlış alarm (gürültü 14'te kare başına 0,57). En zor
koşullar yoğun JPEG bloklanması ve güvenlik kamerası profili (~0,7); burada melez en iyisi.

Bu test bir hatayı ortaya çıkardı: drone'un yanındaki büyük yanlış kutu (bina / bulut parçası) birleştirmede drone'u
yutuyor, birleşik kutu drone'la eşleşmiyordu (360p'de duyarlılık 0,696). **Boyuta duyarlı birleştirme**
(`merge.max_area_ratio: 16`, alanları 16 kattan çok farklı tespitler birleşmez; büyük kutunun içindeki büyük parça
birleşir) bunu düzeltti ve tam çözünürlükte de kazanç getirdi: kötü hava testinde temiz 0,821 → 0,901, orta sis
0,734 → 0,915, takip videoları 0,840 → 0,884. Yukarıdaki tablolar güncel değerlerdir.

**Hız** (Intel i7-13620H dizüstü, OpenCV DNN; 1 iş parçacığı zayıf bir bilgisayarın yaklaşık karşılığı):

| Giriş (tüm hava ayarı) | 4 iş parçacığı | 1 iş parçacığı |
|---|---|---|
| 426×240 | 91 FPS | 46 FPS |
| 640×360 (güvenlik kamerası alt akışı) | 71 FPS | 39 FPS |
| 640×480 (web kamerası) | 52 FPS | 33 FPS |
| 1280×720 ve üstü (960×540'ta işlenir) | 20 FPS | 16 FPS |
| 1280×720, `--set preprocess.resize_width=640` | 62 FPS | 37 FPS |

Düşük çözünürlüklü kamera hız açısından kolay; yüksek çözünürlüklü kaynakta zayıf donanım için işleme genişliği 640'a
indirilebilir (duyarlılık temiz 0,901 → 0,883, web kamerası 0,880 → 0,825). Melez mod zayıf donanıma uygun değil.
Sınırlar: bozulmalar yapay (gerçek güvenlik / web kamerası videosunda ölçülmedi; JPEG, H.264'ün yalnız kare içi
bloklanmasına yaklaşıyor); Raspberry Pi gibi ARM kartlarda ölçülmedi. Ayrıntılar: deney notlarında "Düşük kaliteli kamera
ve zayıf donanım".

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # ya da yalnız CPU: pip install torch torchvision
```

## Hızlı başlangıç (veri seti gerekmez)

Eğitilmiş modeller depoda: `models/cnn3mb/` (temiz hava, raporun H2–H4 sayıları), `models/cnn3mb_tumhava/` (kötü hava ince
ayarı), `models/cnn3mb_negatif/` ve `models/cnn3mb_zor2/` (zor örneklerle ince ayar). Demo ve yer kontrol istasyonu varsayılan
olarak `cnn3mb_zor2` modelini ve `configs/tum_hava.yaml` ayarını (görüş uyarlaması açık) kullanır; temiz hava ayarı için `--run models/cnn3mb --config configs/default.yaml`.

```powershell
python tests/test_synthetic.py                                      # yapay gökyüzü videosunda duman testi
python scripts/demo.py                                              # dosya seçme penceresi, canlı izleme (ya da demo.bat'a çift tıklayın)
python scripts/demo.py --input video.mp4 --show --panels            # belirli bir video, canlı
python scripts/demo.py --input video.mp4 --out outputs/demo/cikti.mp4 --panels   # açıklamalı video kaydet
python scripts/demo.py --camera 0 --show                            # web kamerası, q ile çık
python scripts/demo.py --input "rtsp://kullanici:sifre@192.168.1.10:554/stream1" --show   # IP / güvenlik kamerası
python scripts/run_candidates.py --input resim.jpg --show --debug   # yalnız aday aşaması, ara çıktılarla
```

Demo çizimleri: gri aday, mavi CNN'in kuş dediği aday, sarı onaysız drone, kırmızı onaylı drone, yeşil yer gerçeği.
`--panels` sağda gökyüzü maskesini, top-hat yanıtını ve kare farkını gösterir. Ayarlar `configs/` klasöründe.
Canlı pencere tuşları: boşluk duraklat, `p` paneller, `o` başka dosya, `r` baştan, `f` tam ekran, `q` çık.

Kendi videonuzda en iyi sonuç için: sabit kamera (tripod), drone gökyüzü önünde. Hareket koşulunun eşiği (0,75) DUT
videolarında seçildi; elde çekilmiş videoda gerçek drone'u eliyorsa `--motion-min -1` ile kapatılabilir. Bina / ağaç önündeki
drone'lar bu sistemin bilinen sınırıdır.

## Yer kontrol istasyonu arayüzü (sunum)

```powershell
python scripts/gcs.py                       # ya da yki.bat'a çift tıklayın; "Video aç" ile dosya seçin
python scripts/gcs.py --input video.mp4
python scripts/gcs.py --camera 0 --hfov 62  # web kamerası; yatay görüş açısı verilirse azimut / yükseliş gösterilir
python scripts/gcs.py --input "rtsp://kullanici:sifre@192.168.1.10:554/stream1"   # ya da arayüzde "IP kamera"
python scripts/gcs.py --hybrid              # melez mod (ya da yki_melez.bat); ultralytics ve runs/yolo/yolo11n_gercek_1280 gerekir
```

Aynı tespit hattının üstüne izleme ekranı: onaylanan tespitlere kalıcı numara (HEDEF-1, HEDEF-2, ...) ve iz kuyruğu,
Kalman filtresiyle (sabit hız) kaçırılan karelerde konum tahmini, hız / yön ve 1 sn'lik tahmini rota (temiz havada iz
kopması 13 → 7; ayrıntı deney notlarında),
TEMİZ / DOĞRULANIYOR / UYARI durum paneli, en güvenilir hedefin büyütülmüş görüntüsü, iz tablosu, FPS ve aşama süreleri,
zaman damgalı olay günlüğü, algılanan görüş koşulu. CNN eşiği, hareket koşulu ve görüş modu (Otomatik / Kapalı / Gece /
Sis / Yağış) arayüzden değiştirilebilir. "Yapay hava / kamera (test)" seçimi açılan videoya canlı olarak sis, gece, yağmur ya da
kar ekler ya da videoyu web kamerası / güvenlik kamerası kalitesine düşürür (sunumda göstermek için; gerçek hava /
kamera değildir). "Kayıt" işaretli videoyu, olay günlüğü
her oturumu `outputs/gcs/` altına yazar. Tuşlar: boşluk duraklat, `o` video aç, `r` baştan, `p` ara çıktılar, `f` tam ekran,
`q` çık.

IP / güvenlik kameraları RTSP (ya da HTTP) akış adresiyle açılır. Canlı kaynakta (kamera, RTSP) okuma ayrı bir iş
parçacığında yapılır ve yalnız en son kare işlenir: tespit kamera hızından yavaşsa gecikme birikmez. Adresteki kullanıcı
adı / şifre ekranda ve olay günlüğünde gösterilmez. (Gerçek bir IP kamerayla denenmedi; akış yolu yerel HTTP akışıyla
sınandı.)

Melez modda ilk karede YOLO11n'nin yüklenmesi 2–5 sn sürebilir. Daha az yanlış alarm isteniyorsa önceki, daha temkinli ayar:
`python scripts/gcs.py --hybrid --yolo-conf 0.35 --temporal 3/5`.

Bu bir sunum arayüzüdür, sahada denenmiş bir savunma sistemi değildir. Konumlar görüntü pikseli cinsindendir; azimut /
yükseliş yalnız `--hfov` ile ve kamera eksenine göre yaklaşık olarak hesaplanır; mesafe ve coğrafi konum hesaplanmaz.

## Veri

Veri setleri depoya eklenmez; aşağıdaki klasörlere indirilir.

| Veri seti | Lisans | Klasör | Kullanım |
|---|---|---|---|
| [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) | Apache-2.0 | `data/raw/dut/{detection,tracking}` | drone (tespit: 10.000 görüntü, takip: 20 video) |
| [FBD-SV-2024](https://figshare.com/articles/dataset/FBD-SV-2024/27377595) (Sun vd.) | CC BY 4.0 | `data/raw/fbd_sv/FBD-SV-2024` | kuş videoları (drone yok) |
| [Drone vs. Bird, Mendeley Data](https://data.mendeley.com/datasets/6ghdz52pd7/5) (Srivastav vd.) | CC BY 4.0 | `data/raw/mendeley/Dataset` | gökyüzünde kuş ve drone (yalnız valid/test) |
| [Anti-UAV300](https://github.com/ZhaoJ9014/Anti-UAV) (Jiang vd.), RGB yarısı | MIT | `data/raw/antiuav` | gerçek gece / gündüz drone videoları (YOLO11n eğitimi, ayrı test bölümü) |
| [FRED](https://miccunifi.github.io/FRED) (Magrini vd.), seçilen diziler | Apache-2.0 | `data/raw/fred` | gece / yağmur kareleri (YOLO11n eğitimi, ayrı test dizileri) |
| [Halmstad](https://doi.org/10.1016/j.dib.2021.107521) (Svanström vd.) | serbest kullanım | `data/raw/halmstad` | uçak / helikopter: "drone yok" örneği |
| Pexels kuş, ağaç ve cam videoları (20 adet) | Pexels lisansı (yeniden dağıtılamaz) | `data/raw/negatif_web` | zor negatif eğitimi, ayar ve kuş testi |
| Kendi oda kayıtları (`scripts/record_camera.py`) | paylaşılmaz | `data/raw/negatif` | zor negatif eğitimi |
| Pexels videoları (7 adet, bağlantılar `data/raw/pexels/KAYNAKLAR.md` ve deney notlarında) | [Pexels lisansı](https://www.pexels.com/license/) (yeniden dağıtılamaz) | `data/raw/pexels` | etiketsiz gerçek gece / akşam / bulutlu videolar, nitel test |

## Deneyleri yeniden üretme

```powershell
# H2: aday üretimi
python scripts/eval_candidates.py --dataset det --split val --limit 400
python scripts/eval_candidates.py --dataset trk --videos video03,video13 --stride 3

# H1: kırpıntı veri seti (data/crops/manifest.csv)
python scripts/make_crops.py --splits train val test
python scripts/make_bird_crops.py
python scripts/make_mendeley_crops.py --hash-dist 8 --seed 126

# H3: CNN eğitimi ve değerlendirme
python scripts/train_cnn.py --config configs/cnn_balanced.yaml --name cnn3mb
python scripts/eval_cnn.py --run runs/cnn3mb

# H4: uçtan uca, hareket koşulu, hız
python scripts/eval_e2e.py --system ours --sets dut mendeley trk fbd --tag ours_merge
python scripts/eval_e2e.py --system ours --sets trk fbd --temporal 3/5 --tag ours_merge_t35
python scripts/eval_e2e.py --system ours --sets trk fbd --motion-min 0.75 --temporal 3/5 --tag ours_merge_m075_t35
python scripts/bench_pipeline.py --backend opencv --threads 4

# H4: YOLO11n karşılaştırması (pip install ultralytics)
python scripts/make_yolo_dataset.py
yolo detect train data=data/yolo/data.yaml model=yolo11n.pt imgsz=640 epochs=60 batch=32 project=runs/yolo name=yolo11n
python scripts/eval_e2e.py --system yolo --sets dut mendeley trk fbd --tag yolo
python scripts/eval_e2e.py --system yolo --sets trk fbd --temporal 3/5 --tag yolo_t35
python scripts/bench_yolo.py --backend onnx --threads 4

# H5: hata çözümlemesi, grafikler, demo videosu (ffmpeg gerekir)
python scripts/analyze_alarms.py
python scripts/error_analysis.py
python scripts/make_figures.py
python scripts/demo.py --dut video19 --max-frames 400 --panels --out outputs/demo/dut_video19.mp4
python scripts/make_demo_reel.py

# Kötü hava ve gece
python scripts/eval_weather.py --tag ours_baseline                                         # başlangıç
python scripts/train_cnn.py --config configs/cnn_weather_ft.yaml --name cnn3mb_hava_ft      # tüm hava ince ayarı
python scripts/eval_weather.py --run models/cnn3mb_tumhava --enhance auto --tag ours_nihai  # kotasız
python scripts/eval_weather.py --system yolo --tag yolo
python scripts/make_yolo_weather_dataset.py   # YOLO11n kötü hava ince ayarı (project= tam yol verin)
yolo detect train data=data/yolo_hava/data.yaml model=runs/yolo/yolo11n/weights/best.pt epochs=15 optimizer=SGD lr0=0.003 warmup_epochs=1 close_mosaic=5 project=<proje>/runs/yolo name=yolo11n_hava
python scripts/eval_weather.py --system yolo --weights runs/yolo/yolo11n_hava/weights/best.pt --tag yolo_hava
python scripts/calibration.py                 # CNN kalibrasyonu
python scripts/eval_real_videos.py --run models/cnn3mb_tumhava --enhance auto --tag tumhava  # Pexels, nitel

# Bina / ağaç önü: hareket kotası (ayar videoları, sonra test)
python scripts/eval_weather.py --videos video09,video11,video14 --kinds temiz --enhance off --set filter.motion_quota=8 --tag ayar_bina_kota8
python scripts/eval_e2e.py --system ours --sets trk fbd --motion-min 0.75 --temporal 3/5 --set filter.motion_quota=8 --tag ours_merge_m075_t35_kota8
python scripts/eval_weather.py --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --tag ours_nihai_kota8

# Melez mod (bizim + YOLO11n)
python scripts/eval_weather.py --system hybrid --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --weights runs/yolo/yolo11n_hava/weights/best.pt --ours-only-min 0.9 --tag hybrid09
python scripts/eval_e2e.py --system hybrid --run models/cnn3mb_tumhava --weights runs/yolo/yolo11n_hava/weights/best.pt --ours-only-min 0.9 --set filter.motion_quota=8 --sets trk fbd --motion-min 0.75 --temporal 3/5 --tag hybrid09_m075_t35
python scripts/bench_pipeline.py --backend opencv --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --hybrid runs/yolo/yolo11n_hava/weights/best.pt --yolo-device 0

# Boyuta duyarlı birleştirmeden sonra tüm hava sistemi ve melez (güncel değerler)
python scripts/eval_weather.py --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --tag ours_nihai_v4
python scripts/eval_e2e.py --system ours --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --sets trk fbd --motion-min 0.75 --temporal 3/5 --tag tumhava_v4_m075_t35
python scripts/eval_e2e.py --system ours --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --sets dut mendeley --tag tumhava_v4
python scripts/eval_weather.py --system hybrid --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --weights runs/yolo/yolo11n_hava/weights/best.pt --ours-only-min 0.9 --tag hybrid09_v4

# Güncel melez: gerçek veri + 1280 piksel YOLO11n (project= tam yol verin)
python scripts/make_yolo_real_dataset.py      # Anti-UAV300, FRED, Halmstad -> data/yolo_gercek
# data/yolo_gercek_tum.yaml elle yazılır; içeriği deney notlarında "Gerçek veriyle ve 1280 piksel girişle YOLO11n"
yolo detect train data=data/yolo_gercek_tum.yaml model=yolo11n.pt imgsz=640 epochs=50 batch=32 project=<proje>/runs/yolo name=yolo11n_gercek
yolo detect train data=data/yolo_gercek_tum.yaml model=runs/yolo/yolo11n_gercek/weights/best.pt imgsz=1280 epochs=20 batch=6 optimizer=SGD lr0=0.002 warmup_epochs=1 close_mosaic=5 project=<proje>/runs/yolo name=yolo11n_gercek_1280
python scripts/eval_weather.py --system hybrid --run models/cnn3mb_zor2 --config configs/tum_hava.yaml --weights runs/yolo/yolo11n_gercek_1280/weights/best.pt --yolo-imgsz 1280 --yolo-conf 0.25 --temporal 2/5 --ours-only-min 0.7 --static-filter 25/5 --flock det:4 --night-mover 25/5 --max-area 0.2 --gate bizim:0.005 --second-look 320:0.5 --tag guncel
python scripts/eval_e2e.py --system hybrid --run models/cnn3mb_zor2 --config configs/tum_hava.yaml --weights runs/yolo/yolo11n_gercek_1280/weights/best.pt --yolo-imgsz 1280 --conf 0.25 --motion-min 0.75 --temporal 2/5 --ours-only-min 0.7 --static-filter 25/5 --flock det:4 --night-mover 25/5 --max-area 0.2 --gate bizim:0.005 --second-look 320:0.5 --sets dut mendeley trk fbd antiuav --tag guncel
python scripts/tune_hybrid.py cache --weights runs/yolo/yolo11n_gercek_1280/weights/best.pt --imgsz 1280   # ayar verisi önbelleği, sonra: tune_hybrid.py grid
python scripts/make_yolo_weak_dataset.py      # kullanılmayan kuş / yaprak / gece eğitiminin veri seti

# Düşük kaliteli kamera (temiz + 5 bozulma x 3 şiddet + 2 profil) ve zayıf donanım hızı
python scripts/eval_weather.py --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --kinds kamera --tag kamera_ours
python scripts/eval_weather.py --system yolo --weights runs/yolo/yolo11n_hava/weights/best.pt --kinds kamera --tag kamera_yolo_hava
python scripts/eval_weather.py --system hybrid --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --weights runs/yolo/yolo11n_hava/weights/best.pt --ours-only-min 0.9 --kinds kamera --tag kamera_hybrid09
python scripts/bench_pipeline.py --backend opencv --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --threads 1 --size 640x360

# İz takibi (Kalman) ve aşama figürü
python scripts/eval_tracking.py --tag temiz
python scripts/eval_tracking.py --run models/cnn3mb_tumhava --config configs/tum_hava.yaml --weather kar --severity 2 --tag kar2
python scripts/make_pipeline_figure.py --video video19 --frame 60
```

## Klasör yapısı

```
configs/      ayar dosyaları (aday üretimi, CNN)
models/       eğitilmiş CNN'ler: cnn3mb (temiz hava), cnn3mb_tumhava (kötü hava), cnn3mb_negatif ve cnn3mb_zor2 (zor örnekler)
src/drone/    kütüphane kodu
  preprocess.py   gri ton, kontrast germe (histogram/CDF + LUT), Gauss
  candidates.py   gökyüzü maskesi, piramit top-hat / kare farkı, eşikleme, morfoloji, bağlı bileşenler
  boxes.py        IoU, NMS, kutu genişletme
  crops.py        aday kutusundan 64x64 kırpıntı
  data.py         kırpıntı veri seti ve veri artırma
  model.py        hafif CNN (DroneNet)
  detector.py     uçtan uca dedektör, ONNX/OpenCV DNN çıkarımı, boyuta duyarlı birleştirme, hareket oranı koşulu
  hybrid.py       melez mod: YOLO11n ile birleştirme, yanlış alarm kuralları
  second_look.py  izlenen drone kaybolunca yakından ikinci bakış
  parallel.py     kare içi eş zamanlı işler için ortak iş parçacığı havuzu
  temporal.py     zamansal doğrulama
  tracking.py     iz takibi, Kalman filtresi (sabit hız), hız / yön
  weather.py      yapay sis / gece / yağmur / kar (test ve veri artırma)
  camera.py       düşük kaliteli kamera benzetimi (JPEG, çözünürlük, bulanıklık, gürültü, kare hızı; test)
  glass.py        cam arkası benzetimi (toz, damla, buğu, yansıma; test)
  camera_motion.py kamera hareketi algılama (faz korelasyonu)
  visibility.py   görüş koşulu tahmini ve uyarlama (zamansal minimum, gece eşiği)
  datasets.py     DUT, FBD-SV-2024 okuyucuları
  evaluate.py     boyuta ve arka plana göre yakalama oranı
scripts/      çalıştırılabilir betikler (veri hazırlama, eğitim, değerlendirme, demo)
demo.bat      Windows'ta çift tıklayınca demo (dosya seçme penceresi)
yki.bat       Windows'ta çift tıklayınca yer kontrol istasyonu arayüzü (scripts/gcs.py)
yki_melez.bat aynı arayüz, melez modda (YOLO11n ağırlıkları gerekir)
docs/         deney notları ve grafikler
tests/        duman testi
data/, runs/, outputs/   veri, eğitim çıktıları, sonuçlar (git'e eklenmez)
```

## Ders konularıyla eşleşme

| Adım | Ders |
|---|---|
| Gri tona çevirme | 2, 4 |
| Yüzdelik kontrast germe (histogram, CDF, LUT), kenar yoğunluğunda log dönüşümü | 5, 6 |
| Gauss filtresi | 7, 8 |
| Sobel ile kenar yoğunluğu (gökyüzü maskesi) | 9 |
| Otsu ve sigma eşikleme | 10 |
| Top-hat, black-hat, açma, kapama, bağlı bileşenler | 11 |
| Görüntü piramidi | 12 |
| Kalman filtresi ile iz takibi (sabit hız modeli) | ders dışı ek |
| Kamera hareketi algılama (faz korelasyonu) | ders dışı ek |
| Zamansal minimum (kar / yağmur), gürültü tahmini (Immerkær filtresi), atmosferik saçılma modeli (yapay sis) | 7–8, 11 |
| Kamera benzetimi: yeniden örnekleme (INTER_AREA), hareket bulanıklığı çekirdeğiyle evrişim, Gauss gürültüsü; JPEG sıkıştırma | 3, 7–8; JPEG ders dışı |
| Hafif CNN, dropout, veri artırma, erken durdurma | Derin Öğrenmeye Giriş |

Kamera hareketi telafisi (ORB + RANSAC homografi, `configs/default.yaml` içinde `motion.compensate`) ders kapsamı dışında,
isteğe bağlı bir ektir; varsayılan olarak kapalı.
