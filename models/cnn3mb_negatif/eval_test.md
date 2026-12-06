# CNN değerlendirmesi: cnn3mb_tumhava_neg (epoch 4), bölüm: test, 13411 kırpıntı

## Karışıklık matrisi (satır = gerçek, sütun = tahmin)

| | drone | bird | background |
|---|---|---|---|
| **drone** | 2644 | 9 | 77 |
| **bird** | 139 | 1225 | 407 |
| **background** | 322 | 177 | 8411 |

## Sınıf bazında

| Sınıf | Kesinlik | Duyarlılık | F1 | Adet |
|---|---|---|---|---|
| drone | 0.8515 | 0.9685 | **0.9063** | 2730 |
| bird | 0.8682 | 0.6917 | **0.7700** | 1771 |
| background | 0.9456 | 0.9440 | **0.9448** | 8910 |

Doğruluk: 0.9157

## Drone duyarlılığı: boyut ve arka plana göre

| Grup | Adet | Duyarlılık |
|---|---|---|
| size_bin=16-32 | 385 | 0.9922 |
| size_bin=32-64 | 849 | 0.9894 |
| size_bin=<16 | 15 | 1.0000 |
| size_bin=>=64 | 1481 | 0.9500 |
| background=karmaşık | 1380 | 0.9413 |
| background=sade | 1350 | 0.9963 |

## Kaynağa göre tahmin dağılımı (veri seti kısayolu kontrolü)

| Gerçek sınıf | Kaynak | Adet | → drone | → bird | → background |
|---|---|---|---|---|---|
| background | dut | 6526 | 0.028 | 0.012 | 0.960 |
| background | fbd | 1602 | 0.004 | 0.042 | 0.954 |
| background | mendeley | 782 | 0.171 | 0.042 | 0.786 |
| bird | fbd | 1459 | 0.008 | 0.777 | 0.215 |
| bird | mendeley | 312 | 0.407 | 0.295 | 0.298 |
| drone | dut | 2245 | 0.966 | 0.004 | 0.030 |
| drone | mendeley | 485 | 0.981 | 0.000 | 0.019 |

## Hız ve boyut

- Model boyutu: 0.59 MB
- CUDA: kare başına 20 aday için 4.14 ms
- CPU (4 iş parçacığı): kare başına 20 aday için 58.54 ms

En emin 48 yanlış: errors_test.png (etiket: gerçek>tahmin olasılık)