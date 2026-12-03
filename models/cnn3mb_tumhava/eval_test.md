# CNN değerlendirmesi: cnn3mb_hava_ft (epoch 14), bölüm: test, 13411 kırpıntı

## Karışıklık matrisi (satır = gerçek, sütun = tahmin)

| | drone | bird | background |
|---|---|---|---|
| **drone** | 2633 | 11 | 86 |
| **bird** | 91 | 1276 | 404 |
| **background** | 367 | 225 | 8318 |

## Sınıf bazında

| Sınıf | Kesinlik | Duyarlılık | F1 | Adet |
|---|---|---|---|---|
| drone | 0.8518 | 0.9645 | **0.9047** | 2730 |
| bird | 0.8439 | 0.7205 | **0.7773** | 1771 |
| background | 0.9444 | 0.9336 | **0.9389** | 8910 |

Doğruluk: 0.9117

## Drone duyarlılığı: boyut ve arka plana göre

| Grup | Adet | Duyarlılık |
|---|---|---|
| size_bin=16-32 | 385 | 0.9922 |
| size_bin=32-64 | 849 | 0.9847 |
| size_bin=<16 | 15 | 1.0000 |
| size_bin=>=64 | 1481 | 0.9453 |
| background=karmaşık | 1380 | 0.9435 |
| background=sade | 1350 | 0.9859 |

## Kaynağa göre tahmin dağılımı (veri seti kısayolu kontrolü)

| Gerçek sınıf | Kaynak | Adet | → drone | → bird | → background |
|---|---|---|---|---|---|
| background | dut | 6526 | 0.033 | 0.015 | 0.952 |
| background | fbd | 1602 | 0.004 | 0.062 | 0.934 |
| background | mendeley | 782 | 0.185 | 0.035 | 0.780 |
| bird | fbd | 1459 | 0.011 | 0.814 | 0.175 |
| bird | mendeley | 312 | 0.240 | 0.285 | 0.474 |
| drone | dut | 2245 | 0.967 | 0.005 | 0.028 |
| drone | mendeley | 485 | 0.951 | 0.000 | 0.049 |

## Hız ve boyut

- Model boyutu: 0.59 MB
- CUDA: kare başına 20 aday için 3.54 ms
- CPU (4 iş parçacığı): kare başına 20 aday için 56.25 ms

En emin 48 yanlış: errors_test.png (etiket: gerçek>tahmin olasılık)