# CNN değerlendirmesi: cnn3mb_zor2 (epoch 6), bölüm: test, 13411 kırpıntı

## Karışıklık matrisi (satır = gerçek, sütun = tahmin)

| | drone | bird | background |
|---|---|---|---|
| **drone** | 2070 | 14 | 646 |
| **bird** | 16 | 1182 | 573 |
| **background** | 241 | 196 | 8473 |

## Sınıf bazında

| Sınıf | Kesinlik | Duyarlılık | F1 | Adet |
|---|---|---|---|---|
| drone | 0.8896 | 0.7582 | **0.8187** | 2730 |
| bird | 0.8491 | 0.6674 | **0.7474** | 1771 |
| background | 0.8742 | 0.9510 | **0.9110** | 8910 |

Doğruluk: 0.8743

## Drone duyarlılığı: boyut ve arka plana göre

| Grup | Adet | Duyarlılık |
|---|---|---|
| size_bin=16-32 | 385 | 0.9351 |
| size_bin=32-64 | 849 | 0.9199 |
| size_bin=<16 | 15 | 0.6000 |
| size_bin=>=64 | 1481 | 0.6212 |
| background=karmaşık | 1380 | 0.6725 |
| background=sade | 1350 | 0.8459 |

## Kaynağa göre tahmin dağılımı (veri seti kısayolu kontrolü)

| Gerçek sınıf | Kaynak | Adet | → drone | → bird | → background |
|---|---|---|---|---|---|
| background | dut | 6526 | 0.036 | 0.009 | 0.956 |
| background | fbd | 1602 | 0.000 | 0.076 | 0.924 |
| background | mendeley | 782 | 0.012 | 0.022 | 0.967 |
| bird | fbd | 1459 | 0.008 | 0.754 | 0.239 |
| bird | mendeley | 312 | 0.016 | 0.263 | 0.721 |
| drone | dut | 2245 | 0.874 | 0.004 | 0.122 |
| drone | mendeley | 485 | 0.223 | 0.010 | 0.767 |

## Hız ve boyut

- Model boyutu: 0.59 MB
- CUDA: kare başına 20 aday için 0.95 ms
- CPU (4 iş parçacığı): kare başına 20 aday için 8.00 ms

En emin 48 yanlış: errors_test.png (etiket: gerçek>tahmin olasılık)