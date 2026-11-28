# CNN değerlendirmesi: cnn3mb (epoch 26), bölüm: test, 13411 kırpıntı

## Karışıklık matrisi (satır = gerçek, sütun = tahmin)

| | drone | bird | background |
|---|---|---|---|
| **drone** | 2611 | 16 | 103 |
| **bird** | 43 | 1201 | 527 |
| **background** | 389 | 196 | 8325 |

## Sınıf bazında

| Sınıf | Kesinlik | Duyarlılık | F1 | Adet |
|---|---|---|---|---|
| drone | 0.8580 | 0.9564 | **0.9046** | 2730 |
| bird | 0.8500 | 0.6781 | **0.7544** | 1771 |
| background | 0.9296 | 0.9343 | **0.9320** | 8910 |

Doğruluk: 0.9050

## Drone duyarlılığı: boyut ve arka plana göre

| Grup | Adet | Duyarlılık |
|---|---|---|
| size_bin=16-32 | 385 | 0.9974 |
| size_bin=32-64 | 849 | 0.9812 |
| size_bin=<16 | 15 | 1.0000 |
| size_bin=>=64 | 1481 | 0.9311 |
| background=karmaşık | 1380 | 0.9304 |
| background=sade | 1350 | 0.9830 |

## Kaynağa göre tahmin dağılımı (veri seti kısayolu kontrolü)

| Gerçek sınıf | Kaynak | Adet | → drone | → bird | → background |
|---|---|---|---|---|---|
| background | dut | 6526 | 0.030 | 0.012 | 0.958 |
| background | fbd | 1602 | 0.007 | 0.061 | 0.933 |
| background | mendeley | 782 | 0.233 | 0.029 | 0.738 |
| bird | fbd | 1459 | 0.008 | 0.763 | 0.229 |
| bird | mendeley | 312 | 0.099 | 0.282 | 0.619 |
| drone | dut | 2245 | 0.963 | 0.007 | 0.030 |
| drone | mendeley | 485 | 0.926 | 0.000 | 0.074 |

## Hız ve boyut

- Model boyutu: 0.59 MB
- CUDA: kare başına 20 aday için 4.95 ms
- CPU (4 iş parçacığı): kare başına 20 aday için 30.36 ms

En emin 48 yanlış: errors_test.png (etiket: gerçek>tahmin olasılık)