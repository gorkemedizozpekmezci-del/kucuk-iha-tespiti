# Hata çözümlemesi (DUT test, bizim sistem: cnn3mb, eşik 0,5, birleştirme 0,5)

| Boyut | Arka plan | Adet | Bulundu | Kaçırıldı: aday yok | Kaçırıldı: CNN reddetti |
|---|---|---|---|---|---|
| <16 | karmaşık | 4 | 1.000 | 0.000 | 0.000 |
| <16 | sade | 11 | 0.818 | 0.182 | 0.000 |
| 16-32 | karmaşık | 119 | 0.118 | 0.857 | 0.025 |
| 16-32 | sade | 266 | 0.902 | 0.083 | 0.015 |
| 32-64 | karmaşık | 395 | 0.081 | 0.828 | 0.091 |
| 32-64 | sade | 448 | 0.879 | 0.069 | 0.051 |
| >=64 | karmaşık | 595 | 0.356 | 0.472 | 0.171 |
| >=64 | sade | 407 | 0.826 | 0.047 | 0.128 |
| toplam | | 2245 | 0.553 | 0.349 | 0.098 |

Yanlış alarm: 877 (görüntü başına 0.399)