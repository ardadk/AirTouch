# Değerlendirme sonuçları

Kaynak: **sentetik veri**, 1440 kare. `python scripts/evaluate.py --synthetic` ile yeniden üretilir.

| Ölçüt | Değer |
|---|---|
| Genel doğruluk (ham, tek kare) | 1.000 |
| Genel doğruluk (çoğunluk oylaması) | 1.000 |
| Ortalama gecikme | 6.68 ms |
| %95 gecikme | 8.48 ms |
| İşlem hızı (1000 / ortalama gecikme) | 149.7 FPS |

| Hareket | Kare | Ham doğruluk | Filtreli doğruluk |
|---|---|---|---|
| POINT | 240 | 1.000 | 1.000 |
| FIST | 240 | 1.000 | 1.000 |
| TWO | 240 | 1.000 | 1.000 |
| THREE | 240 | 1.000 | 1.000 |
| PALM | 240 | 1.000 | 1.000 |
| NONE | 240 | 1.000 | 1.000 |

| Adım | Ortalama (ms) |
|---|---|
| onisleme | 0.31 |
| segmentasyon | 0.60 |
| arka_plan | 0.00 |
| morfoloji | 4.81 |
| kontur | 0.41 |
| oznitelik | 0.18 |

![Karışıklık matrisi](figures/confusion_matrix.png)
![Hareket başına doğruluk](figures/per_class_accuracy.png)
![Gecikme](figures/latency_hist.png)
![Adım süreleri](figures/stage_timings.png)
