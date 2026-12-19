# Sözlük + scibert birleşimi (test)

| Sistem | P | R | F1 (sınır+tür) | Süreç F1 | Görev F1 | Malzeme F1 |
|---|---:|---:|---:|---:|---:|---:|
| scibert | 0.369 ± 0.006 | 0.444 ± 0.014 | 0.403 ± 0.007 | 0.392 ± 0.007 | 0.076 ± 0.027 | 0.479 ± 0.009 |
| scibert + sözlük (tur, oran≥0.1, en az 2) | 0.368 ± 0.007 | 0.442 ± 0.013 | 0.402 ± 0.007 | 0.391 ± 0.005 | 0.076 ± 0.025 | 0.477 ± 0.007 |

Bootstrap (10000 örnekleme): fark -0.001, %95 GA [-0.004, +0.002], p (tek yönlü) 0.2907

Kural ve eşikler geliştirme kümesinde seçildi (taban 0.492 → 0.493); test bir kez ölçüldü.
