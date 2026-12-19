| Karşılaştırma | F1 farkı (B − A) | %95 güven aralığı | p (tek yönlü) |
|---|---:|---:|---:|
| Terim sözlüğü → CRF | +0.170 | [+0.140, +0.199] | < 0.0001 |
| CRF → SciBERT | +0.114 | [+0.083, +0.145] | < 0.0001 |
| CRF → BERT-base | +0.118 | [+0.088, +0.149] | < 0.0001 |
| BERT-base → SciBERT | -0.005 | [-0.020, +0.010] | 0.2711 |

Belge düzeyinde eşleştirilmiş bootstrap, 10000 yeniden örnekleme. Güven aralığı 0'ı içeriyorsa fark istatistiksel olarak anlamlı değildir.
