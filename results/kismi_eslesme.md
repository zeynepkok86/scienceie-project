# Kısmi eşleşme (test, F1)

| Sistem | Tam (sınır+tür) | Örtüşme + tür | Örtüşme (tür yok) | Kısmi kazanç |
|---|---:|---:|---:|---:|
| Terim sözlüğü | 0.119 | 0.316 | 0.460 | +0.197 |
| CRF | 0.289 | 0.459 | 0.720 | +0.170 |
| BERT-base | 0.407 ± 0.016 | 0.576 ± 0.014 | 0.783 ± 0.002 | +0.169 |
| SciBERT | 0.402 ± 0.007 | 0.570 ± 0.008 | 0.780 ± 0.002 | +0.168 |

Kısmi kazanç = (örtüşme + tür) − tam. Büyükse sistem terimin yerini bulup sınırını kaçırıyor demektir.
Not: örtüşme ölçütü cömerttir (bir karakter yeterli); resmî sonuç olarak değil, hata kaynağını anlamak için verilir.
