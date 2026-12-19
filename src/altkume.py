"""Öğrenme eğrisi için eğitim alt kümeleri.
Belgeler sabit bir tohumla (0) bir kez karıştırılır ve ilk k belge alınır. Böylece alt kümeler iç içedir:
%10'luk küme %25'liğin, %25'lik küme %50'liğin içindedir. Tüm sistemler aynı belgeleri görür.
"""
import random

ORANLAR = (0.1, 0.25, 0.5, 1.0)


def alt_kume(docs, oran, tohum=0):
    ids = sorted(docs)
    random.Random(tohum).shuffle(ids)
    secilen = set(ids[:max(1, round(len(ids) * oran))])
    # Seçilen belgeler özgün sırasıyla döner: %100'de sonuç, ana deneylerle birebir aynı olur
    # (sözlükte eşit sayılı türlerin seçimi ve CRF'deki katlama belge sırasına bağlıdır).
    return {d: v for d, v in docs.items() if d in secilen}
