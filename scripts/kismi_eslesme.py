"""Ek analiz: kısmi (örtüşmeli) eşleşme ölçütü.
Resmî ölçüt bir terimi yalnızca başlangıç ve bitişi birebir aynıysa doğru sayar.
Burada üç ölçüt yan yana verilir:
  tam            : aralık + tür birebir aynı (resmî ölçütün kendi sayımımızla karşılığı)
  örtüşme + tür  : tahmin, aynı türden bir altın terimle en az bir karakter örtüşüyor
  örtüşme        : tür fark etmeksizin örtüşme (yalnızca "yeri bulundu mu")
P = ölçüte göre doğru sayılan tahmin / tüm tahminler
R = ölçüte göre bulunmuş sayılan altın terim / tüm altın terimler
Birden çok tohum (seed) varsa ortalama ± standart sapma verilir.
Kullanım: python scripts/kismi_eslesme.py
Çıktılar: results/kismi_eslesme.md, results/kismi_eslesme.json
"""
import json, os, statistics, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
SISTEMLER = [("Terim sözlüğü", ["gazetteer"]), ("CRF", ["crf"]),
             ("BERT-base", ["bert_seed13", "bert_seed42", "bert_seed2026"]),
             ("SciBERT", ["scibert_seed13", "scibert_seed42", "scibert_seed2026"])]


def read_pred(path):
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if p[0].startswith("T"):
                lab, s, e = p[1].split()[:3]
                out.add((int(s), int(e), lab))
    return out


def ort(a, b):
    return a[0] < b[1] and b[0] < a[1]


def prf(dogru_p, n_p, dogru_g, n_g):
    P = dogru_p / n_p if n_p else 0.0
    R = dogru_g / n_g if n_g else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def olc(run, test):
    c = {k: [0, 0] for k in ("tam", "ortusme_tur", "ortusme")}  # [doğru tahmin, bulunan altın]
    n_p = n_g = 0
    for doc_id, (_, gold) in test.items():
        G = {(s.start, s.end, s.label) for s in gold}
        P = read_pred(D("preds", run, "test", doc_id + ".ann"))
        n_p += len(P); n_g += len(G)
        for p in P:
            c["tam"][0] += p in G
            c["ortusme_tur"][0] += any(ort(p, g) and p[2] == g[2] for g in G)
            c["ortusme"][0] += any(ort(p, g) for g in G)
        for g in G:
            c["tam"][1] += g in P
            c["ortusme_tur"][1] += any(ort(p, g) and p[2] == g[2] for p in P)
            c["ortusme"][1] += any(ort(p, g) for p in P)
    return {k: prf(v[0], n_p, v[1], n_g) for k, v in c.items()}


def main():
    test = read_split(D("data", "test"))
    sonuc, satirlar = {}, []
    for ad, runs in SISTEMLER:
        runs = [r for r in runs if os.path.isdir(D("preds", r, "test"))]
        if not runs:
            print(f"Atlandı (tahmin klasörü yok): {ad}")
            continue
        olcumler = [olc(r, test) for r in runs]
        sonuc[ad] = {}
        hucre = []
        for k in ("tam", "ortusme_tur", "ortusme"):
            f1 = [o[k][2] for o in olcumler]
            P = statistics.mean(o[k][0] for o in olcumler); R = statistics.mean(o[k][1] for o in olcumler)
            sd = statistics.stdev(f1) if len(f1) > 1 else 0.0
            sonuc[ad][k] = {"P": round(P, 3), "R": round(R, 3), "F1": round(statistics.mean(f1), 3), "F1_std": round(sd, 3)}
            hucre.append(f"{statistics.mean(f1):.3f}" + (f" ± {sd:.3f}" if len(f1) > 1 else ""))
        kazanc = sonuc[ad]["ortusme_tur"]["F1"] - sonuc[ad]["tam"]["F1"]
        satirlar.append(f"| {ad} | {' | '.join(hucre)} | +{kazanc:.3f} |")
    md = ["# Kısmi eşleşme (test, F1)", "",
          "| Sistem | Tam (sınır+tür) | Örtüşme + tür | Örtüşme (tür yok) | Kısmi kazanç |",
          "|---|---:|---:|---:|---:|", *satirlar, "",
          "Kısmi kazanç = (örtüşme + tür) − tam. Büyükse sistem terimin yerini bulup sınırını kaçırıyor demektir.",
          "Not: örtüşme ölçütü cömerttir (bir karakter yeterli); resmî sonuç olarak değil, hata kaynağını anlamak için verilir."]
    open(D("results", "kismi_eslesme.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(sonuc, open(D("results", "kismi_eslesme.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
