"""Ek deney: Türkçe mini test kümesinde (10 paragraf) sistemlerin ölçülmesi.
Veri: data/tr_mini/tr_test.json  (ScienceIE test paragraflarının Türkçe çevirisi; İngilizce altın terimlerin
Türkçe karşılıkları. Çeviri ve eşleme yapay zekâ ile taslak hazırlanıp proje sahibince kontrol edilmiştir.)
Aynı 10 paragraf İngilizce özgün metinle de ölçülür; böylece dil değişince başarının ne kadar düştüğü görülür.
Değerlendirme terim düzeyindedir: her paragrafta (terim, tür) çiftlerinin kümesi karşılaştırılır.
  EN yüzey : İngilizce, küçük harfli terim metni
  TR yüzey : Türkçe, terim metinde geçtiği biçimiyle (eklerle): "maksimum normun" ≠ "maksimum normu"
  TR kök   : Türkçe, son sözcüğün çekim ekleri atılmış (src/turkce.py): ikisi de "maksimum norm"
Sistemler arayüzle aynı biçimde yüklenir (sözlük, CRF ve models/ altındaki tüm dil modelleri).
Kullanım: python scripts/turkce_degerlendirme.py
Çıktılar: results/turkce_mini.md, results/turkce_mini.json
"""
import json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split  # noqa: E402
from src.turkce import terim_koku, kucuk, _cozumleyici  # noqa: E402
from scripts.arayuz import sistemleri_yukle  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731


def prf(tp, n_p, n_g):
    P = tp / n_p if n_p else 0.0; R = tp / n_g if n_g else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    veri = json.load(open(D("data", "tr_mini", "tr_test.json"), encoding="utf-8"))["belgeler"]
    test = read_split(D("data", "test"))
    mroot = D("models")
    model_dirs = sorted(os.path.join(mroot, x) for x in os.listdir(mroot)
                        if os.path.isfile(os.path.join(mroot, x, "config.json"))) if os.path.isdir(mroot) else []
    sistemler = sistemleri_yukle(model_dirs)
    print("Kök bulucu:", "zeyrek" if _cozumleyici() else "kural tabanlı")
    sayac = {ad: {k: [0, 0, 0] for k in ("en", "tr_yuzey", "tr_kok")} for ad, _ in sistemler}
    ornekler = []
    for b in veri:
        en_text, en_spans = test[b["id"]]
        G = {"en": {(kucuk(en_text[s.start:s.end]), s.label) for s in en_spans},
             "tr_yuzey": {(kucuk(t["tr"]), t["tur"]) for t in b["terimler"]},
             "tr_kok": {(terim_koku(t["tr"], True), t["tur"]) for t in b["terimler"]}}
        for ad, f in sistemler:
            pe = {(kucuk(en_text[a:c]), l) for a, c, l in f(en_text)}
            pt = [(b["tr"][a:c], l) for a, c, l in f(b["tr"])]
            Pr = {"en": pe, "tr_yuzey": {(kucuk(s), l) for s, l in pt}, "tr_kok": {(terim_koku(s, True), l) for s, l in pt}}
            for k in G:
                sayac[ad][k][0] += len(Pr[k] & G[k]); sayac[ad][k][1] += len(Pr[k]); sayac[ad][k][2] += len(G[k])
            if ad.startswith("XLM"):
                ornekler += [(b["id"], s, terim_koku(s, True), l) for s, l in pt if (terim_koku(s, True), l) in G["tr_kok"]
                             and (kucuk(s), l) not in G["tr_yuzey"]]
    satir = ["| Sistem | EN F1 | TR yüzey F1 | TR kök F1 | Kökün katkısı |", "|---|---:|---:|---:|---:|"]
    out = {}
    for ad, _ in sistemler:
        r = {k: prf(*v) for k, v in sayac[ad].items()}
        out[ad] = {k: {"P": round(v[0], 3), "R": round(v[1], 3), "F1": round(v[2], 3)} for k, v in r.items()}
        satir.append(f"| {ad} | {r['en'][2]:.3f} | {r['tr_yuzey'][2]:.3f} | {r['tr_kok'][2]:.3f} | "
                     f"{r['tr_kok'][2] - r['tr_yuzey'][2]:+.3f} |")
    ng = {k: v[2] for k, v in sayac[sistemler[0][0]].items()}
    md = ["# Türkçe mini test kümesi (10 paragraf, terim düzeyinde F1, tür dahil)", "", *satir, "",
          f"Altın (terim, tür) sayısı: EN {ng['en']}, TR yüzey {ng['tr_yuzey']}, TR kök {ng['tr_kok']}. "
          "TR yüzeyde aynı terimin farklı ekli biçimleri ayrı sayılır; kök düzeyinde birleşir.",
          "Not: 10 paragraf küçük bir örneklemdir; sonuçlar öncü bulgu niteliğindedir. Türkçe çeviri ve terim eşlemesi "
          "yapay zekâ ile taslak hazırlanıp elle kontrol edilmiştir."]
    if ornekler:
        md += ["", "XLM-R: yalnızca kök düzeyinde doğru sayılan terimlerden örnekler:", ""]
        md += [f"- {d}: “{s}” → {k} ({l})" for d, s, k, l in ornekler[:10]]
    open(D("results", "turkce_mini.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(out, open(D("results", "turkce_mini.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n".join(md))


if __name__ == "__main__":
    main()
