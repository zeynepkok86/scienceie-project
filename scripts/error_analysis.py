"""Adım 4: Hata analizi. Her sistemin test tahminleri altın etiketlerle karşılaştırılır.
Hata türleri (tahmin bazında / altın bazında):
  doğru            : aralık ve tür aynı
  yanlış_tür       : aralık aynı, tür farklı
  sınır_hatası     : altınla örtüşüyor ama aralık farklı
  yanlış_pozitif   : hiçbir altın terimle örtüşmüyor
  kaçırılan        : altın terimle örtüşen hiçbir tahmin yok
Ayrıca duyarlılık: eğitimde görülen / görülmeyen terimler ve terim uzunluğuna göre.
Kullanım: python scripts/error_analysis.py gazetteer crf scibert_seed42
Çıktılar: results/error_analysis.md, results/error_analysis.json
"""
import collections, json, os, random, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, read_doc  # noqa: E402
from src.bio import tokenize  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731


def read_pred(path):
    spans = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if p[0].startswith("T"):
                lab, s, e = p[1].split()[:3]
                spans.append((int(s), int(e), lab))
    return spans


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def analyse(system, test, train_vocab):
    cnt = collections.Counter(); ex = collections.defaultdict(list)
    seen = collections.Counter(); seen_hit = collections.Counter()
    bylen = collections.Counter(); bylen_hit = collections.Counter()
    confusion = collections.Counter()
    for doc_id, (text, gold) in test.items():
        G = {(s.start, s.end, s.label) for s in gold}
        P = set(read_pred(D("preds", system, "test", doc_id + ".ann")))
        gspans = {(a, b) for a, b, _ in G}
        for p in P:
            if p in G:
                cnt["doğru"] += 1
            elif (p[0], p[1]) in gspans:
                cnt["yanlış_tür"] += 1
                g = next(g for g in G if g[:2] == p[:2]); confusion[(g[2], p[2])] += 1
                ex["yanlış_tür"].append(f"“{text[p[0]:p[1]]}” altın={g[2]} tahmin={p[2]}")
            elif any(overlaps(p, g) for g in G):
                cnt["sınır_hatası"] += 1
                g = max((g for g in G if overlaps(p, g)), key=lambda g: min(p[1], g[1]) - max(p[0], g[0]))
                ex["sınır_hatası"].append(f"altın “{text[g[0]:g[1]]}” ({g[2]}) / tahmin “{text[p[0]:p[1]]}” ({p[2]})")
            else:
                cnt["yanlış_pozitif"] += 1
                ex["yanlış_pozitif"].append(f"“{text[p[0]:p[1]]}” ({p[2]})")
        for g in G:
            if not any(overlaps(p, g) for p in P):
                cnt["kaçırılan"] += 1
                ex["kaçırılan"].append(f"“{text[g[0]:g[1]]}” ({g[2]})")
            hit = g in P
            key = "görülen" if tuple(t.lower() for t, _, _ in tokenize(text[g[0]:g[1]])) in train_vocab else "görülmeyen"
            seen[key] += 1; seen_hit[key] += hit
            n = len(tokenize(text[g[0]:g[1]])); L = "1" if n == 1 else "2-3" if n <= 3 else "4+"
            bylen[L] += 1; bylen_hit[L] += hit
    rng = random.Random(0)
    return {"sayim": dict(cnt),
            "duyarlilik_gorulen": {k: round(seen_hit[k] / seen[k], 3) for k in seen}, "adet_gorulen": dict(seen),
            "duyarlilik_uzunluk": {k: round(bylen_hit[k] / bylen[k], 3) for k in sorted(bylen)}, "adet_uzunluk": dict(bylen),
            "tur_karisikligi": {f"{a}->{b}": v for (a, b), v in confusion.most_common()},
            "ornekler": {k: rng.sample(v, min(6, len(v))) for k, v in ex.items()}}


def main():
    systems = sys.argv[1:] or ["gazetteer", "crf"]
    train, test = read_split(D("data", "train")), read_split(D("data", "test"))
    vocab = {tuple(t.lower() for t, _, _ in tokenize(text[s.start:s.end])) for text, sp in train.values() for s in sp}
    res = {s: analyse(s, test, vocab) for s in systems if os.path.isdir(D("preds", s, "test"))}
    json.dump(res, open(D("results", "error_analysis.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    cats = ["doğru", "yanlış_tür", "sınır_hatası", "yanlış_pozitif", "kaçırılan"]
    L = ["## Hata türleri (test)", "", "| Sistem | " + " | ".join(cats) + " |", "|---" * (len(cats) + 1) + "|"]
    L += [f"| {s} | " + " | ".join(str(r["sayim"].get(c, 0)) for c in cats) + " |" for s, r in res.items()]
    L += ["", "Not: İlk dört sütun **tahmin** bazında (her tahmin tam olarak bir sütuna düşer; toplamları = tahmin sayısı), "
          "'kaçırılan' ise **altın terim** bazında sayılır (hiçbir tahminle örtüşmeyen altın terimler). "
          "Bu nedenle satır toplamı test kümesindeki terim sayısına eşit değildir."]
    L += ["", "## Tam doğru (sınır+tür) duyarlılık: eğitimde görülen / görülmeyen terimler", "",
          "| Sistem | görülen | görülmeyen |", "|---|---:|---:|"]
    L += [f"| {s} | {r['duyarlilik_gorulen'].get('görülen')} | {r['duyarlilik_gorulen'].get('görülmeyen')} |" for s, r in res.items()]
    any_r = next(iter(res.values()))
    L += [f"", f"(adet: {any_r['adet_gorulen']})", "", "## Terim uzunluğuna (belirteç) göre duyarlılık", "",
          "| Sistem | 1 | 2-3 | 4+ |", "|---|---:|---:|---:|"]
    L += [f"| {s} | " + " | ".join(str(r["duyarlilik_uzunluk"].get(k)) for k in ("1", "2-3", "4+")) + " |" for s, r in res.items()]
    L += [f"", f"(adet: {any_r['adet_uzunluk']})"]
    for s, r in res.items():
        L += ["", f"## {s}: tür karışıklığı (altın->tahmin)", "", ", ".join(f"{k}: {v}" for k, v in r["tur_karisikligi"].items())]
        for k, v in r["ornekler"].items():
            L += ["", f"**{k} örnekleri**", ""] + [f"- {x}" for x in v]
    open(D("results", "error_analysis.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()