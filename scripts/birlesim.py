"""Ek deney: terim sözlüğü + SciBERT birleşimi (yeniden eğitim yok, tahminler sonradan birleştirilir).
Gerekçe: Hata analizinde sözlük, eğitimde görülmüş terimlerde SciBERT'ten daha yüksek duyarlılığa sahipti
(0,674'e karşı 0,531), görülmeyen terimlerde ise neredeyse hiç bulamıyordu. İkisi birbirini tamamlayabilir mi?
Kurallar (S = SciBERT tahmini, G = sözlük eşleşmesi):
  ekle      : hiçbir S ile örtüşmeyen G'ler eklenir
  oncelik   : G, örtüştüğü S'lerin yerine geçer (sözlüğe güvenilir)
  tur       : S ile aralığı birebir aynı olan G varsa S'nin türü sözlüğün türüyle değiştirilir
  tur+ekle  : ikisi birlikte
Sözlük girdileri güvene göre süzülür: etiketlenme oranı >= r ve eğitimde en az m kez etiketlenmiş.
Kural, r ve m yalnızca GELİŞTİRME kümesinde (3 tohum ortalaması) seçilir; test bir kez ölçülür.
Kullanım: python scripts/birlesim.py               (taban: SciBERT, results/scibert.json)
          python scripts/birlesim.py --taban bert  (BERT-base ile)
Çıktılar: results/birlesim_dev_grid.md, results/birlesim.md, results/birlesim.json, preds/{taban}_gaz_seed{S}/
"""
import json, os, random, shutil, statistics, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann, Span  # noqa: E402
from src.gazetteer import Gazetteer  # noqa: E402
from src.evaluate import evaluate, fmt  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
KURALLAR = ("ekle", "oncelik", "tur", "tur+ekle")
ORANLAR = (0.1, 0.3, 0.5, 0.7, 0.9)
SAYILAR = (1, 2, 3)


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


def birlestir(S, G, kural):
    S = set(S)
    if kural in ("tur", "tur+ekle"):
        gt = {(a, b): t for a, b, t in G}
        S = {(a, b, gt.get((a, b), t)) for a, b, t in S}
    if kural in ("ekle", "tur+ekle"):
        S |= {g for g in G if not any(ort(g, s) for s in S)}
    if kural == "oncelik":
        S = {s for s in S if not any(ort(g, s) for g in G)} | set(G)
    return S


def f1(tahmin, altin):
    tp = sum(len(tahmin[d] & altin[d]) for d in altin)
    n = sum(len(tahmin[d]) for d in altin) + sum(len(altin[d]) for d in altin)
    return 2 * tp / n if n else 0.0


def main():
    taban = sys.argv[sys.argv.index("--taban") + 1] if "--taban" in sys.argv else "scibert"
    js = json.load(open(D("results", f"{taban}.json"), encoding="utf-8"))
    runs = [f"{taban}_seed{r['seed']}" for r in js["runs"]] if "runs" in js else [taban]
    train = read_split(D("data", "train"))
    veri = {k: read_split(D("data", k)) for k in ("dev", "test")}
    altin = {k: {d: {(s.start, s.end, s.label) for s in sp} for d, (_, sp) in v.items()} for k, v in veri.items()}
    sel = json.load(open(D("results", "gazetteer.json"), encoding="utf-8"))["secilen"]
    gz = Gazetteer(stem=sel["stem"], lower=sel.get("lower", True)).fit(train)
    taban_p = {k: {r: {d: read_pred(D("preds", r, k, d + ".ann")) for d in veri[k]} for r in runs} for k in veri}

    def gaz_tahmin(k, r, m):
        ent = gz.entries(r, m)
        return {d: {(s.start, s.end, s.label) for s in gz.predict(t, entries=ent)} for d, (t, _) in veri[k].items()}

    # 1) Geliştirme kümesinde ızgara
    base_dev = statistics.mean(f1(taban_p["dev"][r], altin["dev"]) for r in runs)
    grid = []
    for r in ORANLAR:
        for m in SAYILAR:
            G = gaz_tahmin("dev", r, m)
            for kural in KURALLAR:
                v = statistics.mean(f1({d: birlestir(taban_p["dev"][x][d], G[d], kural) for d in G}, altin["dev"]) for x in runs)
                grid.append((v, kural, r, m))
    grid.sort(reverse=True)
    lines = [f"Taban ({taban}, birleştirmesiz) geliştirme F1: {base_dev:.3f}", "",
             "| Kural | oran ≥ | en az | Geliştirme F1 | Fark |", "|---|---:|---:|---:|---:|"]
    lines += [f"| {k} | {r} | {m} | {v:.3f} | {v - base_dev:+.3f} |" for v, k, r, m in grid[:12]]
    lines += ["", "En kötü 3:"] + [f"| {k} | {r} | {m} | {v:.3f} | {v - base_dev:+.3f} |" for v, k, r, m in grid[-3:]]
    open(D("results", "birlesim_dev_grid.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    best_v, kural, r, m = grid[0]
    print(f"\nSeçilen (geliştirme kümesine göre): kural={kural}, oran≥{r}, en az {m}")

    # 2) Seçilen ayarla test (bir kez); resmi betikle ölçülür
    out = {"taban": taban, "secilen": {"kural": kural, "oran": r, "en_az": m, "dev_f1": best_v, "taban_dev_f1": base_dev}, "test": {}}
    G = gaz_tahmin("test", r, m)
    res_b, res_h, hyb_p = [], [], {}
    for x in runs:
        hdir = D("preds", x.replace(taban, f"{taban}_gaz", 1), "test")
        shutil.rmtree(hdir, ignore_errors=True); os.makedirs(hdir)
        hyb_p[x] = {}
        for d, (t, _) in veri["test"].items():
            spans = birlestir(taban_p["test"][x][d], G[d], kural); hyb_p[x][d] = spans
            write_ann(os.path.join(hdir, d + ".ann"), t, [Span(a, b, l) for a, b, l in sorted(spans)])
        res_b.append(evaluate(D("data", "test"), D("preds", x, "test")))
        res_h.append(evaluate(D("data", "test"), hdir))
        out["test"][x] = {"taban": res_b[-1], "birlesim": res_h[-1]}

    def ms(res, get):
        v = [get(z) for z in res]
        return f"{statistics.mean(v):.3f}" + (f" ± {statistics.stdev(v):.3f}" if len(v) > 1 else "")
    g = lambda k, m="f1-score": (lambda z: z["boundary_type"][k][m])  # noqa: E731
    cols = [g("overall", "precision"), g("overall", "recall"), g("overall"), g("Process"), g("Task"), g("Material")]
    tab = ["| Sistem | P | R | F1 (sınır+tür) | Süreç F1 | Görev F1 | Malzeme F1 |", "|---|---:|---:|---:|---:|---:|---:|",
           f"| {taban} | " + " | ".join(ms(res_b, c) for c in cols) + " |",
           f"| {taban} + sözlük ({kural}, oran≥{r}, en az {m}) | " + " | ".join(ms(res_h, c) for c in cols) + " |"]

    # 3) Belge düzeyinde eşleştirilmiş bootstrap (taban -> birleşim)
    docs = sorted(altin["test"]); A = altin["test"]
    cnt = lambda P: {d: (len(P[d] & A[d]), len(P[d]), len(A[d])) for d in docs}  # noqa: E731
    cb = [cnt(taban_p["test"][x]) for x in runs]; ch = [cnt(hyb_p[x]) for x in runs]
    sf = lambda cs, s: statistics.mean(  # noqa: E731
        (2 * sum(c[d][0] for d in s) / max(1, sum(c[d][1] + c[d][2] for d in s))) for c in cs)
    rng = random.Random(2026); B = 10000
    diff = sf(ch, docs) - sf(cb, docs)
    ds = sorted(sf(ch, s) - sf(cb, s) for s in ([rng.choice(docs) for _ in docs] for _ in range(B)))
    lo, hi = ds[int(0.025 * B)], ds[int(0.975 * B)]
    p = sum(d <= 0 for d in ds) / B if diff >= 0 else sum(d >= 0 for d in ds) / B
    p_str = f"< {1 / B:.4f}" if p == 0 else f"{p:.4f}"
    boot = f"Bootstrap ({B} örnekleme): fark {diff:+.3f}, %95 GA [{lo:+.3f}, {hi:+.3f}], p (tek yönlü) {p_str}"
    out["bootstrap"] = {"fark": diff, "ga95": [lo, hi], "p": p}
    md = [f"# Sözlük + {taban} birleşimi (test)", "", *tab, "", boot, "",
          f"Kural ve eşikler geliştirme kümesinde seçildi (taban {base_dev:.3f} → {best_v:.3f}); test bir kez ölçüldü."]
    open(D("results", "birlesim.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(out, open(D("results", "birlesim.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n" + "\n".join(md))
    print(f"\nTohum {runs[0]} birleşim ayrıntısı:\n" + fmt(res_h[0]))


if __name__ == "__main__":
    main()
