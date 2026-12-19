"""Ek deney: öğrenme eğrisi. Eğitim verisi azaldıkça sözlük mü, etiketleyici mi daha çok etkileniyor?
Eğitim belgelerinin %10, %25, %50 ve %100'ü (iç içe alt kümeler, src/altkume.py) ile:
  - Terim sözlüğü ve CRF bu betikte eğitilir (ayarlar Aşama 4 ve 5a'da seçilenler; yeniden ayar yapılmaz).
  - SciBERT ayrıca GPU'da eğitilir, bu betik yalnızca sonuçlarını okur:
        python scripts/train_scibert.py --train_frac 0.1  --name scibert_p10
        python scripts/train_scibert.py --train_frac 0.25 --name scibert_p25
        python scripts/train_scibert.py --train_frac 0.5  --name scibert_p50
    %100 noktası Aşama 5b'deki results/scibert.json'dur.
Hiçbir ayar test kümesine bakılarak seçilmez; test yalnızca ölçüm için kullanılır.
Kullanım: python scripts/ogrenme_egrisi.py          (sözlük + CRF eğitir, ~3-4 dk)
          python scripts/ogrenme_egrisi.py --ciz    (yalnızca tablo + grafik; SciBERT bittikten sonra)
Çıktılar: results/ogrenme_egrisi.json, results/ogrenme_egrisi.md, results/fig_ogrenme_egrisi.png
"""
import json, os, shutil, statistics, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann  # noqa: E402
from src.gazetteer import Gazetteer  # noqa: E402
from src.altkume import alt_kume, ORANLAR  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
J = D("results", "ogrenme_egrisi.json")


def yaz(docs, out_dir, tahmin):
    shutil.rmtree(out_dir, ignore_errors=True); os.makedirs(out_dir)
    for doc_id, (text, _) in docs.items():
        write_ann(os.path.join(out_dir, doc_id + ".ann"), text, tahmin(text))


def olc(out_dir):
    m = evaluate(D("data", "test"), out_dir)
    return {"f1": m["boundary_type"]["overall"]["f1-score"], "P": m["boundary_type"]["overall"]["precision"],
            "R": m["boundary_type"]["overall"]["recall"], "sinir_f1": m["boundary_only"]["overall"]["f1-score"]}


def egit():
    from src.crf import CRFTagger
    train, test = read_split(D("data", "train")), read_split(D("data", "test"))
    gsel = json.load(open(D("results", "gazetteer.json"), encoding="utf-8"))["secilen"]
    csel = json.load(open(D("results", "crf.json"), encoding="utf-8"))["secilen"]
    out = {"gazetteer": {}, "crf": {}, "belge_sayisi": {}}
    tmp = D("preds", "tmp_egri")
    for oran in ORANLAR:
        alt = alt_kume(train, oran); key = str(oran)
        out["belge_sayisi"][key] = len(alt)
        t0 = time.time()
        gz = Gazetteer(stem=gsel["stem"], lower=gsel.get("lower", True)).fit(alt)
        ent = gz.entries(gsel["min_ratio"])
        yaz(test, tmp, lambda t: gz.predict(t, entries=ent))
        out["gazetteer"][key] = olc(tmp)
        tg = CRFTagger(csel["c1"], csel["c2"], gaz=gz if csel["gaz"] else None, gaz_ratio=gsel["min_ratio"]).fit(alt)
        yaz(test, tmp, tg.predict)
        out["crf"][key] = olc(tmp)
        print(f"%{oran * 100:.0f} ({len(alt)} belge): sözlük F1 {out['gazetteer'][key]['f1']:.3f}, "
              f"CRF F1 {out['crf'][key]['f1']:.3f}  ({time.time() - t0:.0f} sn)", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    json.dump(out, open(J, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def scibert_noktalari():
    """{oran: (ortalama F1, std, tohum sayısı)} – bulunan SciBERT sonuçlarından."""
    nok = {}
    for oran in ORANLAR:
        ad = "scibert" if oran == 1.0 else f"scibert_p{round(oran * 100)}"
        p = D("results", f"{ad}.json")
        if os.path.exists(p):
            f = [r["test"]["boundary_type"]["overall"]["f1-score"] for r in json.load(open(p, encoding="utf-8"))["runs"]]
            nok[str(oran)] = (statistics.mean(f), statistics.stdev(f) if len(f) > 1 else 0.0, len(f))
    return nok


def ciz():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    js = json.load(open(J, encoding="utf-8")); sb = scibert_noktalari()
    n = js["belge_sayisi"]; keys = [str(o) for o in ORANLAR]
    satir = ["| Eğitim | Belge | Terim sözlüğü | CRF | SciBERT |", "|---|---:|---:|---:|---:|"]
    for k in keys:
        s = f"{sb[k][0]:.3f} ± {sb[k][1]:.3f}" if k in sb else "–"
        satir.append(f"| %{float(k) * 100:.0f} | {n[k]} | {js['gazetteer'][k]['f1']:.3f} | {js['crf'][k]['f1']:.3f} | {s} |")
    md = ["# Öğrenme eğrisi (test, sınır+tür F1)", "", *satir, "",
          "Alt kümeler iç içedir ve tek bir karıştırma tohumuyla (0) seçilmiştir. SciBERT: 3 eğitim tohumu ortalaması ± std."]
    open(D("results", "ogrenme_egrisi.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [n[k] for k in keys]
    seri = [("Terim sözlüğü", "#257de0", x, [js["gazetteer"][k]["f1"] for k in keys], None),
            ("CRF", "#f47230", x, [js["crf"][k]["f1"] for k in keys], None)]
    if sb:
        ks = [k for k in keys if k in sb]
        seri.append(("SciBERT", "#6a4ce2", [n[k] for k in ks], [sb[k][0] for k in ks], [sb[k][1] for k in ks]))
    for ad, renk, xs, ys, e in seri:
        ax.errorbar(xs, ys, yerr=e, color=renk, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                    markeredgewidth=2, capsize=3, ecolor=renk, label=ad)
        ax.annotate(f"{ad}  {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TXT)
    ax.set_xscale("log"); ax.set_xticks(x, [f"{v}\n(%{float(k) * 100:.0f})" for v, k in zip(x, keys)])
    ax.minorticks_off(); ax.set_xlim(x[0] * 0.8, x[-1] * 2.2); ax.set_ylim(0, None)
    ax.set_xlabel("Eğitim belgesi sayısı (log ölçek)", color=TXT2); ax.set_ylabel("Test F1 (sınır+tür)", color=TXT2)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color(GRID)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=TXT2)
    ax.legend(frameon=False, loc="upper left", labelcolor=TXT, fontsize=9)
    fig.tight_layout(); fig.savefig(D("results", "fig_ogrenme_egrisi.png"), dpi=200); plt.close(fig)
    print("\nGrafik: results/fig_ogrenme_egrisi.png")


if __name__ == "__main__":
    if "--ciz" not in sys.argv:
        egit()
    ciz()
