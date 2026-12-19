"""Adım 3a: CRF dizi etiketleyici.
c1/c2 düzenlileştirme ve sözlük özniteliği geliştirme kümesinde seçilir; test bir kez raporlanır.
    python scripts/run_crf.py               # asıl deney (~5 dk)
    python scripts/run_crf.py --sizintili   # ilk (hatalı) denemeyi yeniden üretir (~2 dk)
Çıktılar: results/crf_dev_grid.md, results/crf_test.md, results/crf.json, preds/crf/{dev,test}/
"""
import json, os, shutil, sys, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann  # noqa: E402
from src.gazetteer import Gazetteer  # noqa: E402
from src.crf import CRFTagger  # noqa: E402
from src.evaluate import evaluate, fmt  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731


def run(tagger, docs, out_dir):
    shutil.rmtree(out_dir, ignore_errors=True); os.makedirs(out_dir)
    for doc_id, (text, _) in docs.items():
        write_ann(os.path.join(out_dir, doc_id + ".ann"), text, tagger.predict(text))


def leaky_experiment(train, dev, gz, sel):
    """İlk (hatalı) deneme: sözlük özniteliği eğitimin tamamından kurulan sözlükle üretilir."""
    lines = ["| Sözlük özniteliği (sızıntılı) | c1 | c2 | P | R | F1 |", "|---|---:|---:|---:|---:|---:|"]
    for c1, c2 in ((0.05, 0.05), (0.1, 0.1), (0.5, 0.5)):
        tg = CRFTagger(c1, c2, gaz=gz, gaz_ratio=sel["min_ratio"]).fit(train, n_folds=0)
        run(tg, dev, D("preds", "tmp"))
        m = evaluate(D("data", "dev"), D("preds", "tmp"))["boundary_type"]["overall"]
        lines.append(f"| evet (sızıntılı) | {c1} | {c2} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1-score']:.3f} |")
        print(lines[-1], flush=True)
    shutil.rmtree(D("preds", "tmp"))
    open(D("results", "crf_dev_grid_sizintili_ilk_deneme.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def main():
    train, dev, test = (read_split(D("data", s)) for s in ("train", "dev", "test"))
    # Sözlük ayarları Aşama 4'te geliştirme kümesinde seçilenden alınır
    sel = json.load(open(D("results", "gazetteer.json"), encoding="utf-8"))["secilen"]
    gz = Gazetteer(stem=sel["stem"], lower=sel.get("lower", True)).fit(train)
    if "--sizintili" in sys.argv:
        return leaky_experiment(train, dev, gz, sel)
    rows, best = [], None
    for use_gaz in (False, True):
        for c1, c2 in ((0.05, 0.05), (0.1, 0.1), (0.5, 0.5), (1.0, 0.1), (1.0, 1.0)):
            t0 = time.time()
            tg = CRFTagger(c1, c2, gaz=gz if use_gaz else None, gaz_ratio=sel["min_ratio"]).fit(train)
            run(tg, dev, D("preds", "tmp"))
            m = evaluate(D("data", "dev"), D("preds", "tmp"))["boundary_type"]["overall"]
            rows.append((use_gaz, c1, c2, m["precision"], m["recall"], m["f1-score"], time.time() - t0))
            print(rows[-1], flush=True)
            if best is None or m["f1-score"] > best[-1]:
                best = (use_gaz, c1, c2, m["f1-score"])
    shutil.rmtree(D("preds", "tmp"))
    lines = ["| Sözlük özniteliği | c1 | c2 | P | R | F1 | süre (sn) |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {'evet' if g else 'hayır'} | {a} | {b} | {p:.3f} | {r:.3f} | {f:.3f} | {t:.0f} |" for g, a, b, p, r, f, t in rows]
    open(D("results", "crf_dev_grid.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    use_gaz, c1, c2, _ = best
    print(f"\nSeçilen: sözlük={use_gaz}, c1={c1}, c2={c2}")
    tg = CRFTagger(c1, c2, gaz=gz if use_gaz else None, gaz_ratio=sel["min_ratio"]).fit(train)
    out = {"secilen": {"gaz": use_gaz, "c1": c1, "c2": c2}}
    for name, docs in (("dev", dev), ("test", test)):
        run(tg, docs, D("preds", "crf", name))
        out[name] = evaluate(D("data", name), D("preds", "crf", name))
        print(f"\n== CRF, {name} ==\n" + fmt(out[name]))
    # En etkili öznitelikler (rapor için)
    top = sorted(tg.crf.state_features_.items(), key=lambda kv: -abs(kv[1]))[:30]
    out["top_features"] = [[a, b, round(w, 3)] for (a, b), w in top]
    json.dump(out, open(D("results", "crf.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(D("results", "crf_test.md"), "w", encoding="utf-8").write(
        f"CRF (sözlük özniteliği={use_gaz}, c1={c1}, c2={c2}), test kümesi\n\n```\n{fmt(out['test'])}\n```\n")


if __name__ == "__main__":
    main()
