"""Adım 2: terim sözlüğü yöntemi.
- Varyantlar: tam eşleşme (küçük harf) / basit çoğul eki atma; etiketlenme oranı eşiği.
- Eşik ve varyant geliştirme kümesinde seçilir, test kümesinde bir kez raporlanır.
Çıktılar: results/gazetteer_dev_grid.md, results/gazetteer_test.md, results/gazetteer.json, preds/gazetteer/{dev,test}/
"""
import json, os, shutil, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann  # noqa: E402
from src.gazetteer import Gazetteer  # noqa: E402
from src.evaluate import evaluate, fmt  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731


def predict_split(gz, docs, out_dir, **kw):
    shutil.rmtree(out_dir, ignore_errors=True); os.makedirs(out_dir)
    entries = gz.entries(kw.get("min_ratio", 0.0), kw.get("min_count", 1))
    for doc_id, (text, _) in docs.items():
        write_ann(os.path.join(out_dir, doc_id + ".ann"), text, gz.predict(text, entries=entries))
    return len(entries)


def main():
    train, dev, test = (read_split(D("data", s)) for s in ("train", "dev", "test"))
    rows, best = [], None
    for lower in (True, False):
        for stem in (False, True):
            gz = Gazetteer(stem=stem, lower=lower).fit(train)
            for r in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7):
                n = predict_split(gz, dev, D("preds", "tmp"), min_ratio=r)
                m = evaluate(D("data", "dev"), D("preds", "tmp"))["boundary_type"]["overall"]
                rows.append((lower, stem, r, n, m["precision"], m["recall"], m["f1-score"]))
                if best is None or m["f1-score"] > best[-1]:
                    best = (lower, stem, r, m["f1-score"])
    shutil.rmtree(D("preds", "tmp"))
    lines = ["| Küçük harfe çevirme | Çoğul eki atma | Oran eşiği | Sözlük boyutu | P | R | F1 |", "|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {'evet' if lo else 'hayır (harf duyarlı)'} | {'evet' if s else 'hayır'} | {r} | {n} | {p:.3f} | {rc:.3f} | {f:.3f} |"
              for lo, s, r, n, p, rc, f in rows]
    open(D("results", "gazetteer_dev_grid.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    lower, stem, r, _ = best
    print(f"\nSeçilen ayar (geliştirme kümesine göre): küçük harf={lower}, çoğul eki atma={stem}, eşik={r}")
    gz = Gazetteer(stem=stem, lower=lower).fit(train)
    out = {"secilen": {"lower": lower, "stem": stem, "min_ratio": r}}
    for name, docs in (("dev", dev), ("test", test)):
        predict_split(gz, docs, D("preds", "gazetteer", name), min_ratio=r)
        res = evaluate(D("data", name), D("preds", "gazetteer", name))
        out[name] = res
        print(f"\n== Sözlük yöntemi, {name} ==\n" + fmt(res))
    # Ek: süzgeçsiz sözlük testte (kıyas için)
    predict_split(gz, test, D("preds", "tmp"), min_ratio=0.0)
    out["test_suzgecsiz"] = evaluate(D("data", "test"), D("preds", "tmp")); shutil.rmtree(D("preds", "tmp"))
    json.dump(out, open(D("results", "gazetteer.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    open(D("results", "gazetteer_test.md"), "w", encoding="utf-8").write(
        f"Sözlük yöntemi (küçük harf={lower}, çoğul eki atma={stem}, oran eşiği={r}), test kümesi\n\n```\n{fmt(out['test'])}\n```\n"
        f"\nSüzgeçsiz sözlük, test kümesi\n\n```\n{fmt(out['test_suzgecsiz'])}\n```\n")


if __name__ == "__main__":
    main()
