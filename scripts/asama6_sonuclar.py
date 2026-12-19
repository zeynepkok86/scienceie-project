"""Aşama 6: Ana sonuç tablosu ve istatistiksel karşılaştırma (test kümesi).
Bütün sistemlerin test sonuçlarını tek tabloda toplar. SciBERT/BERT için tohumların ortalaması ± std verilir.
İki sistem arasındaki farkın tesadüf olup olmadığını belge düzeyinde eşleştirilmiş bootstrap ile sınar
(test belgeleri 10.000 kez yerine koyarak yeniden örneklenir; transformer sistemlerinde 3 tohumun F1 ortalaması kullanılır).
Çıktılar: results/asama6_ana_tablo.md, results/asama6_bootstrap.md, results/asama6.json
"""
import json, os, random, statistics, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
SYSTEMS = [("gazetteer", "Terim sözlüğü", ["gazetteer"]), ("crf", "CRF", ["crf"]),
           ("bert", "BERT-base", None), ("scibert", "SciBERT", None)]
TYPES = ["Process", "Task", "Material"]


def load_json(name):
    p = D("results", f"{name}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def seed_dirs(name):
    js = load_json(name)
    return [f"{name}_seed{r['seed']}" for r in js["runs"]] if js else []


def read_pred(path):
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if p[0].startswith("T"):
                lab, s, e = p[1].split()[:3]
                out.add((int(s), int(e), lab))
    return out


def doc_counts(pred_dir, gold):
    """Her belge için (doğru, tahmin, altın) sayıları: sınır+tür tam eşleşme."""
    c = {}
    for d, (_, spans) in gold.items():
        G = {(s.start, s.end, s.label) for s in spans}
        P = read_pred(os.path.join(pred_dir, d + ".ann"))
        c[d] = (len(G & P), len(P), len(G))
    return c


def f1(counts, docs):
    tp = sum(counts[d][0] for d in docs); np_ = sum(counts[d][1] for d in docs); ng = sum(counts[d][2] for d in docs)
    return 0.0 if tp == 0 else 2 * tp / (np_ + ng)


def main():
    gold = read_split(D("data", "test")); docs = sorted(gold)
    rows, avail = [], {}
    for key, label, dirs in SYSTEMS:
        js = load_json(key)
        if not js:
            continue
        if "runs" in js:  # transformer: tohum ortalaması
            runs = js["runs"]
            def ms(get):
                v = [get(r["test"]) for r in runs]
                return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
            get = lambda k, m="f1-score": (lambda t: t["boundary_type"][k][m])  # noqa: E731
            cells = [ms(get("overall", "precision")), ms(get("overall", "recall")), ms(get("overall"))]
            cells += [ms(get(t)) for t in TYPES] + [ms(lambda t: t["boundary_only"]["overall"]["f1-score"])]
            fmt = [f"{m:.3f} ± {s:.3f}" if i == 2 else f"{m:.3f}" for i, (m, s) in enumerate(cells)]
            avail[key] = (label, seed_dirs(key))
        else:
            t = js["test"]; bt = t["boundary_type"]
            fmt = [f"{bt['overall']['precision']:.3f}", f"{bt['overall']['recall']:.3f}", f"{bt['overall']['f1-score']:.3f}"]
            fmt += [f"{bt[k]['f1-score']:.3f}" for k in TYPES] + [f"{t['boundary_only']['overall']['f1-score']:.3f}"]
            avail[key] = (label, dirs)
        rows.append(f"| {label} | " + " | ".join(fmt) + " |")
    table = ["| Sistem | P | R | F1 (sınır+tür) | Süreç F1 | Görev F1 | Malzeme F1 | Sınır F1 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"] + rows + ["| SemEval-2017 en iyi takım | – | – | 0.44 | – | – | – | 0.56 |"]
    open(D("results", "asama6_ana_tablo.md"), "w", encoding="utf-8").write("\n".join(table) + "\n")
    print("\n".join(table))

    # Eşleştirilmiş bootstrap
    counts = {k: [doc_counts(D("preds", d, "test"), gold) for d in dirs] for k, (_, dirs) in avail.items()}
    sysf1 = lambda k, sample: statistics.mean(f1(c, sample) for c in counts[k])  # noqa: E731
    # kendi sayımımızın resmi betikle tutarlılığı
    check = {k: round(sysf1(k, docs), 3) for k in counts}
    pairs = [(a, b) for a, b in [("gazetteer", "crf"), ("crf", "scibert"), ("crf", "bert"), ("bert", "scibert")] if a in counts and b in counts]
    rng = random.Random(2026); B = 10000
    samples = [[rng.choice(docs) for _ in docs] for _ in range(B)]
    lines = ["| Karşılaştırma | F1 farkı (B − A) | %95 güven aralığı | p (tek yönlü) |", "|---|---:|---:|---:|"]
    out = {"kendi_sayim_f1": check, "bootstrap": {}}
    for a, b in pairs:
        diff = sysf1(b, docs) - sysf1(a, docs)
        ds = sorted(sysf1(b, s) - sysf1(a, s) for s in samples)
        lo, hi = ds[int(0.025 * B)], ds[int(0.975 * B)]
        p = sum(d <= 0 for d in ds) / B
        if diff < 0:
            p = sum(d >= 0 for d in ds) / B
        p_str = f"< {1 / B:.4f}" if p == 0 else f"{p:.4f}"  # 10.000 örneklemede hiç ters sonuç yoksa p < 0,0001
        lines.append(f"| {avail[a][0]} → {avail[b][0]} | {diff:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p_str} |")
        out["bootstrap"][f"{a}->{b}"] = {"fark": diff, "ga95": [lo, hi], "p": p}
    open(D("results", "asama6_bootstrap.md"), "w", encoding="utf-8").write(
        "\n".join(lines) + f"\n\nBelge düzeyinde eşleştirilmiş bootstrap, {B} yeniden örnekleme. "
        "Güven aralığı 0'ı içeriyorsa fark istatistiksel olarak anlamlı değildir.\n")
    json.dump(out, open(D("results", "asama6.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("\n".join(lines))
    print("\nKendi sayımımızla F1 (resmi betikle aynı olmalı):", check)


if __name__ == "__main__":
    main()