"""Aşama 3: Değerlendirme altyapısının sağlama testleri (geliştirme kümesi).
Resmi betiğin beklenen şekilde davrandığını küçük, bilinen bozmalarla gösterir:
  1) altın = tahmin                       -> F1 = 1
  2) boş tahmin                           -> F1 = 0
  3) terimlerin yarısı silinmiş           -> P = 1, R ~ 0,5
  4) tüm türler 'Process' yapılmış        -> sınır F1 = 1, sınır+tür F1 düşer
  5) her terimin sonu 1 karakter kısaltılmış -> tam eşleşme olmadığı için F1 = 0
Çıktı: results/asama3_degerlendirme.md
"""
import os, random, shutil, sys, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann, Span  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

GOLD = os.path.join(ROOT, "data", "dev")


def run(docs, transform):
    tmp = tempfile.mkdtemp()
    for doc_id, (text, spans) in docs.items():
        write_ann(os.path.join(tmp, doc_id + ".ann"), text, transform(spans))
    r = evaluate(GOLD, tmp)
    shutil.rmtree(tmp)
    bt, bo = r["boundary_type"]["overall"], r["boundary_only"]["overall"]
    return bt["precision"], bt["recall"], bt["f1-score"], bo["f1-score"]


def main():
    docs = read_split(GOLD)
    rng = random.Random(0)
    tests = [
        ("Altın = tahmin", lambda s: s),
        ("Boş tahmin", lambda s: []),
        ("Terimlerin yarısı silinmiş", lambda s: [x for x in s if rng.random() < 0.5]),
        ("Bütün türler Process", lambda s: [Span(x.start, x.end, "Process") for x in s]),
        ("Her terimin sonu 1 karakter kısa", lambda s: [Span(x.start, x.end - 1, x.label) for x in s if x.end - x.start > 1]),
    ]
    lines = ["| Test | P | R | Sınır+tür F1 | Yalnız sınır F1 |", "|---|---:|---:|---:|---:|"]
    for name, fn in tests:
        p, r, f, fb = run(docs, fn)
        lines.append(f"| {name} | {p:.3f} | {r:.3f} | {f:.3f} | {fb:.3f} |")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    open(os.path.join(ROOT, "results", "asama3_degerlendirme.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
