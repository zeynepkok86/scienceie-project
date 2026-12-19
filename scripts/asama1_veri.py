"""Aşama 1: Veriyi tanıma.
Belge/cümle/terim sayıları, tür dağılımı, terim uzunlukları, iç içe terimler, eğitimde görülme oranı.
Çıktılar: results/asama1_veri.md, results/asama1_veri.json, results/fig_veri.png
Önce: python scripts/download_data.py
"""
import collections, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split  # noqa: E402
from src.bio import tokenize  # noqa: E402
from scripts.prepare_data import split_stats  # noqa: E402

SPLITS = [("train", "Eğitim"), ("dev", "Geliştirme"), ("test", "Test")]
TYPES = [("Process", "Süreç", "#257de0"), ("Task", "Görev", "#f47230"), ("Material", "Malzeme", "#00b894")]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    data = {s: read_split(os.path.join(ROOT, "data", s)) for s, _ in SPLITS}
    stats, vocab = {}, {}
    for s, _ in SPLITS:
        stats[s], vocab[s] = split_stats(data[s])
    for s in ("dev", "test"):
        stats[s]["egitimde_gorulen_tekil_terim_orani"] = round(len(vocab[s] & vocab["train"]) / len(vocab[s]), 3)

    # Terim uzunluğu dağılımı (belirteç sayısı), tüm kümeler
    lens = {s: collections.Counter(min(len(tokenize(t[sp.start:sp.end])), 8) for t, spans in data[s].values() for sp in spans)
            for s, _ in SPLITS}

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump({"stats": stats, "uzunluk": {s: dict(sorted(c.items())) for s, c in lens.items()}},
              open(os.path.join(ROOT, "results", "asama1_veri.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    keys = list(stats["train"].keys()) + ["egitimde_gorulen_tekil_terim_orani"]
    lines = ["| Ölçü | Eğitim | Geliştirme | Test |", "|---|---:|---:|---:|"]
    lines += [f"| {k} | " + " | ".join(str(stats[s].get(k, "-")) for s, _ in SPLITS) + " |" for k in keys]
    open(os.path.join(ROOT, "results", "asama1_veri.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Grafik: (a) tür oranları, (b) terim uzunluğu dağılımı
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), dpi=200)
    w = 0.26
    for i, (t, tr, col) in enumerate(TYPES):
        vals = [stats[s][t] / stats[s]["terim"] for s, _ in SPLITS]
        bars = a.bar([x + (i - 1) * w for x in range(3)], vals, w - 0.02, color=col, label=tr, edgecolor="white")
        a.bar_label(bars, labels=[f"{100 * v:.0f}%" for v in vals], padding=2, fontsize=7, color=TXT)
    a.set_xticks(range(3), [f"{n}\n(n={stats[s]['terim']})" for s, n in SPLITS]); a.set_ylabel("Terimlerin oranı")
    a.set_ylim(0, 0.62); a.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    a.set_title("(a) Tür dağılımı", loc="left", fontsize=9, color=TXT, pad=22)
    xs = list(range(1, 9)); tot = sum(lens["train"].values())
    vals = [lens["train"][x] / tot for x in xs]
    bars = b.bar(xs, vals, 0.7, color="#257de0", edgecolor="white")
    b.bar_label(bars, labels=[f"{100 * v:.0f}%" for v in vals], padding=2, fontsize=7, color=TXT)
    b.set_xticks(xs, [str(x) for x in xs[:-1]] + ["8+"]); b.set_xlabel("Terim uzunluğu (belirteç)"); b.set_ylabel("Eğitim terimlerinin oranı")
    b.set_title("(b) Terim uzunluğu, eğitim kümesi", loc="left", fontsize=9, color=TXT, pad=22)
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "fig_veri.png")); plt.close(fig)
    print("\nGrafik: results/fig_veri.png")


if __name__ == "__main__":
    main()
