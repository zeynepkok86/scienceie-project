"""Aşama 8a: Rapor grafikleri.
  results/fig_f1_by_type.png   sistemlerin tür bazında test F1'i (BERT/SciBERT: 3 tohum ortalaması, hata çubuğu = std)
  results/fig_seen_unseen.png  eğitimde görülen / görülmeyen terimlerde duyarlılık (hata analizi tohumları)
  results/fig_hata_turleri.png hata türlerinin dağılımı
  results/fig_egitim_egrisi.png BERT ve SciBERT geliştirme F1'inin epoch'a göre değişimi
Önce: asama6_sonuclar.py ve error_analysis.py çalıştırılmış olmalı.
Sistem renkleri sabittir (renk sistemi izler, sıralamayı değil).
"""
import json, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = lambda *p: os.path.join(ROOT, "results", *p)  # noqa: E731
# (anahtar, etiket, renk, hata analizinde kullanılan tahmin klasörü)
SYSTEMS = [("gazetteer", "Terim sözlüğü", "#257de0", "gazetteer"), ("crf", "CRF", "#f47230", "crf"),
           ("bert", "BERT-base", "#00b894", "bert_seed13"), ("scibert", "SciBERT", "#6a4ce2", "scibert_seed42")]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "font.family": "DejaVu Sans"})


def load(name):
    p = R(f"{name}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def scores(key):
    """{grup: (ortalama, std)} test sınır+tür F1."""
    js = load(key)
    if not js:
        return None
    if "runs" in js:
        out = {}
        for k in ("Process", "Task", "Material", "overall"):
            v = [r["test"]["boundary_type"][k]["f1-score"] for r in js["runs"]]
            out[k] = (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0)
        return out
    return {k: (v["f1-score"], 0.0) for k, v in js["test"]["boundary_type"].items()}


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def bars(ax, groups, series, ylabel, errs=None, fmt="{:.2f}"):
    n = len(series); w = 0.82 / n
    for i, (name, color, vals) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        e = errs[i] if errs else None
        b = ax.bar(xs, vals, w - 0.02, color=color, label=name, edgecolor="white", linewidth=1,
                   yerr=e if e and any(e) else None, error_kw={"ecolor": TXT2, "elinewidth": 1, "capsize": 2})
        ax.bar_label(b, labels=[fmt.format(v) for v in vals], padding=3 if not (e and any(e)) else 6, fontsize=7, color=TXT)
    ax.set_xticks(range(len(groups)), groups); ax.set_ylabel(ylabel); style(ax)
    ax.legend(frameon=False, ncol=n, loc="upper left", bbox_to_anchor=(0, 1.13), labelcolor=TXT, fontsize=9)


def main():
    made = []
    # 1) Tür bazında F1
    sc = [(lab, col, scores(k)) for k, lab, col, _ in SYSTEMS]
    sc = [x for x in sc if x[2]]
    groups = ["Process", "Task", "Material", "overall"]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    bars(ax, ["Süreç (Process)", "Görev (Task)", "Malzeme (Material)", "Genel (micro)"],
         [(lab, col, [s[g][0] for g in groups]) for lab, col, s in sc], "Test F1 (sınır + tür)",
         errs=[[s[g][1] for g in groups] for _, _, s in sc])
    ax.set_ylim(0, 0.62)
    fig.tight_layout(); fig.savefig(R("fig_f1_by_type.png")); plt.close(fig); made.append("fig_f1_by_type.png")

    ea = load("error_analysis")
    if ea:
        present = [(lab, col, ea[d]) for k, lab, col, d in SYSTEMS if d in ea]
        a = next(iter(ea.values()))["adet_gorulen"]
        # 2) Görülen / görülmeyen
        fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=200)
        bars(ax, [f"Eğitimde görülen\n(n={a['görülen']})", f"Eğitimde görülmeyen\n(n={a['görülmeyen']})"],
             [(lab, col, [e["duyarlilik_gorulen"]["görülen"], e["duyarlilik_gorulen"]["görülmeyen"]]) for lab, col, e in present],
             "Test duyarlılığı (sınır + tür)")
        ax.set_ylim(0, 0.85)
        fig.tight_layout(); fig.savefig(R("fig_seen_unseen.png")); plt.close(fig); made.append("fig_seen_unseen.png")
        # 3) Hata türleri
        cats = [("doğru", "Doğru"), ("yanlış_tür", "Yanlış tür"), ("sınır_hatası", "Sınır hatası"),
                ("yanlış_pozitif", "Yanlış pozitif"), ("kaçırılan", "Kaçırılan")]
        fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
        bars(ax, [c[1] for c in cats], [(lab, col, [e["sayim"].get(c, 0) for c, _ in cats]) for lab, col, e in present],
             "Adet (test kümesi)", fmt="{:.0f}")
        ax.set_ylim(0, 1550)
        fig.tight_layout(); fig.savefig(R("fig_hata_turleri.png")); plt.close(fig); made.append("fig_hata_turleri.png")

    # 4) Eğitim eğrisi
    curves = [(lab, col, load(k)) for k, lab, col, _ in SYSTEMS if k in ("bert", "scibert") and load(k)]
    if curves:
        fig, ax = plt.subplots(figsize=(6.5, 3.4), dpi=200)
        for lab, col, js in curves:
            H = [r["history"] for r in js["runs"]]
            ep = [h["epoch"] for h in H[0]]
            m = [statistics.mean(h[i]["dev_f1"] for h in H) for i in range(len(ep))]
            lo = [min(h[i]["dev_f1"] for h in H) for i in range(len(ep))]
            hi = [max(h[i]["dev_f1"] for h in H) for i in range(len(ep))]
            ax.fill_between(ep, lo, hi, color=col, alpha=0.15, linewidth=0)
            ax.plot(ep, m, color=col, linewidth=2, marker="o", markersize=4, label=f"{lab} (3 tohum ort.)")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Geliştirme F1 (sınır + tür)"); ax.set_xticks(ep); style(ax)
        ax.legend(frameon=False, loc="lower right", labelcolor=TXT, fontsize=9)
        fig.tight_layout(); fig.savefig(R("fig_egitim_egrisi.png")); plt.close(fig); made.append("fig_egitim_egrisi.png")
    print("Oluşturulan grafikler:", ", ".join(made))


if __name__ == "__main__":
    main()
