"""Adım 1: veri keşfi + BIO dönüşümü + BIO'nun üst sınırının (oracle) ölçülmesi.
Çıktılar: results/data_stats.md, results/data_stats.json, data/bio/{train,dev,test}.conll
"""
import collections, json, os, shutil, sys, tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann  # noqa: E402
from src.bio import doc_to_bio, bio_to_spans, tokenize, sentences  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

SPLITS = ["train", "dev", "test"]


def split_stats(docs):
    types, lens, overl, surf = collections.Counter(), [], 0, collections.defaultdict(set)
    n_sent = n_tok = misaligned = cross_sent = 0
    for text, spans in docs.values():
        toks = tokenize(text); sents = sentences(text)
        n_tok += len(toks); n_sent += len(sents)
        starts = {a for _, a, _ in toks}; ends = {b for _, _, b in toks}
        for s in spans:
            types[s.label] += 1; lens.append(len(tokenize(text[s.start:s.end])))
            surf[text[s.start:s.end].lower()].add(s.label)
            if s.start not in starts or s.end not in ends:
                misaligned += 1
            if not any(a <= s.start and s.end <= b for a, b in sents):
                cross_sent += 1
        ss = sorted(spans, key=lambda s: (s.start, s.end))
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                if b.start < a.end:
                    overl += 1
                else:
                    break
    n = sum(types.values())
    return {"belge": len(docs), "cumle": n_sent, "belirtec": n_tok, "terim": n,
            "Process": types["Process"], "Task": types["Task"], "Material": types["Material"],
            "ort_terim_uzunlugu_belirtec": round(sum(lens) / n, 2),
            "uzun_terim_orani_5+": round(sum(l >= 5 for l in lens) / n, 3),
            "cakisan_terim_cifti": overl, "belirtec_sinirina_oturmayan": misaligned,
            "cumle_sinirini_asan": cross_sent, "tekil_yuzey_bicim": len(surf),
            "birden_fazla_turde_gecen": sum(len(v) > 1 for v in surf.values())}, set(surf)


def write_conll(docs, path, strategy):
    with open(path, "w", encoding="utf-8") as f:
        for doc_id, (text, spans) in docs.items():
            f.write(f"# doc {doc_id}\n")
            for sent in doc_to_bio(text, spans, strategy):
                for tok, a, b, tag in sent:
                    f.write(f"{tok}\t{a}\t{b}\t{tag}\n")
                f.write("\n")


def oracle(docs, gold_dir, strategy):
    """Altın etiketler BIO'ya çevrilip geri okunduğunda ulaşılabilecek en yüksek skor."""
    tmp = tempfile.mkdtemp()
    for doc_id, (text, spans) in docs.items():
        pred = []
        for sent in doc_to_bio(text, spans, strategy):
            pred += bio_to_spans([(t, a, b) for t, a, b, _ in sent], [tag for *_, tag in sent])
        write_ann(os.path.join(tmp, doc_id + ".ann"), text, pred)
    res = evaluate(gold_dir, tmp)
    shutil.rmtree(tmp)
    return res


def main():
    data = {s: read_split(os.path.join(ROOT, "data", s)) for s in SPLITS}
    stats, vocab = {}, {}
    for s in SPLITS:
        stats[s], vocab[s] = split_stats(data[s])
    for s in ("dev", "test"):
        stats[s]["egitimde_gorulen_tekil_terim_orani"] = round(len(vocab[s] & vocab["train"]) / len(vocab[s]), 3)
    orc = {}
    for s in ("dev", "test"):
        for strat in ("longest", "shortest"):
            r = oracle(data[s], os.path.join(ROOT, "data", s), strat)
            orc[f"{s}/{strat}"] = {"boundary_type_F1": round(r["boundary_type"]["overall"]["f1-score"], 3),
                                   "recall": round(r["boundary_type"]["overall"]["recall"], 3)}
    os.makedirs(os.path.join(ROOT, "data", "bio"), exist_ok=True)
    for s in SPLITS:
        write_conll(data[s], os.path.join(ROOT, "data", "bio", f"{s}.conll"), "shortest")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump({"stats": stats, "bio_oracle": orc}, open(os.path.join(ROOT, "results", "data_stats.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    keys = list(stats["train"].keys()) + ["egitimde_gorulen_tekil_terim_orani"]
    lines = ["| Ölçü | Eğitim | Geliştirme | Test |", "|---|---:|---:|---:|"]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(stats[s].get(k, "-")) for s in SPLITS) + " |")
    lines += ["", "BIO dönüşümünün üst sınırı (altın etiketler BIO'ya çevrilip geri okunduğunda):", "",
              "| Küme / çakışma stratejisi | Sınır+tür F1 | Duyarlılık |", "|---|---:|---:|"]
    for k, v in orc.items():
        lines.append(f"| {k} | {v['boundary_type_F1']} | {v['recall']} |")
    open(os.path.join(ROOT, "results", "data_stats.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
