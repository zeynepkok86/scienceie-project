"""Adım 3b: Önceden eğitilmiş dil modeli ile dizi etiketleme (SciBERT + belirteç sınıflandırma katmanı).
GPU gerektirir (RTX 4050 6 GB veya Colab T4 yeterli). Kullanım (yerel NVIDIA GPU veya Colab):
    python scripts/train_scibert.py --seeds 13 42 2026 --epochs 10
Bellek yetmezse: --batch_size 8
bert-base kıyası:
    python scripts/train_scibert.py --model bert-base-cased --name bert
Öğrenme eğrisi (eğitim belgelerinin %25'i):
    python scripts/train_scibert.py --train_frac 0.25 --name scibert_p25
Her tohum için: eğitim kümesinde eğitilir, her epoch sonunda geliştirme kümesi resmi betikle ölçülür,
en iyi epoch'un ağırlıklarıyla test kümesi bir kez etiketlenir.
Çıktılar: results/scibert.json, results/scibert_test.md, preds/scibert_seed{S}/{dev,test}/
"""
import argparse, json, os, random, shutil, statistics, sys, time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split, write_ann  # noqa: E402
from src.altkume import alt_kume  # noqa: E402
from src.bio import doc_to_bio, bio_to_spans, tokenize, sentences  # noqa: E402
from src.evaluate import evaluate, fmt  # noqa: E402

LABELS = ["O", "B-Process", "I-Process", "B-Task", "I-Task", "B-Material", "I-Material"]
L2I = {l: i for i, l in enumerate(LABELS)}
D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731


def doc_sentences(text):
    toks = tokenize(text)
    return [s for s in ([t for t in toks if t[1] >= ss and t[2] <= se] for ss, se in sentences(text)) if s]


def align_labels(word_ids, word_labels):
    """Her sözcüğün yalnız ilk alt-belirtecine etiket verilir; diğerleri -100 (kayıpta yok sayılır)."""
    out, prev = [], None
    for w in word_ids:
        out.append(-100 if w is None or w == prev else L2I[word_labels[w]])
        prev = w
    return out


def words_from_logits(word_ids, pred_ids, n_words):
    """Alt-belirteç tahminlerinden sözcük düzeyi etiketlere: ilk alt-belirtecin tahmini.
    Kesilme yüzünden tahmini olmayan sözcükler 'O' kalır."""
    tags, prev = ["O"] * n_words, None
    for w, p in zip(word_ids, pred_ids):
        if w is not None and w != prev:
            tags[w] = LABELS[p]
        prev = w
    # Geçersiz geçişleri düzelt: 'O' sonrası I-X -> B-X (bio_to_spans bunu zaten tolere eder)
    return tags


def encode(tok, sents, labels=None, max_len=512):
    enc = tok([[w for w, _, _ in s] for s in sents], is_split_into_words=True, truncation=True, max_length=max_len)
    items, truncated = [], 0
    for i in range(len(sents)):
        wid = enc.word_ids(i)
        if max(w for w in wid if w is not None) < len(sents[i]) - 1:
            truncated += 1
        it = {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "word_ids": wid}
        if labels is not None:
            it["labels"] = align_labels(wid, labels[i])
        items.append(it)
    return items, truncated


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    pad = lambda k, v: [b[k] + [v] * (n - len(b[k])) for b in batch]  # noqa: E731
    out = {"input_ids": torch.tensor(pad("input_ids", pad_id)), "attention_mask": torch.tensor(pad("attention_mask", 0))}
    if "labels" in batch[0]:
        out["labels"] = torch.tensor(pad("labels", -100))
    return out


def predict_text(model, tok, text, device, bs=32):
    """Tek bir metni etiketler; (başlangıç, bitiş, tür) aralıkları döndürür. Arayüz de bunu kullanır."""
    model.eval()
    sents = doc_sentences(text)
    items, _ = encode(tok, sents)
    spans = []
    for k in range(0, len(items), bs):
        chunk = items[k:k + bs]
        b = collate(chunk, tok.pad_token_id)
        with torch.no_grad():
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
        preds = logits.argmax(-1).cpu().tolist()
        for j, it in enumerate(chunk):
            s = sents[k + j]
            spans += bio_to_spans(s, words_from_logits(it["word_ids"], preds[j], len(s)))
    return spans


def predict_docs(model, tok, docs, out_dir, device, bs=32):
    shutil.rmtree(out_dir, ignore_errors=True); os.makedirs(out_dir)
    for doc_id, (text, _) in docs.items():
        write_ann(os.path.join(out_dir, doc_id + ".ann"), text, predict_text(model, tok, text, device, bs))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def run_seed(args, seed, train_items, dev, test, tok, device):
    set_seed(seed)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I,
        use_kernels=False,  # Hub "kernels" kapalı: yeni transformers sürümleri her train()/eval() çağrısında
    ).to(device)            # internetten çekirdek indirmeye çalışıp hız sınırına (HTTP 429) takılabiliyor
    dl = DataLoader(train_items, batch_size=args.batch_size, shuffle=True,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = args.fp16 and device == "cuda"  # karışık duyarlık: 6 GB VRAM'li kartlarda bellek ve hız için
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_f1, best_state, history = -1, None, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(); tot += loss.item()
        pdir = D("preds", f"{args.name}_seed{seed}", "dev")
        predict_docs(model, tok, dev, pdir, device)
        f1 = evaluate(D("data", "dev"), pdir)["boundary_type"]["overall"]["f1-score"]
        history.append({"epoch": ep, "train_loss": tot / len(dl), "dev_f1": f1, "sec": time.time() - t0})
        print(f"seed {seed} epoch {ep}: loss {tot / len(dl):.4f}  dev F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if args.save_model:  # arayüz (scripts/arayuz.py) için en iyi epoch'un ağırlıkları
        mdir = D("models", f"{args.name}_seed{seed}")
        model.save_pretrained(mdir); tok.save_pretrained(mdir)
        print("Model kaydedildi:", mdir)
    res = {}
    for name, docs in (("dev", dev), ("test", test)):
        pdir = D("preds", f"{args.name}_seed{seed}", name)
        predict_docs(model, tok, docs, pdir, device)
        res[name] = evaluate(D("data", name), pdir)
    return {"seed": seed, "history": history, "best_epoch": max(history, key=lambda h: h["dev_f1"])["epoch"], **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/scibert_scivocab_cased")
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 42, 2026])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--name", default="scibert", help="çıktı adı (ör. bert-base kıyası için: bert)")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="öğrenme eğrisi için eğitim belgelerinin oranı (ör. 0.25); alt kümeler src/altkume.py ile seçilir")
    ap.add_argument("--save_model", action="store_true",
                    help="en iyi modeli models/{name}_seed{S}/ altına kaydet (arayüz için; ~440 MB)")
    ap.add_argument("--no_fp16", dest="fp16", action="store_false", help="karışık duyarlığı kapat")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("cihaz:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    train, dev, test = (read_split(D("data", s)) for s in ("train", "dev", "test"))
    if args.train_frac < 1.0:
        train = alt_kume(train, args.train_frac)
    print(f"eğitim belgesi: {len(train)}")
    tok = AutoTokenizer.from_pretrained(args.model)
    bio = [s for text, spans in train.values() for s in doc_to_bio(text, spans, "shortest")]
    train_items, trunc = encode(tok, [[(t, a, b) for t, a, b, _ in s] for s in bio], [[x[3] for x in s] for s in bio])
    print(f"eğitim cümlesi: {len(train_items)}, 512 alt-belirteçte kesilen: {trunc}")
    runs = [run_seed(args, s, train_items, dev, test, tok, device) for s in args.seeds]
    f1s = [r["test"]["boundary_type"]["overall"]["f1-score"] for r in runs]
    summary = {"args": vars(args), "test_f1_mean": statistics.mean(f1s),
               "test_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0, "runs": runs}
    os.makedirs(D("results"), exist_ok=True)
    json.dump(summary, open(D("results", f"{args.name}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with open(D("results", f"{args.name}_test.md"), "w", encoding="utf-8") as f:
        f.write(f"{args.name} ({args.model}), test sınır+tür F1: {summary['test_f1_mean']:.3f} ± {summary['test_f1_std']:.3f} "
                f"({len(f1s)} tohum)\n\n")
        for r in runs:
            f.write(f"Tohum {r['seed']} (en iyi epoch {r['best_epoch']})\n\n```\n{fmt(r['test'])}\n```\n\n")
    print(open(D("results", f"{args.name}_test.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
