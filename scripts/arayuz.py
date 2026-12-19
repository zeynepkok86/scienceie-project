"""Tanıtım arayüzü (Gradio): herhangi bir İngilizce bilimsel paragrafta terimleri üç sistemle işaretler
ve 100 test makalesini altın etiketlerle karşılaştırmalı olarak gezmeyi sağlar.
Ön koşullar:
  - Aşama 4-5a çalıştırılmış olmalı (results/gazetteer.json, results/crf.json).
  - SciBERT için kaydedilmiş model (bir kez, ~3 dk):
        python scripts/train_scibert.py --seeds 42 --name scibert_demo --save_model
    Model yoksa arayüz sözlük ve CRF ile çalışır.
  - İsteğe bağlı, Türkçe metin denemesi için çok dilli model (İngilizce veriyle eğitilir, Türkçeye sıfır örnekli aktarım):
        python scripts/train_scibert.py --model xlm-roberta-base --seeds 42 --name xlmr --save_model
  - pip install gradio
Kullanım: python scripts/arayuz.py   (tarayıcıda http://127.0.0.1:7860 açılır)
models/ altındaki kayıtlı tüm dil modelleri (ör. scibert_demo_seed42, xlmr_seed42) otomatik yüklenir.
Not: CRF ilk açılışta bir kez eğitilip models/crf.pkl olarak saklanır (~30 sn).
"""
import json, os, pickle, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import gradio as gr  # noqa: E402
from src.brat import read_split  # noqa: E402
from src.gazetteer import Gazetteer  # noqa: E402
from scripts.html_gorsel import render, read_pred, NAMES  # noqa: E402
from src.turkce import terim_koku, turkce_mi, _cozumleyici  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
OLCULU = [("gazetteer", "Terim sözlüğü"), ("crf", "CRF"), ("bert_seed13", "BERT-base"), ("scibert_seed42", "SciBERT")]
LEJANT = ("<p style='font-size:13px'><span style='background:#cce3fd;padding:2px 6px;border-radius:3px'>Süreç (S)</span> "
          "<span style='background:#fde0cf;padding:2px 6px;border-radius:3px'>Görev (G)</span> "
          "<span style='background:#c8f0e4;padding:2px 6px;border-radius:3px'>Malzeme (M)</span> "
          "<span style='border:1.5px solid #0a8a2a;padding:1px 6px'>doğru</span> "
          "<span style='border:1.5px dashed #d33;padding:1px 6px'>hatalı</span></p>")
MODEL_ADLARI = {"scibert_demo": "SciBERT", "scibert": "SciBERT", "xlmr": "XLM-R (çok dilli)", "bert": "BERT-base"}
ORNEK_TR = ("Kırılgan malzemelerde çatlak ilerlemesini benzetimlemek için sonlu elemanlar yöntemi öneriyoruz. "
            "Yaklaşım, faz alanı modelini uyarlamalı ağ inceltme ile birleştirmekte ve yarı statik yükleme altında "
            "cam ve seramik numuneler üzerinde doğrulanmaktadır.")
ORNEK = ("We propose a finite element method for simulating crack propagation in brittle materials. "
         "The approach combines a phase-field model with adaptive mesh refinement, and is validated on "
         "glass and ceramic specimens under quasi-static loading.")


def satir(ad, icerik, not_=""):
    return (f"<div style='display:grid;grid-template-columns:130px 1fr;gap:12px;padding:6px 0;"
            f"border-bottom:1px dashed #ddd;line-height:1.9;font-size:14px;color:#191919'>"
            f"<div><b>{ad}</b><br><span style='color:#666;font-size:12px'>{not_}</span></div><div>{icerik}</div></div>")


def sistemleri_yukle(model_dirs):
    train = read_split(D("data", "train"))
    gsel = json.load(open(D("results", "gazetteer.json"), encoding="utf-8"))["secilen"]
    gz = Gazetteer(stem=gsel["stem"], lower=gsel.get("lower", True)).fit(train)
    ent = gz.entries(gsel["min_ratio"])
    sistemler = [("Terim sözlüğü", lambda t: [(s.start, s.end, s.label) for s in gz.predict(t, entries=ent)])]
    pkl = D("models", "crf.pkl")
    if os.path.exists(pkl):
        crf = pickle.load(open(pkl, "rb"))
    else:
        from src.crf import CRFTagger
        csel = json.load(open(D("results", "crf.json"), encoding="utf-8"))["secilen"]
        print("CRF eğitiliyor (bir kez, ~30 sn)...", flush=True)
        crf = CRFTagger(csel["c1"], csel["c2"], gaz=gz if csel["gaz"] else None, gaz_ratio=gsel["min_ratio"]).fit(train)
        os.makedirs(D("models"), exist_ok=True); pickle.dump(crf, open(pkl, "wb"))
    sistemler.append(("CRF", lambda t: [(s.start, s.end, s.label) for s in crf.predict(t)]))
    if model_dirs:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        from scripts.train_scibert import predict_text
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for md in model_dirs:
            tok = AutoTokenizer.from_pretrained(md)
            model = AutoModelForTokenClassification.from_pretrained(md, use_kernels=False).to(dev)
            base = os.path.basename(os.path.normpath(md)).rsplit("_seed", 1)[0]
            ad = MODEL_ADLARI.get(base, base)
            sistemler.append((ad, lambda t, m=model, k=tok: [(s.start, s.end, s.label) for s in predict_text(m, k, t, dev)]))
            print("Dil modeli yüklendi:", ad, md, dev)
    else:
        print("models/ altında kayıtlı dil modeli yok; yalnızca sözlük ve CRF kullanılacak.")
    return sistemler


def main():
    mroot = D("models")
    model_dirs = sorted(os.path.join(mroot, x) for x in os.listdir(mroot)
                        if os.path.isfile(os.path.join(mroot, x, "config.json"))) if os.path.isdir(mroot) else []
    sistemler = sistemleri_yukle(model_dirs)
    test = read_split(D("data", "test"))
    olculu = [(k, n) for k, n in OLCULU if os.path.isdir(D("preds", k, "test"))]

    def etiketle(metin):
        metin = (metin or "").strip()
        if not metin:
            return "<p>Bir paragraf yapıştırın.</p>", []
        html_, tablo, tr = [LEJANT], [], turkce_mi(metin)
        for ad, f in sistemler:
            sp = sorted(set(f(metin)))
            html_.append(satir(ad, render(metin, sp), f"{len(sp)} terim"))
            kisa = lambda x: x if len(x) <= 40 else x[:37] + "…"  # noqa: E731  (CRF'nin cümle boyu aralıkları tabloyu taşırmasın)
            tablo += [[ad, kisa(metin[a:b]), kisa(terim_koku(metin[a:b], tr)), NAMES.get(l, l)] for a, b, l in sp]
        if tr:
            html_.append("<p style='font-size:12px;color:#666'>Türkçe metin algılandı: 'Kök biçim' sütununda terimin son "
                         "sözcüğünün çekim ekleri atıldı (" + ("zeyrek biçimbilimsel çözümleyici" if _cozumleyici()
                         else "kural tabanlı ek atma; daha iyisi için: pip install zeyrek") + ").</p>")
        return "".join(html_), tablo

    def f1(G, P):
        return 2 * len(G & P) / (len(G) + len(P)) if G or P else 0.0

    sec = {}
    for d in sorted(test):
        G = {(s.start, s.end, s.label) for s in test[d][1]}
        sb = f"{olculu[-1][1]} F1 {f1(G, set(read_pred(D('preds', olculu[-1][0], 'test', d + '.ann')))):.2f}" if olculu else ""
        sec[f"{d}  ({len(G)} terim, {sb})"] = d

    def belge(secim):
        d = sec[secim]; text, spans = test[d]
        G = {(s.start, s.end, s.label) for s in spans}
        out = [LEJANT, satir("Altın etiket", render(text, list(G)), f"{len(G)} terim")]
        for k, n in olculu:
            P = set(read_pred(D("preds", k, "test", d + ".ann"))); tp = len(G & P)
            out.append(satir(n, render(text, list(P), G), f"{tp}/{len(G)} doğru, {len(P) - tp} hatalı<br>F1 {f1(G, P):.2f}"))
        return "".join(out)

    with gr.Blocks(title="ScienceIE terim çıkarımı") as demo:
        gr.Markdown("## Bilimsel metinde anahtar terim çıkarımı (Süreç / Görev / Malzeme)")
        with gr.Tab("Kendi metnin"):
            gr.Markdown("Bir bilimsel paragraf yapıştırın. Tüm sistemler yalnızca **İngilizce** ScienceIE verisiyle eğitildi. "
                        "Türkçe metinde yalnızca çok dilli model (XLM-R) anlamlı sonuç verebilir; Türkçe etiketli veri "
                        "olmadığı için bu sonuçların başarısı **ölçülmemiştir**, yalnızca nitel gözlem içindir.")
            girdi = gr.Textbox(lines=6, value=ORNEK, label="Paragraf")
            gr.Examples([[ORNEK], [ORNEK_TR]], inputs=girdi, label="Örnekler (İngilizce / Türkçe)")
            dugme = gr.Button("Terimleri bul", variant="primary")
            cikti = gr.HTML()
            tablo = gr.Dataframe(headers=["Sistem", "Terim", "Kök biçim", "Tür"], label="Bulunan terimler", wrap=True)
            dugme.click(etiketle, girdi, [cikti, tablo])
        with gr.Tab("Test makaleleri"):
            gr.Markdown("100 test paragrafı: altın etiketler ve dört sistemin kayıtlı tahminleri (preds/).")
            secici = gr.Dropdown(list(sec), value=next(iter(sec)), label="Belge")
            belge_cikti = gr.HTML()
            secici.change(belge, secici, belge_cikti)
            demo.load(belge, secici, belge_cikti)
    demo.launch(inbrowser=True)


if __name__ == "__main__":
    main()
