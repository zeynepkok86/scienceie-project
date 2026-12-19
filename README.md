# Bilimsel makalelerde anahtar terim bulma (ScienceIE)

Doğal Dil İşleme dersi dönem projesi, 2026.

Bilimsel makale paragraflarında **Süreç (Process)**, **Görev (Task)** ve **Malzeme (Material)** terimlerini
otomatik olarak işaretleyen sistemler geliştirilmiş ve karşılaştırılmıştır: terim sözlüğü (temel yöntem), CRF,
BERT-base ve SciBERT. Ölçüt, SemEval-2017 Görev 10'un resmi betiğiyle hesaplanan **terim sınırı + türü için F1**'dir.

## Sonuçlar (test kümesi, 100 paragraf, 2051 terim)

| Sistem | P | R | F1 (sınır+tür) | Süreç | Görev | Malzeme | Sınır F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Terim sözlüğü | 0.171 | 0.091 | 0.119 | 0.119 | 0.050 | 0.129 | 0.154 |
| CRF (+ sözlük özniteliği) | 0.342 | 0.250 | 0.289 | 0.316 | 0.069 | 0.309 | 0.394 |
| BERT-base (3 tohum) | 0.382 | 0.438 | 0.407 ± 0.016 | 0.386 | 0.062 | 0.493 | 0.512 |
| SciBERT (3 tohum) | 0.369 | 0.444 | 0.403 ± 0.007 | 0.392 | 0.076 | 0.479 | 0.503 |
| SemEval-2017 en iyi takım | – | – | 0.44 | – | – | – | 0.56 |

Belge düzeyinde eşleştirilmiş bootstrap (10.000 örnekleme): sözlük → CRF (+0,170) ve CRF → SciBERT/BERT (+0,11)
farkları anlamlı; **BERT-base ile SciBERT arasındaki fark anlamlı değil** (−0,005, %95 GA [−0,020, +0,010]).
BIO şeması iç içe terimleri gösteremediği için ulaşılabilecek en yüksek F1 testte 0,965'tir.

**Ek deneyler.** Kısmi eşleşmede (aynı türden bir altın terimle örtüşme yeterli) tüm sistemler yaklaşık 0,17 F1 kazanır;
BERT/SciBERT terimlerin yerini tür gözetmeksizin 0,78 F1 ile bulur. Öğrenme eğrisinde SciBERT, eğitim belgelerinin
yalnızca %10'u (35 belge) ile 0,323 F1'e ulaşır; bu, tüm veriyle eğitilen CRF'den (0,289) yüksektir:

| Eğitim belgesi | Terim sözlüğü | CRF | SciBERT (3 tohum) |
|---|---:|---:|---:|
| 35 (%10) | 0.054 | 0.195 | 0.323 ± 0.011 |
| 88 (%25) | 0.075 | 0.250 | 0.366 ± 0.004 |
| 175 (%50) | 0.097 | 0.259 | 0.384 ± 0.009 |
| 350 (%100) | 0.119 | 0.289 | 0.403 ± 0.007 |

Sözlük + SciBERT birleşimi (4 kural, eşikler geliştirme kümesinde seçildi) **kazanç sağlamadı**: test F1 0,403 → 0,402,
fark −0,001 (%95 GA [−0,004, +0,002]). Sözlüğün SciBERT tahminlerini ezdiği kural geliştirme F1'ini 0,048–0,077 düşürdü.

**Tanıtım arayüzü** (`scripts/arayuz.py`, Gradio): herhangi bir İngilizce bilimsel paragrafı sözlük, CRF ve SciBERT ile
işaretler; ikinci sekmede 100 test paragrafı altın etiketlerle karşılaştırmalı gezilebilir. Kaydedilen model (`models/`)
depoya eklenmez; yukarıdaki komutla yeniden üretilir. Türkçe metin denemesi için çok dilli bir model de eklenebilir
(`python scripts/train_scibert.py --model xlm-roberta-base --seeds 42 --name xlmr --save_model`); bu model yalnızca
İngilizce veriyle eğitilir (sıfır örnekli diller arası aktarım). Türkçedeki başarısı, 10 paragraflık küçük bir Türkçe mini
test kümesiyle terim düzeyinde ölçülmüştür: XLM-R Türkçe kök F1 0,308 (aynı paragrafların İngilizce aslında 0,347), SciBERT 0,092
(`results/turkce_mini.md`). Örneklem küçük olduğu için bu sonuçlar öncü bulgu niteliğindedir.
Türkçede çekim ekleri sözcüğe yapışık olduğundan ("titanyum alaşımlarının") terim sınırı eki de içerir; arayüz bu yüzden
Türkçe terimleri ayrıca kök biçimde gösterir (`src/turkce.py`: son sözcüğün çekim ekleri zeyrek ile atılır → "titanyum alaşım").

Grafikler ve tablolar `results/` klasöründedir; renkli örnek çıktılar: `results/ornekler.html`.

## Veri

ScienceIE (SemEval-2017 Görev 10): 350 eğitim, 50 geliştirme, 100 test paragrafı (ScienceDirect makaleleri, İngilizce).
Veri bu depoda **yoktur**; `scripts/download_data.py` görev düzenleyicilerinin deposundan indirir
(kaynak: <https://scienceie.github.io/resources.html>). Terimler arası ilişkiler (Hyponym-of, Synonym-of) kullanılmamıştır.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Yalnızca BERT/SciBERT için (NVIDIA GPU önerilir; denenen sürümler requirements-gpu.txt içinde):
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
```

## Çalıştırma (aşama sırasıyla)

| Aşama | Komut | Çıktı | Süre* |
|---|---|---|---|
| 1. Veri | `python scripts/download_data.py`<br>`python scripts/asama1_veri.py` | `results/asama1_veri.md`, `fig_veri.png` | < 1 dk |
| 2. BIO dönüşümü + gidiş-dönüş testi | `python scripts/prepare_data.py` | `results/data_stats.md`, `data/bio/` | < 1 dk |
| 3. Değerlendirme sağlama testleri | `python scripts/asama3_degerlendirme.py` | `results/asama3_degerlendirme.md` | < 1 dk |
| 4. Terim sözlüğü | `python scripts/run_gazetteer.py` | `results/gazetteer*.md/json` | ~10 sn |
| 5a. CRF | `python scripts/run_crf.py`<br>`python scripts/run_crf.py --sizintili` (hatalı ilk deneme) | `results/crf*.md/json` | ~5 dk |
| 5b. SciBERT | `python scripts/train_scibert.py --seeds 13 42 2026 --epochs 10` | `results/scibert*.md/json` | ~10 dk |
| 5b. BERT-base | `python scripts/train_scibert.py --model bert-base-cased --name bert --seeds 13 42 2026 --epochs 10` | `results/bert*.md/json` | ~10 dk |
| 6. Ana tablo + bootstrap | `python scripts/asama6_sonuclar.py` | `results/asama6_*.md` | < 1 dk |
| 7. Hata analizi | `python scripts/error_analysis.py gazetteer crf bert_seed13 scibert_seed42` | `results/error_analysis.md` | < 1 dk |
| Ek: kısmi eşleşme | `python scripts/kismi_eslesme.py` | `results/kismi_eslesme.md` | < 1 dk |
| Ek: öğrenme eğrisi | `python scripts/ogrenme_egrisi.py`<br>`python scripts/train_scibert.py --train_frac 0.1 --name scibert_p10` (0.25 → `scibert_p25`, 0.5 → `scibert_p50`)<br>`python scripts/ogrenme_egrisi.py --ciz` | `results/ogrenme_egrisi.md`, `fig_ogrenme_egrisi.png` | ~1 dk + ~10 dk GPU |
| Ek: sözlük + SciBERT birleşimi | `python scripts/birlesim.py` | `results/birlesim*.md/json` | < 1 dk |
| Ek: Türkçe mini test | `python scripts/turkce_degerlendirme.py` (önce `data/tr_mini/tr_test.json`, bkz. not) | `results/turkce_mini.md` | < 1 dk |
| 8. Grafikler + HTML | `python scripts/make_figures.py`<br>`python scripts/html_gorsel.py`<br>`python scripts/html_gorsel.py --tumu` (100 test belgesinin hepsi) | `results/fig_*.png`, `results/ornekler.html`, `results/tum_test.html` | < 1 dk |
| Tanıtım arayüzü | `python scripts/train_scibert.py --seeds 42 --name scibert_demo --save_model` (bir kez)<br>`python scripts/arayuz.py` | tarayıcıda http://127.0.0.1:7860 | ~3 dk + açılış |

\* Süreler: Windows 11, NVIDIA RTX 4050 Laptop GPU (6 GB), Python 3.12.

Notlar:
- Bütün ayarlar yalnızca geliştirme kümesinde seçilmiş, test kümesi her sistem için seçilen ayarla bir kez değerlendirilmiştir.
- Yeni `transformers` sürümleri her `train()/eval()` çağrısında Hugging Face'e bağlanmaya çalışıp hız sınırına takılabilir;
  betik modeli `use_kernels=False` ile yükler. Model bir kez indikten sonra `HF_HUB_OFFLINE=1` ile çevrimdışı çalıştırılabilir.
- Test kümesinde 2052 terim satırı vardır, ancak değerlendirmede destek 2051'dir: `S1574119215000796` belgesinde
  aynı aralık ("multihop routing protocol", 13-38) hem Process hem Task olarak iki kez etiketlenmiştir ve resmi betik
  aynı aralığı bir kez sayar. Aynı nedenle geliştirme kümesinde 1162 yerine 1154 terim değerlendirilir.
- `data/tr_mini/tr_test.json` (10 test paragrafının Türkçe çevirisi ve terim eşlemesi) ScienceIE metinlerinden türetildiği
  için veriyle birlikte depoya eklenmemiştir; çeviri yapay zekâ ile taslak hazırlanıp elle kontrol edilmiştir.
- Resmi değerlendirme betiği (`scripts/scienceie_eval.py`) değiştirilmemiştir; Windows'taki kodlama sorunu `src/evaluate.py` içinde çözülmüştür.

## Depo yapısı

```
src/brat.py            .ann/.txt okuma-yazma
src/bio.py             belirteçleme, cümle bölme, BIO dönüşümü
src/evaluate.py        resmi değerlendirme betiğinin sarmalayıcısı
src/gazetteer.py       terim sözlüğü yöntemi
src/crf.py             CRF dizi etiketleyici (sözlük özniteliği 5 katlı çapraz üretimle)
src/altkume.py         öğrenme eğrisi için iç içe eğitim alt kümeleri
src/turkce.py          Türkçe terimler için kök düzeyinde normalleştirme ve eşleşme
scripts/               her aşamanın betikleri (yukarıdaki tablo)
scripts/scienceie_eval.py  resmi SemEval-2017 Görev 10 değerlendirme betiği
results/               tablolar, grafikler, örnek HTML
```

## Kaynaklar

- Augenstein ve diğ. (2017). SemEval 2017 Task 10: ScienceIE. arXiv:1704.02853
- Beltagy, Lo, Cohan (2019). SciBERT: A Pretrained Language Model for Scientific Text. EMNLP-IJCNLP.
- Devlin ve diğ. (2019). BERT. NAACL-HLT.
- Lafferty, McCallum, Pereira (2001). Conditional Random Fields. ICML. (sklearn-crfsuite / CRFsuite)

## Üretken yapay zekâ kullanımı

Kodların yazımında ve sonuçların yorumlanmasında Anthropic'in Claude modelinden yardım alınmıştır; ayrıntılar raporda belirtilmiştir.
Bütün deneyler proje yürütücüsünün bilgisayarında çalıştırılmış ve sonuçlar bu betiklerle üretilmiştir.
