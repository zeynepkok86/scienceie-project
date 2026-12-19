"""Aşama 8b: Terimleri renkli işaretleyen HTML çıktısı (raporda örnek giriş-çıkış görseli için).
Her örnek paragraf için altın etiketler ve her sistemin tahminleri alt alta gösterilir.
Renk = terim türü. Düz yeşil çerçeve: altınla tam eşleşen (doğru) tahmin; kesikli kırmızı çerçeve: hatalı tahmin.
Kullanım:
    python scripts/html_gorsel.py                      # 3 kısa test paragrafı otomatik seçilir
    python scripts/html_gorsel.py S0010938X15301554 ...  # belirli belgeler
    python scripts/html_gorsel.py --tumu                 # 100 test belgesinin hepsi + belge bazında F1 içindekiler tablosu
Çıktı: results/ornekler.html (--tumu ile results/tum_test.html); tarayıcıda açılır
"""
import html, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from src.brat import read_split  # noqa: E402

D = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
SYSTEMS = [("gazetteer", "Terim sözlüğü"), ("crf", "CRF"), ("bert_seed13", "BERT-base"), ("scibert_seed42", "SciBERT")]
COLORS = {"Process": "#cce3fd", "Task": "#fde0cf", "Material": "#c8f0e4"}
NAMES = {"Process": "Süreç", "Task": "Görev", "Material": "Malzeme"}


def read_pred(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if p[0].startswith("T"):
                lab, s, e = p[1].split()[:3]
                out.append((int(s), int(e), lab))
    return out


def render(text, spans, gold=None):
    """İç içe aralıkları destekleyerek HTML üretir. Kesişen (iç içe olmayan) aralıklar atlanır."""
    spans = sorted(set(spans), key=lambda s: (s[0], -s[1]))
    tree, stack = [], []
    for s in spans:
        while stack and stack[-1]["span"][1] <= s[0]:
            stack.pop()
        if stack and s[1] > stack[-1]["span"][1]:
            continue  # kesişme: gösterilemez
        node = {"span": s, "children": []}
        (stack[-1]["children"] if stack else tree).append(node)
        stack.append(node)

    def emit(nodes, a, b):
        out, pos = [], a
        for n in nodes:
            s, e, lab = n["span"]
            out.append(html.escape(text[pos:s]))
            # Stiller satır içi: aynı çıktı arayüzde (scripts/arayuz.py) CSS olmadan da doğru görünür
            border = "1.5px solid transparent" if gold is None else (
                "1.5px solid #0a8a2a" if (s, e, lab) in gold else "1.5px dashed #d33")
            out.append(f'<span style="background:{COLORS.get(lab, "#eee")};border:{border};border-radius:3px;padding:1px 2px;'
                       f'color:#191919" title="{NAMES.get(lab, lab)}">'
                       + emit(n["children"], s, e)
                       + f'<sub style="font-size:9px;color:#555;margin-left:1px">{NAMES.get(lab, lab)[0]}</sub></span>')
            pos = e
        out.append(html.escape(text[pos:b]))
        return "".join(out)
    return emit(tree, 0, len(text))


def main():
    test = read_split(D("data", "test"))
    tumu = "--tumu" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--tumu"]
    ids = sorted(test) if tumu else args or [d for d, _ in sorted(test.items(), key=lambda kv: len(kv[1][0]))
                           if 500 < len(test[d][0]) < 900][:3]
    systems = [(k, n) for k, n in SYSTEMS if os.path.isdir(D("preds", k, "test"))]
    parts = ["""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Terim çıkarımı örnekleri</title><style>
body{font-family:Arial,Helvetica,sans-serif;max-width:1000px;margin:24px auto;color:#191919;line-height:1.9;font-size:14px}
h1{font-size:20px}h2{font-size:15px;margin-top:32px;border-bottom:1px solid #ddd}
.row{display:grid;grid-template-columns:120px 1fr;gap:12px;padding:6px 0;border-bottom:1px dashed #eee}
.lab{font-weight:bold;color:#444}.t{border-radius:3px;padding:1px 2px;border:1.5px solid transparent}
.t.ok{border-color:#0a8a2a}.t.bad{border:1.5px dashed #d33}sub{font-size:9px;color:#555;margin-left:1px}
.legend span{margin-right:14px;padding:2px 6px;border-radius:3px}.score{color:#666;font-size:12px}
</style></head><body><h1>ScienceIE test paragraflarında terim çıkarımı: örnek giriş-çıkışlar</h1>
<p class="legend"><span style="background:#cce3fd">Süreç (S)</span><span style="background:#fde0cf">Görev (G)</span>
<span style="background:#c8f0e4">Malzeme (M)</span><span style="border:1.5px solid #0a8a2a">doğru tahmin</span>
<span style="border:1.5px dashed #d33">hatalı tahmin</span></p>"""]
    if tumu:  # içindekiler: her belge için sistemlerin F1'i, tıklayınca belgeye gider
        def f1(d, k):
            G = {(s.start, s.end, s.label) for s in test[d][1]}; P = set(read_pred(D("preds", k, "test", d + ".ann")))
            return 2 * len(G & P) / (len(G) + len(P)) if G or P else 0.0
        parts.append("<h2>Belgeler (belge bazında F1, sınır+tür)</h2><table style='border-collapse:collapse;font-size:13px'>"
                     "<tr><th style='text-align:left'>Belge</th><th>Terim</th>"
                     + "".join(f"<th style='padding:0 8px'>{n}</th>" for _, n in systems) + "</tr>")
        for d in ids:
            parts.append(f"<tr><td><a href='#{d}'>{d}</a></td><td style='text-align:right'>{len(test[d][1])}</td>"
                         + "".join(f"<td style='text-align:right;padding:0 8px'>{f1(d, k):.2f}</td>" for k, _ in systems) + "</tr>")
        parts.append("</table>")
    for d in ids:
        text, spans = test[d]
        gold = {(s.start, s.end, s.label) for s in spans}
        parts.append(f"<h2 id='{html.escape(d)}'>{html.escape(d)} <span class='score'>({len(gold)} altın terim)</span></h2>")
        parts.append(f'<div class="row"><div class="lab">Altın etiket</div><div>{render(text, list(gold))}</div></div>')
        for k, name in systems:
            P = read_pred(D("preds", k, "test", d + ".ann"))
            tp = len(gold & set(P))
            parts.append(f'<div class="row"><div class="lab">{name}<br><span class="score">{tp}/{len(gold)} doğru, '
                         f'{len(P) - tp} hatalı</span></div><div>{render(text, P, gold)}</div></div>')
    parts.append("</body></html>")
    out = D("results", "tum_test.html" if tumu else "ornekler.html")
    open(out, "w", encoding="utf-8").write("\n".join(parts))
    print("Yazıldı:", out, "| belgeler:", ", ".join(ids))


if __name__ == "__main__":
    main()
