"""Resmi ScienceIE değerlendirme betiğini (scripts/scienceie_eval.py) sessizce çağıran sarmalayıcı.
- boundary+type (Alt görev A+B, bu projenin ana ölçütü): remove_anno='rel'
- yalnız sınır (Alt görev A):                          remove_anno='types'
"""
import contextlib, io, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import functools  # noqa: E402
import scienceie_eval  # noqa: E402
from scienceie_eval import calculateMeasures  # noqa: E402

# Resmi betik dosyaları kodlama belirtmeden açıyor. Windows'ta varsayılan kodlama cp1254 olduğu için
# UTF-8 metinlerde hata veriyor. Betiğin kendisini değiştirmeden, yalnızca onun içindeki open'ı UTF-8'e sabitliyoruz.
scienceie_eval.open = functools.partial(open, encoding="utf-8")


def _run(gold, pred, mode):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m = calculateMeasures(gold, pred, mode)
    return {k: {kk: float(vv) for kk, vv in v.items()} for k, v in m.items()}


def evaluate(gold_dir, pred_dir):
    return {"boundary_type": _run(gold_dir, pred_dir, "rel"),
            "boundary_only": _run(gold_dir, pred_dir, "types")}


def fmt(res):
    bt, bo = res["boundary_type"], res["boundary_only"]
    rows = [f"{'':12s}{'P':>7s}{'R':>7s}{'F1':>7s}{'destek':>8s}"]
    for k in ("Process", "Task", "Material", "overall"):
        if k in bt:
            v = bt[k]
            rows.append(f"{k:12s}{v['precision']:7.3f}{v['recall']:7.3f}{v['f1-score']:7.3f}{int(v['support']):8d}")
    v = bo["overall"]
    rows.append(f"{'sınır-only':12s}{v['precision']:7.3f}{v['recall']:7.3f}{v['f1-score']:7.3f}{int(v['support']):8d}")
    return "\n".join(rows)
