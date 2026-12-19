"""ScienceIE brat standoff (.ann/.txt) okuma ve yazma yardımcıları."""
import os
from dataclasses import dataclass

LABELS = ("Process", "Task", "Material")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str = ""


def read_doc(folder, doc_id):
    """Bir belgenin metnini ve terim (T) anotasyonlarını döndürür. İlişkiler (R, *) atlanır."""
    with open(os.path.join(folder, doc_id + ".txt"), encoding="utf-8") as f:
        text = f.read()
    spans = []
    with open(os.path.join(folder, doc_id + ".ann"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts[0].startswith("T"):
                continue
            label, *offs = parts[1].split()
            # Süreksiz (discontinuous) span olursa "s1 e1;s2 e2" biçimindedir: ilk başlangıç - son bitiş alınır.
            start, end = int(offs[0]), int(offs[-1].split(";")[-1])
            spans.append(Span(start, end, label, parts[2] if len(parts) > 2 else text[start:end]))
    return text, spans


def list_docs(folder):
    return sorted(f[:-4] for f in os.listdir(folder) if f.endswith(".ann"))


def read_split(folder):
    return {d: read_doc(folder, d) for d in list_docs(folder)}


def write_ann(path, text, spans):
    """Tahminleri resmi değerlendirme betiğinin okuyacağı .ann biçiminde yazar."""
    seen = set()
    with open(path, "w", encoding="utf-8") as f:
        i = 1
        for s in sorted(spans, key=lambda s: (s.start, s.end)):
            key = (s.start, s.end)
            if key in seen:  # aynı aralığa iki tür verilmesin
                continue
            seen.add(key)
            surface = text[s.start:s.end].replace("\n", " ")
            f.write(f"T{i}\t{s.label} {s.start} {s.end}\t{surface}\n")
            i += 1
