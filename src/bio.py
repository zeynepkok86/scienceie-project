"""Belirteçleme (offset korumalı), cümle bölme ve BIO dönüşümü."""
import re
from .brat import Span

TOKEN_RE = re.compile(r"\w+(?:[-'’]\w+)*|[^\w\s]", re.UNICODE)
# Cümle sonu: . ? ! ardından boşluk ve büyük harf/rakam/parantez
SENT_END_RE = re.compile(r"(?<=[.?!])\s+(?=[A-Z0-9(\[])")


def tokenize(text):
    """[(token, start, end), ...] döndürür."""
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def sentences(text):
    """Paragrafı cümlelere böler; [(sent_start, sent_end), ...]"""
    bounds, start = [], 0
    for m in SENT_END_RE.finditer(text):
        bounds.append((start, m.start()))
        start = m.end()
    bounds.append((start, len(text)))
    return [(s, e) for s, e in bounds if text[s:e].strip()]


def remove_overlaps(spans, strategy="longest"):
    """BIO iç içe terimleri gösteremez; çakışmayan bir alt küme seçer.
    strategy: 'longest' (dış terimi tut) veya 'shortest' (iç terimi tut)."""
    key = (lambda s: -(s.end - s.start)) if strategy == "longest" else (lambda s: s.end - s.start)
    chosen = []
    for s in sorted(spans, key=lambda s: (key(s), s.start)):
        if all(s.end <= c.start or s.start >= c.end for c in chosen):
            chosen.append(s)
    return sorted(chosen, key=lambda s: s.start)


def doc_to_bio(text, spans, strategy="longest"):
    """Belgeyi cümle listesine çevirir: her cümle [(token, start, end, tag), ...]."""
    spans = remove_overlaps(spans, strategy)
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    for s in spans:
        idx = [i for i, (_, a, b) in enumerate(toks) if a < s.end and b > s.start]
        for j, i in enumerate(idx):
            tags[i] = ("B-" if j == 0 else "I-") + s.label
    out = []
    for ss, se in sentences(text):
        sent = [(t, a, b, tags[i]) for i, (t, a, b) in enumerate(toks) if a >= ss and b <= se]
        if sent:
            out.append(sent)
    return out


def bio_to_spans(sent_tokens, tags):
    """sent_tokens: [(token, start, end), ...], tags: BIO etiketleri -> [Span]."""
    spans, cur = [], None
    for (tok, a, b), tag in zip(sent_tokens, tags):
        if tag.startswith("B-") or (tag.startswith("I-") and (cur is None or cur[2] != tag[2:])):
            if cur:
                spans.append(Span(*cur))
            cur = [a, b, tag[2:]]
        elif tag.startswith("I-"):
            cur[1] = b
        else:
            if cur:
                spans.append(Span(*cur))
            cur = None
    if cur:
        spans.append(Span(*cur))
    return spans
