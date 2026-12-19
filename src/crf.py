"""Hazır dizi etiketleyici 1: Koşullu Rastgele Alanlar (CRF, sklearn-crfsuite / CRFsuite).
Öznitelikler: sözcük biçimi, küçük harf, ön/son ekler, yazım şekli (Xxx, dd...), komşu sözcükler
ve (isteğe bağlı) terim sözlüğünde eşleşme bilgisi.
"""
import re
import sklearn_crfsuite
from .bio import tokenize, sentences, doc_to_bio, bio_to_spans


def shape(w):
    s = re.sub("[A-Z]", "X", w); s = re.sub("[a-z]", "x", s); s = re.sub("[0-9]", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)  # tekrarları kısalt: Xxxxx -> Xxx


def word_feats(w, p):
    return {f"{p}w": w.lower(), f"{p}shape": shape(w), f"{p}suf3": w[-3:].lower(), f"{p}pre3": w[:3].lower(),
            f"{p}upper": w.isupper(), f"{p}title": w.istitle(), f"{p}digit": any(c.isdigit() for c in w)}


def sent_features(toks, gaz_tags=None):
    feats = []
    for i, w in enumerate(toks):
        f = {"bias": 1.0, "suf2": w[-2:].lower(), "suf4": w[-4:].lower(), "len": min(len(w), 12)}
        f.update(word_feats(w, ""))
        for off in (-2, -1, 1, 2):
            j = i + off
            if 0 <= j < len(toks):
                f.update(word_feats(toks[j], f"{off}:"))
            else:
                f[f"{off}:pad"] = True
        f["bigram-1"] = (toks[i - 1].lower() if i else "<s>") + "|" + w.lower()
        f["bigram+1"] = w.lower() + "|" + (toks[i + 1].lower() if i + 1 < len(toks) else "</s>")
        if gaz_tags is not None:
            f["gaz"] = gaz_tags[i]
            f["gaz_type"] = gaz_tags[i][2:] if gaz_tags[i] != "O" else "O"
        feats.append(f)
    return feats


def gaz_tags_for(text, sent, gaz_entries, gaz):
    """Cümle belirteçleri için sözlük eşleşmesinden BIO etiketleri üretir."""
    spans = gaz.predict(text, entries=gaz_entries)
    tags = ["O"] * len(sent)
    for s in spans:
        idx = [i for i, (_, a, b) in enumerate(sent) if a >= s.start and b <= s.end]
        for j, i in enumerate(idx):
            tags[i] = ("B-" if j == 0 else "I-") + s.label
    return tags


class CRFTagger:
    def __init__(self, c1=0.1, c2=0.1, max_iter=150, gaz=None, gaz_ratio=0.1, strategy="shortest"):
        self.crf = sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter,
                                        all_possible_transitions=True)
        self.gaz, self.gaz_ratio, self.strategy = gaz, gaz_ratio, strategy
        self.entries = gaz.entries(gaz_ratio) if gaz else None

    def _doc_sents(self, text):
        toks = tokenize(text)
        return [[t for t in toks if t[1] >= ss and t[2] <= se] for ss, se in sentences(text)]

    def _X(self, text, sents, gaz=None, entries=None):
        gaz, entries = gaz or self.gaz, entries if entries is not None else self.entries
        return [sent_features([t for t, _, _ in s],
                              gaz_tags_for(text, s, entries, gaz) if gaz else None) for s in sents]

    def fit(self, docs, n_folds=5):
        """Sözlük özniteliği kullanılıyorsa eğitim belgelerinin sözlük etiketleri, o belgeyi görmemiş bir
        sözlükle üretilir (k katlı 'jackknife'). n_folds=0 verilirse ilk (hatalı) deneme yeniden üretilir. Aksi halde sözlük eğitimde neredeyse kusursuz olur,
        CRF ona aşırı güvenir ve yeni metinde başarım düşer (öznitelik sızıntısı)."""
        from .gazetteer import Gazetteer
        X, y = [], []
        ids = list(docs)
        fold_of = {d: i % max(n_folds, 1) for i, d in enumerate(ids)}
        fold_gaz = {}
        if self.gaz and n_folds == 0:  # sızıntılı (hatalı) ilk deneme: tek sözlük, eğitimin tamamından
            fold_gaz = {k: (self.gaz, self.entries) for k in range(5)}
            fold_of = {d: i % 5 for i, d in enumerate(ids)}
        elif self.gaz:
            for k in range(n_folds):
                g = Gazetteer(stem=self.gaz.stem, lower=self.gaz.lower).fit({d: docs[d] for d in ids if fold_of[d] != k})
                fold_gaz[k] = (g, g.entries(self.gaz_ratio))
        for d in ids:
            text, spans = docs[d]
            bio = doc_to_bio(text, spans, self.strategy)
            sents = [[(t, a, b) for t, a, b, _ in s] for s in bio]
            g, e = fold_gaz.get(fold_of[d], (None, None))
            X += self._X(text, sents, g, e)
            y += [[tag for *_, tag in s] for s in bio]
        self.crf.fit(X, y)
        return self

    def predict(self, text):
        sents = [s for s in self._doc_sents(text) if s]
        out = []
        for s, tags in zip(sents, self.crf.predict(self._X(text, sents))):
            out += bio_to_spans(s, tags)
        return out
