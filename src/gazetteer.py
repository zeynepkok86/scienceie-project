"""Terim sözlüğü (gazetteer) temel yöntemi.
Eğitim kümesindeki etiketli terimlerden bir sözlük kurulur; yeni metinde belirteç dizileri
soldan sağa en uzun eşleşme ile aranır. Her girdiye eğitimde en sık aldığı tür verilir.
Varyantlar: büyük/küçük harf duyarlı ya da duyarsız eşleşme, basit çoğul eki atma.
İsteğe bağlı süzgeç: bir girdinin eğitim metninde geçtiği yerlerin ne kadarında terim olarak
etiketlendiği ('etiketlenme oranı') eşikten düşükse girdi atılır (ör. 'model', 'data' gibi
çok genel sözcüklerin yanlış pozitiflerini azaltmak için). Eşik geliştirme kümesinde seçilir.
"""
import collections
from .bio import tokenize
from .brat import Span


def norm_token(t, stem=False, lower=True):
    if lower:
        t = t.lower()
    if stem and len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]  # basit çoğul eki atma: 'simulations' -> 'simulation'
    return t


def key_of(text, stem=False, lower=True):
    return tuple(norm_token(t, stem, lower) for t, _, _ in tokenize(text))


class Gazetteer:
    def __init__(self, stem=False, max_len=None, lower=True):
        self.stem, self.lower = stem, lower
        self.max_len = max_len
        self.label_counts = collections.defaultdict(collections.Counter)
        self.annotated = collections.Counter()
        self.occurrences = collections.Counter()

    def fit(self, docs):
        for text, spans in docs.values():
            for s in spans:
                k = key_of(text[s.start:s.end], self.stem, self.lower)
                if k:
                    self.label_counts[k][s.label] += 1
                    self.annotated[k] += 1
        self.longest = max(len(k) for k in self.label_counts)
        if self.max_len:
            self.longest = min(self.longest, self.max_len)
        # Etiketlenme oranı için: her girdi eğitim metinlerinde kaç kez geçiyor?
        for text, _ in docs.values():
            toks = [norm_token(t, self.stem, self.lower) for t, _, _ in tokenize(text)]
            for i in range(len(toks)):
                for n in range(1, self.longest + 1):
                    k = tuple(toks[i:i + n])
                    if k in self.label_counts:
                        self.occurrences[k] += 1
        return self

    def entries(self, min_ratio=0.0, min_count=1):
        out = {}
        for k, c in self.label_counts.items():
            ratio = self.annotated[k] / max(self.occurrences[k], self.annotated[k])
            if ratio >= min_ratio and self.annotated[k] >= min_count:
                out[k] = c.most_common(1)[0][0]
        return out

    def predict(self, text, min_ratio=0.0, min_count=1, entries=None):
        entries = entries if entries is not None else self.entries(min_ratio, min_count)
        toks = tokenize(text)
        keys = [norm_token(t, self.stem, self.lower) for t, _, _ in toks]
        spans, i = [], 0
        while i < len(toks):
            for n in range(min(self.longest, len(toks) - i), 0, -1):
                k = tuple(keys[i:i + n])
                if k in entries:
                    spans.append(Span(toks[i][1], toks[i + n - 1][2], entries[k]))
                    i += n
                    break
            else:
                i += 1
        return spans
