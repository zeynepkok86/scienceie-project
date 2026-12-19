"""Türkçe terimler için kök düzeyinde normalleştirme.
Sorun: Türkçede durum ve iyelik ekleri sözcüğe yapışıktır ("titanyum alaşımlarının", "algılayıcı ağlarda").
Belirteç düzeyinde çalışan etiketleyici eki terimden ayıramaz; bu yüzden tam karakter eşleşmesi yerine
terimler kök biçimine indirgenerek karşılaştırılır: "Titanyum alaşımlarının" -> "titanyum alaşım".
Türkçe ad öbeklerinde ekler öbeğin son sözcüğüne (baş sözcük) gelir; bu yüzden yalnızca son sözcük
köke indirilir, önceki sözcükler küçük harfe çevrilip korunur.
Kök bulma: zeyrek (Zemberek'in Python uyarlaması) varsa biçimbilimsel çözümleme, yoksa ya da sözcük
tanınmazsa basit kural tabanlı ek atma.
"""
import functools

TR_HARFLER = set("çğıöşüÇĞİÖŞÜ")
# En uzundan kısaya; yalnızca ad çekim ekleri (çoğul, iyelik, durum). Türetim ekleri korunur.
EKLER = ["ları", "leri", "ndan", "nden", "nın", "nin", "nun", "nün", "nda", "nde", "dan", "den", "tan", "ten",
         "lar", "ler", "ın", "in", "un", "ün", "da", "de", "ta", "te", "nı", "ni", "nu", "nü", "ı", "i", "u", "ü"]


def turkce_mi(metin):
    return any(c in TR_HARFLER for c in metin)


def kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


@functools.lru_cache(maxsize=1)
def _cozumleyici():
    try:
        import logging
        logging.getLogger("zeyrek").setLevel(logging.ERROR)
        import zeyrek
        return zeyrek.MorphAnalyzer()
    except Exception:  # zeyrek kurulu değilse kural tabanlı yönteme düşülür
        return None


def yumusamayi_geri_al(w):
    """Ek atılınca yumuşamış kalan son ünsüzü sözlük biçimine döndürür: iletkenliğ -> iletkenlik."""
    if len(w) > 4 and w[-1] in "ğbc":
        return w[:-1] + {"ğ": "k", "b": "p", "c": "ç"}[w[-1]]
    return w


def kural_ile_kok(w, en_az=4, en_cok=3):
    for _ in range(en_cok):
        for ek in EKLER:
            if w.endswith(ek) and len(w) - len(ek) >= en_az:
                w = w[:-len(ek)]
                break
        else:
            break
    return yumusamayi_geri_al(w)


@functools.lru_cache(maxsize=50000)
def sozcuk_koku(w):
    w = kucuk(w)
    for k in ("'", "’"):  # Türkçe yazımda özel ad ve kısaltmaların ekleri kesme ile ayrılır: SNR'ye -> snr
        if k in w:
            return w.split(k)[0]
    a = _cozumleyici()
    if a is not None:
        try:
            coz = a.analyze(w)[0]
        except Exception:
            coz = []
        coz = [c for c in coz if c.lemma != "Unk"]
        # Terimler ad öbeğidir: ad/sıfat çözümlemeleri öne alınır ("çalışma" emir kipi değil, ad olarak çözülsün)
        coz.sort(key=lambda c: c.pos not in ("Noun", "Adj"))
        if coz:
            # Biçim: "[lemma:Tür] gövde:Tür|türetim:Ek→Tür+çekim:Ek..."; '|' türetim sınırıdır.
            yuzey = coz[0].formatted.split("] ", 1)[1]
            gruplar = yuzey.split("|")
            if len(gruplar) == 1:
                return kucuk(coz[0].lemma)  # türetimsiz ad: sözlük biçimi (mikroskobu -> mikroskop)
            # türetilmiş ad: türetim eklerini koru, ilk yüzeyli çekim ekinde dur (hesaplamaları -> hesaplama).
            # Çekimden sonra gelen türetimler (-ki: sınıflandırmasındaki) terimin parçası sayılmaz.
            # Yüzeysiz türetim (Zero→Noun: mimarisinin) boş dize katkısı yapar.
            kok = ""
            for g in gruplar:
                parcalar = g.split("+")
                kok += parcalar[0].split(":")[0] if ":" in parcalar[0] else ""
                if any(":" in p for p in parcalar[1:]):
                    break
            return yumusamayi_geri_al(kok)
    return kural_ile_kok(w)


def terim_koku(terim, turkce=None):
    """'Titanyum alaşımlarının' -> 'titanyum alaşım'. turkce=None ise terimin kendisine bakılır; paragrafın
    dili biliniyorsa (ör. arayüzde turkce_mi(paragraf)) verilmelidir, çünkü 'numunelerin' gibi Türkçe
    sözcükler Türkçeye özgü harf içermeyebilir. İngilizce terim yalnızca küçültülür."""
    ss = terim.split()
    if not ss:
        return ""
    if turkce is None:
        turkce = turkce_mi(terim)
    if not turkce:
        return kucuk(" ".join(ss))
    return " ".join([kucuk(s) for s in ss[:-1]] + [sozcuk_koku(ss[-1])])


def kok_eslesme_f1(tahmin, altin, turkce=True):
    """tahmin/altin: [(terim metni, tür)]. Kök düzeyinde (tür dahil) P, R, F1."""
    T = {(terim_koku(t, turkce), y) for t, y in tahmin}; A = {(terim_koku(t, turkce), y) for t, y in altin}
    tp = len(T & A)
    P = tp / len(T) if T else 0.0; R = tp / len(A) if A else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)
