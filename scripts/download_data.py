"""ScienceIE verisini indirir (Windows/macOS/Linux; bash gerektirmez).
Kaynak: https://scienceie.github.io/resources.html  ->  data/train, data/dev, data/test
"""
import os, shutil, urllib.request, zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASE = "https://github.com/ScienceIE/scienceie.github.io/raw/master/resources/"
FILES = {"scienceie2017_train.zip": ("train2", "train"),
         "scienceie2017_dev.zip": ("dev", "dev"),
         "semeval_articles_test.zip": ("semeval_articles_test", "test")}

raw = os.path.join(ROOT, "data", "raw"); os.makedirs(raw, exist_ok=True)
for name, (inner, target) in FILES.items():
    z = os.path.join(raw, name)
    if not os.path.exists(z):
        print("indiriliyor:", name); urllib.request.urlretrieve(BASE + name, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(raw)
    dst = os.path.join(ROOT, "data", target)
    shutil.rmtree(dst, ignore_errors=True); shutil.move(os.path.join(raw, inner), dst)
    print(f"data/{target}: {sum(n.endswith('.ann') for n in os.listdir(dst))} belge")
