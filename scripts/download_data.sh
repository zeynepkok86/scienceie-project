#!/usr/bin/env bash
# ScienceIE (SemEval-2017 Task 10) verisini resmi görev sitesinin deposundan indirir.
# Veri bu depoya konmaz; erişim yolu: https://scienceie.github.io/resources.html
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw
BASE=https://github.com/ScienceIE/scienceie.github.io/raw/master/resources
for f in scienceie2017_train.zip scienceie2017_dev.zip semeval_articles_test.zip; do
  [ -f "$f" ] || curl -sSL -o "$f" "$BASE/$f"
  unzip -q -o "$f"
done
cd ..
rm -rf train dev test
mv raw/train2 train; mv raw/dev dev; mv raw/semeval_articles_test test
echo "Hazır: data/train ($(ls train/*.ann | wc -l) belge), data/dev ($(ls dev/*.ann | wc -l)), data/test ($(ls test/*.ann | wc -l))"
