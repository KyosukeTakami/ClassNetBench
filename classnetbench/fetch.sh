#!/usr/bin/env bash
# Fetch ClassNetBench public datasets from their original hosts (research use;
# see SIENA datasets page for terms). Never committed to the repo.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data_public/raw && cd data_public/raw
BASE="https://www.stats.ox.ac.uk/~snijders/siena"
for z in klas12b.zip s50_data.zip; do
  [ -f "$z" ] || curl -sL -o "$z" "$BASE/$z"
done
unzip -o -q klas12b.zip -d klas12b
unzip -o -q s50_data.zip -d s50
echo "fetched: klas12b (Knecht 2008), s50 (Teenage Friends & Lifestyle)"
