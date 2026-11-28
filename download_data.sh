#!/usr/bin/env bash
# Downloads the public CoRE MOF 2024 files needed for task 1 into raw/
set -e
mkdir -p raw && cd raw
Z=https://zenodo.org/records/15055758/files
for f in ASR_data_SI_20250204.csv FSR_data_SI_20250204.csv ION_data_SI_20250204.csv water.zip; do
  curl -sSL -o "$f" "$Z/$f?download=1"
done
curl -sSL -o rec.csv "$Z/12089-recommended-screening-list.csv?download=1"
mkdir -p water && unzip -oq water.zip -d water
echo "Done. Now run: python prep_data.py raw data"
