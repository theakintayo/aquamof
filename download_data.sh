#!/usr/bin/env bash
# Downloads everything prep_data.py needs into raw/  (no CSD licence required)
set -e
mkdir -p raw && cd raw
# properties of ALL computation-ready CoRE MOF 2024 entries (SI + CSD-derived), ~42 MB
curl -sSL -o CR.json https://raw.githubusercontent.com/mtap-research/CoRE-MOF-Tools/main/CoREMOF/data/info/CR.json
# list of the 12,089 recommended unique computation-ready MOFs
curl -sSL -o rec.csv "https://zenodo.org/records/15055758/files/12089-recommended-screening-list.csv?download=1"
echo "Done. Now run: python prep_data.py raw data"
