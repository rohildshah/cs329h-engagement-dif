#!/usr/bin/env bash
# Download and extract KuaiRand-Pure (47 MB) from Zenodo into data/raw/.
# Dataset: Gao et al. (2022), https://kuairand.com, licensed CC BY-SA 4.0.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
if [ -f data/raw/KuaiRand-Pure/data/log_random_4_22_to_5_08_pure.csv ]; then
  echo "KuaiRand-Pure already present."; exit 0
fi
curl -L --fail -o data/raw/KuaiRand-Pure.tar.gz \
  "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz?download=1"
tar -xzf data/raw/KuaiRand-Pure.tar.gz -C data/raw
echo "Extracted to data/raw/KuaiRand-Pure/"
