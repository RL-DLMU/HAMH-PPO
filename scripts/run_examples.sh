#!/usr/bin/env bash
# Example POSIX launcher: HAMHRec and original HAMH-PPO on mydata4x4, seed 1.
# Set NGPU=0 (or 1) before running. Requires data/raw_data/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [ ! -d data/raw_data ]; then
  echo "data/raw_data was not found. Restore the raw CityFlow data first (see data/README.md)." >&2
  exit 1
fi
NGPU="${NGPU:-0}"
python run.py -a hamhppo_rec300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMHREC300_mydata_s1 --seed 1 --ngpu "$NGPU" --debug False
python run.py -a hamhppo300 -w cityflow -n cityflow_mydata4x4 \
  --prefix HAMH300_mydata_s1 --seed 1 --ngpu "$NGPU" --debug False
