#!/usr/bin/env bash
# Extracts versions, chunks and queries, and embeds them (one CUDA GPU). Run data/fetch.sh first.
# Usage: bash data/prepare.sh DATA MODELS
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; data="$(cd "$1" && pwd)"; models="$(cd "$2" && pwd)"; D="$data/l3b"
python3 "$here/extract_swebench.py" "$D"
python3 "$here/extract_swegym.py" "$D"
python3 "$here/chunk_linux.py" "$D/chunks" "$D/tar" $(cat "$D/mainline.txt" "$D/stable.txt") \
    android12-5.10 android13-5.15 android14-6.1 android15-6.6
python3 "$here/extract_linux_texts.py" "$D"
python3 "$here/embed.py" "$data" "$models" w1 w1a w2
