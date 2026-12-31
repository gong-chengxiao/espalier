#!/usr/bin/env bash
# Downloads the public sources of SWE-bench, SWE-Gym and Linux, and the two BGE models. Resumable.
# Usage: bash data/fetch.sh DATA MODELS
set -euo pipefail
data="$(mkdir -p "$1" && cd "$1" && pwd)"; models="$(mkdir -p "$2" && cd "$2" && pwd)"
D="$data/l3b"; mkdir -p "$D"/{swe,traj,repos,tar,changelog,chunks,tmp}
hf=https://huggingface.co
get() { [ -s "$1" ] || { curl -sSfL -o "$1.part" "$2" && mv "$1.part" "$1"; }; }

get "$D/swe/SWE-bench.parquet"     $hf/datasets/princeton-nlp/SWE-bench/resolve/main/data/test-00000-of-00001.parquet
get "$D/swe/SWE-bench-dev.parquet" $hf/datasets/princeton-nlp/SWE-bench/resolve/main/data/dev-00000-of-00001.parquet
get "$D/swe/SWE-Gym.parquet"       $hf/datasets/SWE-Gym/SWE-Gym/resolve/main/data/train-00000-of-00001.parquet
cp -n "$D/swe/SWE-Gym.parquet" "$D/traj/swegym.parquet"
for i in 0 1 2; do
    get "$D/traj/gym$i.parquet" $hf/datasets/SWE-Gym/OpenHands-Sampled-Trajectories/resolve/main/data/train.raw-0000$i-of-00003.parquet
done
python3 - "$D/swe" <<'PY'
import hashlib, json, os, sys
d = sys.argv[1]
src = [("princeton-nlp/SWE-bench", "test", "SWE-bench.parquet"), ("princeton-nlp/SWE-bench", "dev", "SWE-bench-dev.parquet"),
       ("SWE-Gym/SWE-Gym", "train", "SWE-Gym.parquet")]
json.dump({"sources": [dict(dataset=a, split=b, file=f, sha256=hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest())
                       for a, b, f in src]}, open(os.path.join(d, "manifest.json"), "w"), indent=1)
PY
for r in django/django sympy/sympy scikit-learn/scikit-learn sphinx-doc/sphinx matplotlib/matplotlib pytest-dev/pytest \
         pydata/xarray astropy/astropy pylint-dev/pylint psf/requests mwaskom/seaborn pallets/flask \
         getmoto/moto python/mypy iterative/dvc Project-MONAI/MONAI pydantic/pydantic dask/dask conan-io/conan \
         facebookresearch/hydra modin-project/modin pandas-dev/pandas bokeh/bokeh; do
    g="$D/repos/${r#*/}.git"
    [ -e "$g/DONE" ] || { rm -rf "$g"; git clone -q --bare "https://github.com/$r.git" "$g" && touch "$g/DONE"; }
done
{ for i in $(seq 0 19); do echo 3.$i; done; for i in $(seq 0 20); do echo 4.$i; done
  for i in $(seq 0 19); do echo 5.$i; done; for i in $(seq 0 12); do echo 6.$i; done; } > "$D/mainline.txt"
printf '%s\n' 3.10.50 3.10.108 3.16.40 3.16.85 3.18.70 3.18.140 4.4.150 4.4.302 4.9.170 4.9.337 4.14.170 4.14.336 \
    4.19.160 4.19.325 5.4.150 5.4.302 5.10.140 5.10.276 5.15.110 5.15.227 6.1.50 6.1.100 6.1.193 6.6.30 6.6.60 6.6.163 > "$D/stable.txt"
for v in $(cat "$D/mainline.txt" "$D/stable.txt"); do
    get "$D/tar/linux-$v.tar.xz" https://cdn.kernel.org/pub/linux/kernel/v${v%%.*}.x/linux-$v.tar.xz
done
# The Android branches move. The paper used their state of December 2026.
for b in android12-5.10 android13-5.15 android14-6.1 android15-6.6; do
    get "$D/tar/linux-$b.tar.gz" https://codeload.github.com/aosp-mirror/kernel_common/tar.gz/refs/heads/$b
done
for v in 6.1.120 6.1.121 6.1.122 6.6.70 6.6.71 6.6.72 6.12.5 6.12.6 6.12.7 6.12.8; do
    get "$D/changelog/ChangeLog-$v" https://cdn.kernel.org/pub/linux/kernel/v6.x/ChangeLog-$v
done
for m in bge-small-en-v1.5 bge-large-en-v1.5; do
    mkdir -p "$models/$m"
    for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do
        get "$models/$m/$f" $hf/BAAI/$m/resolve/main/$f
    done
done
