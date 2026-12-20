#!/bin/bash
# Replay recorded attack sessions through the public Safhire implementation.
# Usage (from the tdsc directory, after scripts/download_inputs.py):
#   bash safhire_replay/run.sh OUT_DIR [CORES]
# Steps: install Julia 1.11.6 and Safhire fa63c005 under OUT_DIR, rerun the
# frozen extraction of two four-bit ResNet-20 models while recording sessions
# 1-40 and every 125th later session, then evaluate the recorded sessions with
# Safhire in the clear and under encryption.
set -eu
OUT=$(mkdir -p "$1" && cd "$1" && pwd)
CORES=${2:-4-19}
T=$(pwd)
HERE=$T/safhire_replay
PY=${PYTHON:-python3}
JV=julia-1.11.6
JSHA=e99e52e2029d845097c68f2372d836186f0eb3fb897a9dde0bdf9ee9250d03d5
SAF_COMMIT=fa63c005b1911071906af2764880f9484f942f7c

if [ ! -x "$OUT/$JV/bin/julia" ]; then
  curl -fsSL -o "$OUT/$JV.tar.gz" https://julialang-s3.julialang.org/bin/linux/x64/1.11/$JV-linux-x86_64.tar.gz
  echo "$JSHA  $OUT/$JV.tar.gz" | sha256sum -c -
  tar -xzf "$OUT/$JV.tar.gz" -C "$OUT"
fi
if [ ! -d "$OUT/SAFHIRE" ]; then
  git clone -q https://github.com/sacs-epfl/SAFHIRE "$OUT/SAFHIRE"
fi
git -C "$OUT/SAFHIRE" checkout -q "$SAF_COMMIT"
export JULIA_DEPOT_PATH=$OUT/depot
"$OUT/$JV/bin/julia" --project="$OUT/SAFHIRE" -e 'using Pkg; Pkg.instantiate()'

# The extraction processes start from this interpreter, which loads the
# read-only recording hook (capture/sitecustomize.py).
printf '#!/bin/bash\nexport PYTHONPATH="%s/capture${PYTHONPATH:+:$PYTHONPATH}"\nexec %s "$@"\n' \
  "$HERE" "$(command -v $PY)" > "$OUT/py_capture"
chmod +x "$OUT/py_capture"

DS10="--dataset cifar10 --num-classes 10 --dataset-archive $T/data/cifar-10-python.tar.gz --dataset-sha256 6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
DS100="--dataset cifar100 --num-classes 100 --dataset-archive $T/data/cifar-100-python.tar.gz --dataset-sha256 85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"
LOW="--w-bits 4 --reply-bits 16 --completion-controls 1,2,4,8,15 --aggregate-carriers 4"
run() {  # tag dataset-args checkpoint checkpoint-sha model
  local tag=$1 ds=$2 ck=$3 cks=$4 md=$T/models4bit/$5
  mkdir -p "$OUT/cap-$tag"
  P050_CAPTURE_DIR=$OUT/cap-$tag P050_CAPTURE_FIRST=40 P050_CAPTURE_EVERY=125 \
    "$OUT/py_capture" scripts/run_e2_job.py resnet20 --run-root "$OUT/runs" --repo "$(cd .. && pwd)" \
      --venv "$OUT/py_capture" --cores "$CORES" --run-tag capture-$tag $ds --checkpoint "$ck" --checkpoint-sha256 $cks \
      --integer-model-dir "$md" \
      --integer-model-arrays-sha256 $(sha256sum "$md/integer_model.npz" | cut -d' ' -f1) \
      --integer-model-meta-sha256 $(sha256sum "$md/integer_model.json" | cut -d' ' -f1) \
      $LOW > "$OUT/capture-$tag.log" 2>&1
  PYTHONPATH=.:scripts $PY "$HERE/prep.py" "$md" "$OUT/cap-$tag" "$OUT/data-$tag" > "$OUT/prep-$tag.log"
  for mode in clear fhe; do
    taskset -c "$CORES" "$OUT/$JV/bin/julia" -t auto --project="$OUT/SAFHIRE" "$HERE/replay.jl" \
      "$OUT/SAFHIRE" "$OUT/data-$tag" $mode | tee "$OUT/replay-$tag-$mode.log" | grep -e RESULT -e MISMATCH
  done
}
run heldout-r20-4 "$DS100" "$T/data/cifar100_resnet20.pt" 23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d cifar100-resnet20-s20261220
run dev-r20-4a "$DS10" "$T/data/cifar10_resnet20.pt" 4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8 cifar10-resnet20-s20261216
