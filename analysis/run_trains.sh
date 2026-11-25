#!/usr/bin/env bash
# Parallel training dispatcher.
#   analysis/run_trains.sh JOBFILE "GPU_LIST" FIRST LAST LOGDIR
# JOBFILE lines (tab-separated): <out_dir>  <train_path>  <val_path>  <extra args...>
# Runs lines FIRST..LAST, one per GPU concurrently. Refuses to overwrite an
# existing output dir. Uses src/train.py.
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=$1; GPUS=($2); FIRST=$3; LAST=$4; LOGDIR=$5
mkdir -p "$LOGDIR"
i=0
while IFS=$'\t' read -r OUT TRAIN VAL EXTRA; do
  i=$((i+1)); [ $i -lt $FIRST ] && continue; [ $i -gt $LAST ] && break
  [ -z "${OUT:-}" ] && continue
  if [ -e "$OUT" ]; then echo "SKIP(exists) $OUT"; continue; fi
  G=${GPUS[$(( (i-FIRST) % ${#GPUS[@]} ))]}
  echo "gpu$G -> $OUT"
  CUDA_VISIBLE_DEVICES=$G "${PYTHON:-python3}" -m src.train \
    --train-path "$TRAIN" --val-path "$VAL" --output-dir "$OUT" $EXTRA \
    > "$LOGDIR/$(basename "$OUT").log" 2>&1 &
done < "$JOB"
wait
echo "batch $FIRST..$LAST done"
