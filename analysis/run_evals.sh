#!/usr/bin/env bash
# Reusable parallel eval dispatcher.
#
#   analysis/run_evals.sh JOBFILE "GPU_LIST" [EXTRA_EVAL_ARGS...]
#
# JOBFILE: tab-separated, one job per line:
#     <checkpoint.pt>  <data_path.jsonl>  <results_json>
# GPU_LIST: space-separated CUDA device ids, e.g. "0 1" or "0 1 2 3".
#
# Jobs are split into contiguous chunks, one chunk per GPU, chunks run
# concurrently. Uses src/eval.py. Refuses to overwrite an
# existing results JSON.
set -uo pipefail
cd "$(dirname "$0")/.."
JOBFILE="$1"; shift
GPUS=($1); shift
EXTRA=("$@")
N=${#GPUS[@]}
JOBLIST=$(mktemp); trap 'rm -f "$JOBLIST"' EXIT
grep -ve '^[[:space:]]*$' "$JOBFILE" > "$JOBLIST" || true   # chunk over job lines, not blank lines
TOTAL=$(( $(wc -l < "$JOBLIST") ))
PER=$(( (TOTAL + N - 1) / N ))
echo "dispatching $TOTAL evals over ${N} gpu(s): ${GPUS[*]}  (<=$PER each)"

for i in "${!GPUS[@]}"; do
  (
    START=$(( i * PER + 1 )); END=$(( START + PER - 1 ))
    sed -n "${START},${END}p" "$JOBLIST" | while IFS=$'\t' read -r CKPT DATA OUT; do
      [ -z "${CKPT:-}" ] && continue
      if [ -e "$OUT" ]; then echo "SKIP(exists) $OUT"; continue; fi
      mkdir -p "$(dirname "$OUT")"
      CUDA_VISIBLE_DEVICES="${GPUS[$i]}" "${PYTHON:-python3}" -m src.eval \
        --checkpoint "$CKPT" --data-path "$DATA" --results-json "$OUT" \
        --print-examples 0 --print-failures 0 --max-new-tokens 16 ${EXTRA[@]+"${EXTRA[@]}"} \
        > "${OUT%.json}.evallog" 2>&1 \
        && echo "ok   $OUT" || echo "FAIL $OUT (see ${OUT%.json}.evallog)"
    done
  ) &
done
wait
echo "dispatcher done"
