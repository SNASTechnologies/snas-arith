#!/usr/bin/env bash
# PASS 1 / STEP 1 -- Seed replication
#
# Spec: "Run exposure-controlled A, B, and MUL-only for seeds 456 and 789,
#        using GPU 0 and GPU 1 only."
#
# Already trained (verified identical hparams, reused rather than retrained):
#   runs/paper4_exposure_modelA_{small_20k,seed456,seed789}   seeds 123/456/789
#   runs/paper4_exposure_modelB_{small_20k,seed456,seed789}   seeds 123/456/789
#   runs/paper4_mulonly_exposurematched_seed123               seed 123
# Gap: MUL-only at seeds 456 and 789. That is what this script trains.
#
# MUL-only is exposure-matched, not step-matched: 1818 steps x 256 = 465,408
# MUL presentations = 9.09% of A/B's 5,120,000 examples seen. Same convention
# as the existing seed-123 control.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs logs/pass1_step1

for spec in "456:0" "789:1"; do
  SEED="${spec%%:*}"; GPU="${spec##*:}"
  OUT="runs/p1s1_mulonly_exposurematched_seed${SEED}"
  [ -e "$OUT" ] && { echo "REFUSING: $OUT exists"; exit 1; }
  CUDA_VISIBLE_DEVICES="$GPU" "${PYTHON:-python3}" -m src.train \
    --train-path data/mul4_fixed1000/mul_train.jsonl \
    --val-path   data/mul4_fixed1000/mul_val.jsonl \
    --output-dir "$OUT" \
    --seed "$SEED" \
    --max-steps 1818 --batch-size 256 --learning-rate 3e-4 \
    --log-every 200 --eval-every 200 \
    > "logs/pass1_step1/mulonly_seed${SEED}.log" 2>&1 &
done
wait
echo "STEP 1 TRAINING COMPLETE"
tail -n 3 logs/pass1_step1/*.log
