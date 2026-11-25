#!/usr/bin/env bash
# PASS 3 / PRIORITY 1 -- clean 4-digit MUL positive control, trained to convergence.
# Existing 20k-step runs top out at 1.68% exact. The question "can this architecture
# learn 4-digit MUL" needs the compute-limited regime removed, so: long runs.
# Leakage-audited: mul_uniq100000 vs pool test = 0.09% commuted, 0.92% product collision.
set -uo pipefail
cd "$(dirname "$0")/../.."
V=data/mul4_pool/mul_val.jsonl
C="--batch-size 256 --learning-rate 3e-4 --log-every 10000 --eval-every 2000"
CUDA_VISIBLE_DEVICES=0 "${PYTHON:-python3}" -m src.train --train-path data/mul4_pool/mul_train.jsonl \
  --val-path $V --output-dir runs/p3p1_mul1M_200k --seed 123 --max-steps 200000 $C \
  > logs/p3p1_mul1M_200k.log 2>&1 &
for spec in "1:456" "2:789" "3:101"; do
  IFS=: read -r G S <<< "$spec"
  CUDA_VISIBLE_DEVICES=$G "${PYTHON:-python3}" -m src.train --train-path data/mul4_sub/mul_uniq100000.jsonl \
    --val-path $V --output-dir runs/p3p1_mul100k_60k_s$S --seed $S --max-steps 60000 $C \
    > logs/p3p1_mul100k_60k_s$S.log 2>&1 &
done
wait
echo "P1 LONG RUNS COMPLETE"
grep -h "Best validation" logs/p3p1_*.log
