#!/usr/bin/env bash
# PASS 1 / STEP 2 -- dataset construction
#
# Spec: "Repeat the key A/B comparison with a second fixed MUL-data regime --
#        likely the 100-example condition and potentially a larger condition where
#        partial generalization is possible. Include naive-mixture versus
#        exposure-controlled comparisons so the paper explicitly separates data
#        scaling from MUL dilution."
#
# Regimes:  unique MUL in {100, 10000}   (the 1000 regime already exists)
# Mixtures: naive  = every unique MUL row once (MUL fraction floats)
#           exposure-controlled = MUL held at 9.09% of rows via --repeat-if-needed
#                                 (A: 10,000 MUL rows; B: 100,000 MUL rows)
# Models:   A = 50k ADD + 50k SUB      B = 500k ADD + 500k SUB
#
# NOTE: A_exp at unique=10000 is byte-identical in composition to A_naive at
# unique=10000 (both are 10,000 MUL rows from the same 10,000 unique). Built once.
set -euo pipefail
cd "$(dirname "$0")/../.."
P="${PYTHON:-python3}"
POOL=data/mul4_pool/mul_train.jsonl
ADD=data/add4_sampled/add_train.jsonl
SUB=data/sub4_sampled/sub_train.jsonl
mkdir -p data/mul4_sub data/pass1_step2

# --- unique-MUL subsets drawn from the shared pool (first-N of a shuffled pool) ---
for N in 100 10000; do
  OUT=data/mul4_sub/mul_uniq${N}.jsonl
  [ -e "$OUT" ] || $P -m src.make_mixed_dataset --source "$POOL" $N \
      --output "$OUT" --manifest "${OUT%.jsonl}.manifest.json" --seed 4002
done

mix () { # mix <name> <add_n> <sub_n> <mulfile> <mul_take> <extra...>
  local NAME=$1 AN=$2 SN=$3 MF=$4 MT=$5; shift 5
  local OUT=data/pass1_step2/${NAME}.jsonl
  [ -e "$OUT" ] && { echo "skip(exists) $NAME"; return; }
  $P -m src.make_mixed_dataset \
     --source "$ADD" "$AN" --source "$SUB" "$SN" --source "$MF" "$MT" \
     --output "$OUT" --manifest "data/pass1_step2/${NAME}.manifest.json" \
     --shuffle --seed 3001 "$@" > /dev/null
  echo "built $NAME -> $(wc -l < "$OUT") rows"
}

U100=data/mul4_sub/mul_uniq100.jsonl
U10K=data/mul4_sub/mul_uniq10000.jsonl

# --- 100-unique regime ---
mix A_naive_mul100  50000  50000  "$U100" all
mix B_naive_mul100 500000 500000  "$U100" all
mix A_exp_mul100    50000  50000  "$U100" 10000  --repeat-if-needed
mix B_exp_mul100   500000 500000  "$U100" 100000 --repeat-if-needed
# --- 10000-unique regime ---
mix A_naive_mul10k  50000  50000  "$U10K" all          # == A_exp_mul10k
mix B_naive_mul10k 500000 500000  "$U10K" all
mix B_exp_mul10k   500000 500000  "$U10K" 100000 --repeat-if-needed
echo "--- MUL fractions ---"
for f in data/pass1_step2/*.manifest.json; do
  $P -c "
import json,sys; d=json.load(open('$f')); c=d['op_counts']; t=d['total_rows']
print(f\"{'$f'.split('/')[-1][:-14]:20s} rows={t:8d}  MUL={c.get('MUL',0):7d} ({100*c.get('MUL',0)/t:5.2f}%)\")"
done
