#!/usr/bin/env bash
# Wait for the 1M-unique / 200k-step positive control to finish, then evaluate it.
set -uo pipefail
cd "$(dirname "$0")/../.."
while pgrep -f "p3p1_mul1M_200k" > /dev/null; do sleep 30; done
echo "training finished:"; grep -h "Best validation" logs/p3p1_mul1M_200k.log
T=data/mul4_pool/mul_test.jsonl
for ck in best final; do
  OUT=results/pass3_p1/mul1M_200k_${ck}.json
  [ -e "$OUT" ] && continue
  CUDA_VISIBLE_DEVICES=0 "${PYTHON:-python3}" -m src.eval --checkpoint runs/p3p1_mul1M_200k/$ck.pt \
    --data-path $T --results-json "$OUT" --print-examples 0 --print-failures 0 > /dev/null 2>&1
done
"${PYTHON:-python3}" - <<'PY'
import json,glob,os
def mid(d):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    return 100*sum(pm[i] for i in (2,3,4,5))/4
for f in sorted(glob.glob('results/pass3_p1/mul1M_200k_*.json')):
    d=json.load(open(f))
    print(f"{os.path.basename(f)[:-5]:26s} step={d['checkpoint_step']:6d} val={d['checkpoint_val_loss']:.3f} "
          f"EXACT={100*d['metrics']['exact_accuracy']:6.2f}%  digit={100*d['operation_metrics']['MUL']['digit_accuracy']:6.2f}%  "
          f"MID={mid(d):5.1f}%  {[round(p['accuracy'],2) for p in d['position_metrics']]}")
PY
