#!/usr/bin/env bash
# Commands run interactively during the experiments, in chronological order,
# extracted from the working log. Paths and module names follow the repository
# layout. Each entry is the command exactly as run, except that files written
# inline (scripts, job lists) are replaced by a pointer to the file, and prose
# notes are omitted. This is a record of what was run, not a script to execute
# top to bottom; the scripts and job files it calls are in analysis/ and
# experiments/.
exit 0

# --- 2026-08-21 04:52 UTC  Time eval on 1000 examples
/usr/bin/time -f "ELAPSED=%e" env CUDA_VISIBLE_DEVICES=0 ./bin/python -m src.eval --checkpoint runs/paper4_exposure_modelA_small_20k/final.pt --data-path data/mul4_fixed1000/mul_test.jsonl --max-examples 1000 --print-examples 0 --print-failures 0 2>&1 | tail -6

# --- 2026-08-21 04:53 UTC  Run Pass 1 Step 1 training
# (wrote experiments/pass1/step1_seed_replication.sh)
chmod +x experiments/pass1/step1_seed_replication.sh
/usr/bin/time -f "\nWALL=%e s" ./experiments/pass1/step1_seed_replication.sh

# --- 2026-08-21 04:54 UTC  Build eval dispatcher and Step 1 job list
# (wrote analysis/run_evals.sh)
chmod +x analysis/run_evals.sh

# Build the Step 1 job list: 3 conditions x 3 seeds x {best,final} on mul4 test.
mkdir -p results/pass1_step1
JOB=experiments/pass1/step1_evals.tsv
: > $JOB
TEST=data/mul4_fixed1000/mul_test.jsonl
for cond_run in \
  "A:123:runs/paper4_exposure_modelA_small_20k" \
  "A:456:runs/paper4_exposure_modelA_seed456" \
  "A:789:runs/paper4_exposure_modelA_seed789" \
  "B:123:runs/paper4_exposure_modelB_small_20k" \
  "B:456:runs/paper4_exposure_modelB_seed456" \
  "B:789:runs/paper4_exposure_modelB_seed789" \
  "MULONLY:123:runs/paper4_mulonly_exposurematched_seed123" \
  "MULONLY:456:runs/p1s1_mulonly_exposurematched_seed456" \
  "MULONLY:789:runs/p1s1_mulonly_exposurematched_seed789" ; do
  IFS=: read -r COND SEED DIR <<< "$cond_run"
  for CK in best final; do
    printf "%s\t%s\t%s\n" "$DIR/$CK.pt" "$TEST" "results/pass1_step1/${COND}_seed${SEED}_${CK}_multest.json" >> $JOB
  done
done
wc -l < $JOB; head -3 $JOB

# --- 2026-08-21 04:59 UTC  Run Pass 1 Step 1 evaluations
/usr/bin/time -f "\nWALL=%e s" ./analysis/run_evals.sh experiments/pass1/step1_evals.tsv "0 1 2 3" 2>&1 | tail -25

# --- 2026-08-21 05:04 UTC  Re-run two suspect evals and compare
mkdir -p results/pass1_step1_rerun; for spec in "0:runs/paper4_exposure_modelA_small_20k/best.pt:A_seed123_best" "1:runs/paper4_exposure_modelB_seed456/final.pt:B_seed456_final"; do IFS=: read -r GPU CK NAME <<< "$spec"; CUDA_VISIBLE_DEVICES=$GPU ./bin/python -m src.eval --checkpoint "$CK" --data-path data/mul4_fixed1000/mul_test.jsonl --results-json "results/pass1_step1_rerun/${NAME}.json" --print-examples 0 --print-failures 0 > /dev/null 2>&1 & done; wait; echo "=== byte-comparison of re-run vs suspect file ==="; for NAME in A_seed123_best B_seed456_final; do A="results/pass1_step1/${NAME}_multest.json"; B="results/pass1_step1_rerun/${NAME}.json"; if diff -q <(./bin/python -m json.tool "$A") <(./bin/python -m json.tool "$B") > /dev/null; then echo "IDENTICAL  $NAME"; else echo "DIFFERS    $NAME"; diff <(./bin/python -m json.tool "$A") <(./bin/python -m json.tool "$B") | head -20; fi; done

# --- 2026-08-21 05:06 UTC  Aggregate Step 1 statistics for final.pt
# (wrote analysis/aggregate_v1.py)
./bin/python -m analysis.aggregate_v1 results/pass1_step1 final

# --- 2026-08-21 05:06 UTC  Aggregate Step 1 statistics for best.pt
./bin/python -m analysis.aggregate_v1 results/pass1_step1 best 2>&1 | head -30

# --- 2026-08-21 05:07 UTC  Write Step 1 notes and generate shared MUL4 pool
./bin/python -m analysis.aggregate_v1 results/pass1_step1 best > /dev/null 2>&1; # (a prose notes file was written here; not included)
echo "notes written"; echo "=== generating shared MUL4 pool for steps 2-4 ==="; /usr/bin/time -f "gen WALL=%e s" ./bin/python -m src.make_sampled_splits --op MUL --digit-width 4 --train-examples 1000000 --val-examples 10000 --test-examples 10000 --seed 4001 --output-dir data/mul4_pool 2>&1 | tail -6; ls -la data/mul4_pool

# --- 2026-08-21 05:08 UTC  Build Step 2 mixture datasets
# (wrote experiments/pass1/step2_build_data.sh)
chmod +x experiments/pass1/step2_build_data.sh; /usr/bin/time -f "\nWALL=%e s" ./experiments/pass1/step2_build_data.sh

# --- 2026-08-21 05:10 UTC  Train Step 2 batch 1 of 3
# (wrote analysis/run_trains.sh)
chmod +x analysis/run_trains.sh

VAL=data/mul4_pool/mul_val.jsonl
COMMON="--seed 123 --batch-size 256 --learning-rate 3e-4 --log-every 500 --eval-every 1000"
JOB=experiments/pass1/step2_trains.tsv; : > $JOB
for n in A_naive_mul100 B_naive_mul100 A_exp_mul100 B_exp_mul100 A_naive_mul10k B_naive_mul10k B_exp_mul10k; do
  printf "runs/p1s2_%s\tdata/pass1_step2/%s.jsonl\t%s\t--max-steps 20000 %s\n" "$n" "$n" "$VAL" "$COMMON" >> $JOB
done
printf "runs/p1s2_MULONLY_mul100\tdata/mul4_sub/mul_uniq100.jsonl\t%s\t--max-steps 1818 %s\n" "$VAL" "$COMMON" >> $JOB
printf "runs/p1s2_MULONLY_mul10k\tdata/mul4_sub/mul_uniq10000.jsonl\t%s\t--max-steps 1818 %s\n" "$VAL" "$COMMON" >> $JOB
wc -l < $JOB
/usr/bin/time -f "\nWALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 4 logs/pass1_step2

# --- 2026-08-21 05:12 UTC  Train Step 2 batch 2 and summarize
/usr/bin/time -f "\nWALL=%e s" ./analysis/run_trains.sh experiments/pass1/step2_trains.tsv "0 1 2 3" 5 9 logs/pass1_step2; echo "=== all step2 runs ==="; for d in runs/p1s2_*; do printf "%-38s %s | %s\n" "$(basename $d)" "$(ls $d | tr '\n' ' ')" "$(grep -h 'Best validation' logs/pass1_step2/$(basename $d).log 2>/dev/null)"; done

# --- 2026-08-21 05:15 UTC  Evaluate all Step 2 runs
mkdir -p results/pass1_step2; JOB=experiments/pass1/step2_evals.tsv; : > $JOB; POOLTEST=data/mul4_pool/mul_test.jsonl
for d in runs/p1s2_*; do n=$(basename $d | sed 's/^p1s2_//'); for ck in best final; do printf "%s\t%s\t%s\n" "$d/$ck.pt" "$POOLTEST" "results/pass1_step2/${n}_${ck}_pooltest.json" >> $JOB; done; done
# the pre-existing naive 1000-unique arm, on its own matched test set
for spec in "A:runs/paper4_modelA_small_20k" "B:runs/paper4_modelB_small_20k"; do IFS=: read -r c dd <<< "$spec"; for ck in best final; do printf "%s\t%s\t%s\n" "$dd/$ck.pt" "data/mul4_fixed1000/mul_test.jsonl" "results/pass1_step2/${c}_naive_mul1000_${ck}_fixedtest.json" >> $JOB; done; done
wc -l < $JOB; /usr/bin/time -f "\nWALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -4

# --- 2026-08-21 05:21 UTC  Report Step 2 results
# (wrote analysis/report_v1.py)
./bin/python -m analysis.report_v1 results/pass1_step2

# --- 2026-08-21 05:22 UTC  Write Step 2 notes and build Step 3 scaling ladder
# (a prose notes file was written here; not included)
echo notes-ok
# --- Step 3 data: MUL-only scaling ladder on a fixed held-out test set ---
POOL=data/mul4_pool/mul_train.jsonl
for N in 1000 100000 500000; do
  OUT=data/mul4_sub/mul_uniq${N}.jsonl
  [ -e "$OUT" ] || ./bin/python -m src.make_mixed_dataset --source "$POOL" $N --output "$OUT" --manifest "${OUT%.jsonl}.manifest.json" --seed 4002 > /dev/null
done
ls -la data/mul4_sub/*.jsonl | awk '{print $5, $9}'

# --- 2026-08-21 05:23 UTC  Train Step 3 positive control batch 1
VAL=data/mul4_pool/mul_val.jsonl; COMMON="--seed 123 --batch-size 256 --learning-rate 3e-4 --log-every 1000 --eval-every 1000"; JOB=experiments/pass1/step3_trains.tsv; : > $JOB
for N in 100 1000 10000 100000 500000; do printf "runs/p1s3_mulonly_uniq%s_20k\tdata/mul4_sub/mul_uniq%s.jsonl\t%s\t--max-steps 20000 %s\n" "$N" "$N" "$VAL" "$COMMON" >> $JOB; done
printf "runs/p1s3_mulonly_uniq1000000_20k\t%s\t%s\t--max-steps 20000 %s\n" "data/mul4_pool/mul_train.jsonl" "$VAL" "$COMMON" >> $JOB
printf "runs/p1s3_mulonly_uniq1000000_60k\t%s\t%s\t--max-steps 60000 %s\n" "data/mul4_pool/mul_train.jsonl" "$VAL" "$COMMON" >> $JOB
cat $JOB | cut -f1 | sed 's/^/  /'; echo "--- batch 1 ---"; /usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 4 logs/pass1_step3

# --- 2026-08-21 05:25 UTC  Train Step 3 batch 2
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh experiments/pass1/step3_trains.tsv "0 1 2" 5 7 logs/pass1_step3; echo; echo "=== best val loss by unique-MUL count ==="; for f in logs/pass1_step3/*.log; do printf "%-42s %s\n" "$(basename $f .log)" "$(grep -h 'Best validation' $f)"; done

# --- 2026-08-21 05:32 UTC  Evaluate Step 3 positive control
mkdir -p results/pass1_step3; JOB=experiments/pass1/step3_evals.tsv; : > $JOB; T=data/mul4_pool/mul_test.jsonl
for d in runs/p1s3_*; do n=$(basename $d | sed 's/^p1s3_//'); for ck in best final; do printf "%s\t%s\t%s\n" "$d/$ck.pt" "$T" "results/pass1_step3/${n}_${ck}.json" >> $JOB; done; done
/usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -3; echo; ./bin/python -m analysis.report_v1 results/pass1_step3

# --- 2026-08-21 05:38 UTC  Write Step 3 notes and build Step 4 grid data
# (a prose notes file was written here; not included)
echo "notes-ok"
# ---- Step 4 grid: ADD/SUB scale x unique-MUL, MUL presentations held constant ----
P=./bin/python; ADD=data/add4_sampled/add_train.jsonl; SUB=data/sub4_sampled/sub_train.jsonl
mkdir -p data/pass1_step4
mk () { # mk <name> <add_n> <sub_n> <uniqfile> <mul_rows>
  local OUT=data/pass1_step4/$1.jsonl; [ -e "$OUT" ] && { echo "skip $1"; return; }
  $P -m src.make_mixed_dataset --source "$ADD" $2 --source "$SUB" $3 --source "$4" $5 \
     --output "$OUT" --manifest "data/pass1_step4/$1.manifest.json" \
     --shuffle --seed 3001 --repeat-if-needed > /dev/null
  echo "built $1 -> $(wc -l < $OUT) rows"
}
U=data/mul4_sub
mk S10k_N1000     5000   5000  $U/mul_uniq1000.jsonl    1000
mk S100k_N1000   50000  50000  $U/mul_uniq1000.jsonl   10000
mk S1M_N1000    500000 500000  $U/mul_uniq1000.jsonl  100000
mk S1M_N100000  500000 500000  $U/mul_uniq100000.jsonl 100000
for f in data/pass1_step4/*.manifest.json; do $P -c "
import json;d=json.load(open('$f'));c=d['op_counts'];t=d['total_rows']
print(f\"  {'$f'.split('/')[-1][:-14]:16s} rows={t:8d} MUL={c['MUL']:7d} ({100*c['MUL']/t:5.2f}%)\")"; done

# --- 2026-08-21 05:38 UTC  Train Step 4 scaling grid
VAL=data/mul4_pool/mul_val.jsonl; C="--seed 123 --batch-size 256 --learning-rate 3e-4 --log-every 1000 --eval-every 1000"; JOB=experiments/pass1/step4_trains.tsv; : > $JOB
for n in S10k_N1000 S100k_N1000 S1M_N1000 S1M_N100000; do printf "runs/p1s4_%s\tdata/pass1_step4/%s.jsonl\t%s\t--max-steps 20000 %s\n" "$n" "$n" "$VAL" "$C" >> $JOB; done
printf "runs/p1s4_S0_N1000\tdata/mul4_sub/mul_uniq1000.jsonl\t%s\t--max-steps 1818 %s\n" "$VAL" "$C" >> $JOB
printf "runs/p1s4_S0_N100000\tdata/mul4_sub/mul_uniq100000.jsonl\t%s\t--max-steps 1818 %s\n" "$VAL" "$C" >> $JOB
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 6 logs/pass1_step4

# --- 2026-08-21 05:41 UTC  Evaluate Step 4 scaling grid
mkdir -p results/pass1_step4; JOB=experiments/pass1/step4_evals.tsv; : > $JOB; T=data/mul4_pool/mul_test.jsonl
for d in runs/p1s4_*; do n=$(basename $d | sed 's/^p1s4_//'); printf "%s\t%s\t%s\n" "$d/best.pt" "$T" "results/pass1_step4/${n}_best.json" >> $JOB; done
/usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2; echo; ./bin/python -m analysis.report_v1 results/pass1_step4

# --- 2026-08-21 05:44 UTC  Write Step 4 notes and generate stratified probe sets
# (a prose notes file was written here; not included)
# (wrote analysis/make_probe_sets_v1.py)
./bin/python -m analysis.make_probe_sets_v1

# --- 2026-08-21 05:44 UTC  Write and run probe set generator v2
# (created analysis/make_probe_sets_v2.py from its v1 with sed)
grep -n "write_jsonl(ex\|^from pathlib\|^v2:" analysis/make_probe_sets_v2.py; echo "---"; ./bin/python -m analysis.make_probe_sets_v2

# --- 2026-08-21 05:45 UTC  Generate length sets and run Step 5 probe evaluations
# (wrote analysis/make_length_sets_v1.py)
./bin/python -m analysis.make_length_sets_v1
mkdir -p results/pass1_step5; JOB=experiments/pass1/step5_evals.tsv; : > $JOB
for spec in "REF100k:runs/p1s3_mulonly_uniq100000_20k/best.pt" "REF1M60k:runs/p1s3_mulonly_uniq1000000_60k/best.pt" "ARM_A:runs/paper4_exposure_modelA_small_20k/final.pt"; do
  IFS=: read -r TAG CK <<< "$spec"
  for f in data/probe_v1/*.jsonl; do n=$(basename $f .jsonl); printf "%s\t%s\t%s\n" "$CK" "$f" "results/pass1_step5/${TAG}__${n}.json" >> $JOB; done
done
wc -l < $JOB; /usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -3

# --- 2026-08-21 05:49 UTC  Write Step 5 notes and train Step 6 capacity grid
# (a prose notes file was written here; not included)
echo notes-ok
VAL=data/mul4_pool/mul_val.jsonl; TR=data/mul4_sub/mul_uniq100000.jsonl
C="--seed 123 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 2000 --eval-every 1000"
JOB=experiments/pass1/step6_trains.tsv; : > $JOB
for spec in "L4_d128:--n-layers 4 --d-model 128 --d-mlp 512" "L8_d128:--n-layers 8 --d-model 128 --d-mlp 512" "L2_d256:--n-layers 2 --d-model 256 --d-mlp 1024" "L4_d256:--n-layers 4 --d-model 256 --d-mlp 1024"; do
  IFS=: read -r N A <<< "$spec"; printf "runs/p1s6_mul100k_%s\t%s\t%s\t%s %s\n" "$N" "$TR" "$VAL" "$C" "$A" >> $JOB
done
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 4 logs/pass1_step6; grep -h "Best validation" logs/pass1_step6/*.log | paste -d' ' <(ls logs/pass1_step6/ | sed 's/.log//') -

# --- 2026-08-21 05:53 UTC  Evaluate Step 6 capacity grid
mkdir -p results/pass1_step6; JOB=experiments/pass1/step6_evals.tsv; : > $JOB; T=data/mul4_pool/mul_test.jsonl
printf "runs/p1s3_mulonly_uniq100000_20k/best.pt\t%s\tresults/pass1_step6/L2_d128_best.json\n" "$T" >> $JOB
for d in runs/p1s6_*; do n=$(basename $d | sed 's/^p1s6_mul100k_//'); printf "%s\t%s\t%s\n" "$d/best.pt" "$T" "results/pass1_step6/${n}_best.json" >> $JOB; done
./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2; echo; ./bin/python - <<'PY'
import json,glob,os,torch
def mid(d):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    return 100*sum(pm[i] for i in (2,3,4,5))/4
print(f"{'config':12s} {'params':>10s} {'val':>7s} {'exact%':>7s} {'digit%':>7s} {'MID%':>7s}  per-position")
print("-"*104)
rows=[]
for f in sorted(glob.glob('results/pass1_step6/*.json')):
    d=json.load(open(f)); c=d['model_config']
    ck=torch.load(d['checkpoint'],weights_only=False)
    n=sum(v.numel() for v in ck['model_state'].values()) if 'model_state' in ck else sum(v.numel() for k,v in ck.items() if hasattr(v,'numel'))
    rows.append((os.path.basename(f)[:-10], c['n_layers'], c['d_model'], n, d['checkpoint_val_loss'],
                 100*d['metrics']['exact_accuracy'], 100*d['operation_metrics']['MUL']['digit_accuracy'], mid(d),
                 [round(p['accuracy'],2) for p in d['position_metrics']]))
for r in sorted(rows, key=lambda x:(x[1],x[2])):
    print(f"{r[0]:12s} {r[3]:10,d} {r[4]:7.3f} {r[5]:7.2f} {r[6]:7.2f} {r[7]:7.1f}  {r[8]}")
PY

# --- 2026-08-21 05:58 UTC  Run mechanistic analysis on the best model
# (wrote analysis/interp_v1.py)
CUDA_VISIBLE_DEVICES=0 ./bin/python -m analysis.interp_v1 runs/p1s3_mulonly_uniq100000_20k/best.pt data/mul4_pool/mul_test.jsonl REF100k 2000

# --- 2026-08-21 05:59 UTC  Run mechanistic analysis on A and B arms
for spec in "0:ARM_A:runs/paper4_exposure_modelA_small_20k/final.pt" "1:ARM_B:runs/paper4_exposure_modelB_small_20k/final.pt"; do IFS=: read -r G T C <<< "$spec"; CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v1 "$C" data/mul4_fixed1000/mul_test.jsonl "$T" 2000 > logs/interp_$T.log 2>&1 & done; wait; for T in ARM_A ARM_B; do echo "############ $T"; sed -n '2,20p' logs/interp_$T.log; done

# --- 2026-08-21 06:00 UTC  Pass 2 Step 0 - ADD/SUB manipulation check
mkdir -p results/pass2_step0 experiments/pass2; JOB=experiments/pass2/step0_addsub_evals.tsv; : > $JOB
ADD=data/add4_sampled/add_test.jsonl; SUBT=data/sub4_sampled/sub_test.jsonl
for spec in "A123:runs/paper4_exposure_modelA_small_20k" "A456:runs/paper4_exposure_modelA_seed456" "A789:runs/paper4_exposure_modelA_seed789" \
            "B123:runs/paper4_exposure_modelB_small_20k" "B456:runs/paper4_exposure_modelB_seed456" "B789:runs/paper4_exposure_modelB_seed789"; do
  IFS=: read -r T D <<< "$spec"
  printf "%s\t%s\t%s\n" "$D/final.pt" "$ADD"  "results/pass2_step0/${T}_final_addtest.json" >> $JOB
  printf "%s\t%s\t%s\n" "$D/final.pt" "$SUBT" "results/pass2_step0/${T}_final_subtest.json" >> $JOB
done
# best.pt for seed 123, and the MUL-only reference (should be near zero on ADD/SUB)
for spec in "A123:runs/paper4_exposure_modelA_small_20k" "B123:runs/paper4_exposure_modelB_small_20k"; do IFS=: read -r T D <<< "$spec"
  printf "%s\t%s\t%s\n" "$D/best.pt" "$ADD"  "results/pass2_step0/${T}_best_addtest.json" >> $JOB
  printf "%s\t%s\t%s\n" "$D/best.pt" "$SUBT" "results/pass2_step0/${T}_best_subtest.json" >> $JOB; done
printf "runs/p1s3_mulonly_uniq100000_20k/best.pt\t%s\tresults/pass2_step0/REF100k_best_addtest.json\n" "$ADD" >> $JOB
wc -l < $JOB; /usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2

# --- 2026-08-21 06:05 UTC  Write curriculum trainer and run stage 1
# (wrote analysis/train_curriculum_v1.py)
# ADD+SUB-only corpus (no MUL at all)
[ -e data/pass2/addsub_only_100k.jsonl ] || { mkdir -p data/pass2; ./bin/python -m src.make_mixed_dataset --source data/add4_sampled/add_train.jsonl 50000 --source data/sub4_sampled/sub_train.jsonl 50000 --output data/pass2/addsub_only_100k.jsonl --manifest data/pass2/addsub_only_100k.manifest.json --shuffle --seed 3001 > /dev/null; }
[ -e data/pass2/addsub_val.jsonl ] || ./bin/python -m src.make_mixed_dataset --source data/add4_sampled/add_val.jsonl 2000 --source data/sub4_sampled/sub_val.jsonl 2000 --output data/pass2/addsub_val.jsonl --manifest data/pass2/addsub_val.manifest.json --shuffle --seed 3001 > /dev/null
wc -l data/pass2/*.jsonl
# Stage 1 of the curriculum: ADD/SUB to competence, no MUL ever seen
CUDA_VISIBLE_DEVICES=0 ./bin/python -m src.train --train-path data/pass2/addsub_only_100k.jsonl --val-path data/pass2/addsub_val.jsonl --output-dir runs/p2_stage1_addsub_only --seed 123 --max-steps 20000 --batch-size 256 --learning-rate 3e-4 --log-every 2000 --eval-every 1000 2>&1 | tail -3

# --- 2026-08-21 06:07 UTC  Run curriculum arms and scratch controls
TR=data/mul4_sub/mul_uniq100000.jsonl; VAL=data/mul4_pool/mul_val.jsonl
C="--seed 123 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000"
CUDA_VISIBLE_DEVICES=0 ./bin/python -m analysis.train_curriculum_v1 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_addsub_mul100k --init-from runs/p2_stage1_addsub_only/final.pt $C > logs/p2_curr_addsub.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 ./bin/python -m analysis.train_curriculum_v1 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_armA_mul100k --init-from runs/paper4_exposure_modelA_small_20k/final.pt $C > logs/p2_curr_armA.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 ./bin/python -m analysis.train_curriculum_v1 --train-path $TR --val-path $VAL --output-dir runs/p2_scratch_mul100k_s456 --seed 456 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_scratch456.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 ./bin/python -m analysis.train_curriculum_v1 --train-path $TR --val-path $VAL --output-dir runs/p2_scratch_mul100k_s789 --seed 789 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_scratch789.log 2>&1 &
wait; for f in logs/p2_curr_addsub.log logs/p2_curr_armA.log logs/p2_scratch456.log logs/p2_scratch789.log; do echo "--- $f"; head -2 $f | tail -1; tail -1 $f; done

# --- 2026-08-21 06:08 UTC  Run curriculum arms with fixed trainer
# (created analysis/train_curriculum_v2.py from its v1 with sed)
grep -n "evaluate_loss(model" analysis/train_curriculum_v2.py
TR=data/mul4_sub/mul_uniq100000.jsonl; VAL=data/mul4_pool/mul_val.jsonl
C="--batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000"
CUDA_VISIBLE_DEVICES=0 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_addsub_mul100k --init-from runs/p2_stage1_addsub_only/final.pt --seed 123 $C > logs/p2_curr_addsub_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_armA_mul100k --init-from runs/paper4_exposure_modelA_small_20k/final.pt --seed 123 $C > logs/p2_curr_armA_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_scratch_mul100k_s456 --seed 456 $C > logs/p2_scratch456_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_scratch_mul100k_s789 --seed 789 $C > logs/p2_scratch789_v2.log 2>&1 &
wait; for f in logs/p2_*_v2.log; do printf "%-38s %s\n" "$(basename $f)" "$(tail -1 $f)"; done

# --- 2026-08-21 06:11 UTC  Verify trainer equivalence and add seeds
TR=data/mul4_sub/mul_uniq100000.jsonl; VAL=data/mul4_pool/mul_val.jsonl
# equivalence check: my trainer, from scratch, seed 123 -- must reproduce src/train.py's 0.5076
CUDA_VISIBLE_DEVICES=0 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_equivcheck_scratch_s123 --seed 123 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_equivcheck.log 2>&1 &
# extra scratch seeds to characterise the variance
CUDA_VISIBLE_DEVICES=1 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_scratch_mul100k_s101 --seed 101 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_scratch101.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_addsub_s456 --init-from runs/p2_stage1_addsub_only/final.pt --seed 456 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_curr_addsub456.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 ./bin/python -m analysis.train_curriculum_v2 --train-path $TR --val-path $VAL --output-dir runs/p2_curr_from_addsub_s789 --init-from runs/p2_stage1_addsub_only/final.pt --seed 789 --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000 > logs/p2_curr_addsub789.log 2>&1 &
wait; echo "REF100k (src/train.py, seed 123)      best val = 0.5076"; for f in logs/p2_equivcheck.log logs/p2_scratch101.log logs/p2_curr_addsub456.log logs/p2_curr_addsub789.log; do printf "%-38s %s\n" "$(basename $f)" "$(tail -1 $f)"; done

# --- 2026-08-21 06:14 UTC  Evaluate curriculum arms and run null-model battery
mkdir -p results/pass2_curriculum; JOB=experiments/pass2/curr_evals.tsv; : > $JOB; T=data/mul4_pool/mul_test.jsonl
for d in runs/p2_curr_* runs/p2_scratch_* runs/p2_equivcheck_*; do n=$(basename $d | sed 's/^p2_//'); printf "%s\t%s\t%s\n" "$d/best.pt" "$T" "results/pass2_curriculum/${n}.json" >> $JOB; done
./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2
# (wrote analysis/nullmodels_v1.py)
echo; ./bin/python -m analysis.nullmodels_v1 data/mul4_pool/mul_test.jsonl

# --- 2026-08-21 06:16 UTC  Evaluate the orphaned width-2 checkpoints
mkdir -p results/pass2_width2; JOB=experiments/pass2/w2_evals.tsv; : > $JOB
MT=data/mul2_disjoint/mul_test.jsonl; AT=data/add2_disjoint/add_test.jsonl; ST=data/sub2_disjoint/sub_test.jsonl
for d in runs/addsub_plus_mul100_5k runs/addsub_plus_mul1000_10k runs/addsub_plus_mul100_repeat120_5k runs/mul2_only100_5k runs/mul2_only1000_10k runs/mul2_disjoint_20k runs/addsub2_disjoint_5k; do
  n=$(basename $d); for ck in best final; do [ -e "$d/$ck.pt" ] || continue
    printf "%s\t%s\t%s\n" "$d/$ck.pt" "$MT" "results/pass2_width2/${n}_${ck}_multest.json" >> $JOB
    [ "$ck" = "final" ] && printf "%s\t%s\t%s\n" "$d/$ck.pt" "$AT" "results/pass2_width2/${n}_${ck}_addtest.json" >> $JOB
  done; done
wc -l < $JOB; ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2; echo
./bin/python - <<'PY'
import json,glob,os
def midw(d,w=2):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    ii=[pm[i] for i in (1,2) if i in pm]
    return 100*sum(ii)/len(ii) if ii else float('nan')
print(f"{'width-2 run / testset':52s} {'op':4s} {'n':>5s} {'exact%':>8s} {'digit%':>8s} {'MID%':>7s}")
print("-"*96)
for f in sorted(glob.glob('results/pass2_width2/*.json')):
    d=json.load(open(f)); om=d['operation_metrics']; op=list(om)[0]
    print(f"{os.path.basename(f)[:-5]:52s} {op:4s} {d['evaluated_examples']:5d} "
          f"{100*d['metrics']['exact_accuracy']:8.2f} {100*om[op]['digit_accuracy']:8.2f} {midw(d):7.2f}")
PY

# --- 2026-08-21 06:21 UTC  Write comparison note, index, and verify integrity
# (a prose notes file was written here; not included)
# (a prose notes file was written here; not included)
echo "=== integrity check: anything outside  modified today? ==="
find src tests data runs results logs pyproject.toml -newermt "2026-08-21T00:00:00" -type f 2>/dev/null | grep -v __pycache__ | head
echo "(empty above = untouched)"
echo; echo "=== footprint ==="; du -sh .; echo "runs: $(ls runs | wc -l)  results: $(find results -name '*.json' | wc -l)  notes: $(ls notes | wc -l)  modules: $(ls analysis | wc -l)"

# --- 2026-08-21 14:39 UTC  Launch extended positive control runs
cat > experiments/pass3/p1_positive_control_long.sh 2>/dev/null || mkdir -p experiments/pass3; # (wrote experiments/pass3/p1_positive_control_long.sh)
chmod +x experiments/pass3/p1_positive_control_long.sh
nohup ./experiments/pass3/p1_positive_control_long.sh > logs/p3p1_driver.log 2>&1 &
echo "launched pid $! — P1 long runs on all 4 GPUs"; sleep 20; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

# --- 2026-08-21 14:40 UTC  Generate product-disjoint 2-digit splits
# (wrote analysis/make_clean_splits_v1.py)
./bin/python -m analysis.make_clean_splits_v1 data/mul2_clean 5001

# --- 2026-08-21 14:41 UTC  Build clean mixtures and check P1 progress
mkdir -p data/pass3; P=./bin/python
CT=data/mul2_clean/mul_train.jsonl; AS=data/addsub2_disjoint/addsub_train.jsonl
for N in 100 1000; do
  O=data/pass3/mul${N}_clean.jsonl
  [ -e "$O" ] || $P -m src.make_mixed_dataset --source $CT $N --output $O --manifest ${O%.jsonl}.manifest.json --seed 5002 > /dev/null
  O2=data/pass3/addsub_plus_mul${N}_clean.jsonl
  [ -e "$O2" ] || $P -m src.make_mixed_dataset --source $AS all --source $O all --output $O2 --manifest ${O2%.jsonl}.manifest.json --shuffle --seed 5002 > /dev/null
done
for f in data/pass3/*.manifest.json; do $P -c "
import json;d=json.load(open('$f'));c=d['op_counts']
print(f\"  {'$f'.split('/')[-1][:-14]:28s} rows={d['total_rows']:6d} {dict(c)}\")"; done
echo; echo "=== P1 progress ==="; for f in logs/p3p1_*.log; do printf "%-30s %s\n" "$(basename $f .log)" "$(tail -1 $f)"; done

# --- 2026-08-21 14:41 UTC  Train P3 MUL100 arms across 5 seeds
V=data/mul2_clean/mul_val.jsonl; JOB=experiments/pass3/p3p4_trains.tsv; : > $JOB
for S in 123 456 789 101 202; do
  printf "runs/p3p3_addsub_mul100_s%s\tdata/pass3/addsub_plus_mul100_clean.jsonl\t%s\t--seed %s --max-steps 5000 --batch-size 256 --learning-rate 3e-4 --log-every 2500 --eval-every 250\n" $S "$V" $S >> $JOB
  printf "runs/p3p3_mul100only_s%s\tdata/pass3/mul100_clean.jsonl\t%s\t--seed %s --max-steps 5000 --batch-size 256 --learning-rate 3e-4 --log-every 2500 --eval-every 250\n" $S "$V" $S >> $JOB
done
for S in 123 456 789 101 202; do
  printf "runs/p3p4_addsub_mul1000_s%s\tdata/pass3/addsub_plus_mul1000_clean.jsonl\t%s\t--seed %s --max-steps 10000 --batch-size 256 --learning-rate 3e-4 --log-every 5000 --eval-every 500\n" $S "$V" $S >> $JOB
  printf "runs/p3p4_mul1000only_s%s\tdata/pass3/mul1000_clean.jsonl\t%s\t--seed %s --max-steps 10000 --batch-size 256 --learning-rate 3e-4 --log-every 5000 --eval-every 500\n" $S "$V" $S >> $JOB
done
wc -l < $JOB; /usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 10 logs/pass3 2>&1 | tail -4

# --- 2026-08-21 14:42 UTC  Train P4 MUL1000 arms and check P1
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh experiments/pass3/p3p4_trains.tsv "0 1 2 3" 11 20 logs/pass3 2>&1 | tail -3; echo; echo "runs created: $(ls -d runs/p3p3_* runs/p3p4_* 2>/dev/null | wc -l)/20"; echo; echo "=== P1 long runs still going? ==="; ps -eo pid,etimes,cmd | grep "src.train" | grep -v grep | sed 's/\(.\{110\}\).*/\1/' | head

# --- 2026-08-21 14:44 UTC  Evaluate P3 and P4 arms
mkdir -p results/pass3; JOB=experiments/pass3/p3p4_evals.tsv; : > $JOB; T=data/mul2_clean/mul_test.jsonl
for d in runs/p3p3_* runs/p3p4_*; do n=$(basename $d); for ck in best final; do printf "%s\t%s\t%s\n" "$d/$ck.pt" "$T" "results/pass3/${n}_${ck}.json" >> $JOB; done; done
wc -l < $JOB; /usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2

# --- 2026-08-21 14:45 UTC  Compute seed-paired transfer statistics
# (wrote analysis/transfer_stats_v1.py)
./bin/python -m analysis.transfer_stats_v1 results/pass3 p3p3_addsub_mul100 p3p3_mul100only final
./bin/python -m analysis.transfer_stats_v1 results/pass3 p3p4_addsub_mul1000 p3p4_mul1000only final

# --- 2026-08-21 14:45 UTC  Check P1 progress and best.pt stats
echo "=== P1 status ==="; for f in logs/p3p1_*.log; do printf "%-28s %s\n" "$(basename $f .log)" "$(grep -c 'val_loss' $f 2>/dev/null) evals | $(tail -1 $f 2>/dev/null | cut -c1-60)"; done
echo; ./bin/python -m analysis.transfer_stats_v1 results/pass3 p3p3_addsub_mul100 p3p3_mul100only best 2>&1 | tail -12

# --- 2026-08-21 14:46 UTC  Run width-2 ablation attribution on the mixed model for MUL
# (wrote analysis/interp_v2.py)
S=123
# same model, two tasks: does MUL leading-digit reuse the ADD leading-digit components?
CUDA_VISIBLE_DEVICES=0 ./bin/python -m analysis.interp_v2 runs/p3p3_addsub_mul100_s$S/final.pt data/mul2_clean/mul_test.jsonl mixed_s${S}_MUL 2 4 1000 2>&1 | tail -14

# --- 2026-08-21 14:46 UTC  Run attribution for ADD, SUB, and the MUL-only control
S=123
CUDA_VISIBLE_DEVICES=1 ./bin/python -m analysis.interp_v2 runs/p3p3_addsub_mul100_s$S/final.pt data/add2_disjoint/add_test.jsonl mixed_s${S}_ADD 2 3 1000 > logs/interp_mixed_add.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 ./bin/python -m analysis.interp_v2 runs/p3p3_addsub_mul100_s$S/final.pt data/sub2_disjoint/sub_test.jsonl mixed_s${S}_SUB 2 2 1000 > logs/interp_mixed_sub.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 ./bin/python -m analysis.interp_v2 runs/p3p3_mul100only_s$S/final.pt data/mul2_clean/mul_test.jsonl mulonly_s${S}_MUL 2 4 1000 > logs/interp_mulonly.log 2>&1 &
wait; for f in logs/interp_mixed_add.log logs/interp_mixed_sub.log logs/interp_mulonly.log; do echo "#### $f"; sed -n '2,15p' $f; done

# --- 2026-08-21 14:47 UTC  Run attribution across all 5 seeds
i=0
for S in 456 789 101 202; do
  G=$((i % 4)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v2 runs/p3p3_addsub_mul100_s$S/final.pt data/mul2_clean/mul_test.jsonl mixed_s${S}_MUL 2 4 1000 > /dev/null 2>&1 &
done; wait
i=0
for S in 456 789 101 202; do
  G=$((i % 4)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v2 runs/p3p3_mul100only_s$S/final.pt data/mul2_clean/mul_test.jsonl mulonly_s${S}_MUL 2 4 1000 > /dev/null 2>&1 &
  CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v2 runs/p3p3_addsub_mul100_s$S/final.pt data/add2_disjoint/add_test.jsonl mixed_s${S}_ADD 2 3 1000 > /dev/null 2>&1 &
done; wait
ls results/pass3_interp/ | wc -l; echo "--- files ---"; ls results/pass3_interp/

# --- 2026-08-21 14:47 UTC  Analyze causal reuse of leading-digit components
# (wrote analysis/reuse_analysis_v1.py)
./bin/python -m analysis.reuse_analysis_v1

# --- 2026-08-21 14:47 UTC  Run P7 model-size robustness check
echo "=== P1 status ==="; ls runs/p3p1_* 2>/dev/null | head; ps -eo etimes,cmd | grep -c "[s]rc.train"; echo "train procs running (incl P7 below)"
V=data/mul2_clean/mul_val.jsonl; JOB=experiments/pass3/p7_trains.tsv; : > $JOB
for S in 123 456 789; do
 printf "runs/p3p7_addsub_mul100_L4d256_s%s\tdata/pass3/addsub_plus_mul100_clean.jsonl\t%s\t--seed %s --max-steps 5000 --batch-size 256 --learning-rate 3e-4 --n-layers 4 --d-model 256 --d-mlp 1024 --log-every 2500 --eval-every 250\n" $S "$V" $S >> $JOB
 printf "runs/p3p7_mul100only_L4d256_s%s\tdata/pass3/mul100_clean.jsonl\t%s\t--seed %s --max-steps 5000 --batch-size 256 --learning-rate 3e-4 --n-layers 4 --d-model 256 --d-mlp 1024 --log-every 2500 --eval-every 250\n" $S "$V" $S >> $JOB
done
./analysis/run_trains.sh $JOB "0 1 2 3" 1 6 logs/pass3 2>&1 | tail -2
JOB2=experiments/pass3/p7_evals.tsv; : > $JOB2; T=data/mul2_clean/mul_test.jsonl
for d in runs/p3p7_*; do printf "%s\t%s\tresults/pass3/%s_final.json\n" "$d/final.pt" "$T" "$(basename $d)" >> $JOB2; done
./analysis/run_evals.sh $JOB2 "0 1 2 3" 2>&1 | tail -2
./bin/python -m analysis.transfer_stats_v1 results/pass3 p3p7_addsub_mul100_L4d256 p3p7_mul100only_L4d256 final 2>&1 | tail -11

# --- 2026-08-21 14:49 UTC  Evaluate P1 extended positive control runs
mkdir -p results/pass3_p1; JOB=experiments/pass3/p1_evals.tsv; : > $JOB; T=data/mul4_pool/mul_test.jsonl
for d in runs/p3p1_mul100k_60k_s*; do printf "%s\t%s\tresults/pass3_p1/%s_best.json\n" "$d/best.pt" "$T" "$(basename $d)" >> $JOB; done
[ -e runs/p3p1_mul1M_200k/best.pt ] && printf "runs/p3p1_mul1M_200k/best.pt\t%s\tresults/pass3_p1/mul1M_200k_partial.json\n" "$T" >> $JOB
./analysis/run_evals.sh $JOB "1 2 3" 2>&1 | tail -2; echo
./bin/python - <<'PY'
import json,glob,os,statistics as st
def mid(d):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    return 100*sum(pm[i] for i in (2,3,4,5))/4
print(f"{'run':38s} {'step':>7s} {'val':>7s} {'EXACT%':>8s} {'digit%':>8s} {'MID%':>7s}  per-position")
print("-"*112)
rows=[]
for f in sorted(glob.glob('results/pass3_p1/*.json'))+['results/pass1_step3/mulonly_uniq100000_20k_best.json','results/pass1_step3/mulonly_uniq1000000_60k_best.json']:
    d=json.load(open(f))
    rows.append((os.path.basename(f)[:-5],d['checkpoint_step'],d['checkpoint_val_loss'],
      100*d['metrics']['exact_accuracy'],100*d['operation_metrics']['MUL']['digit_accuracy'],mid(d),
      [round(p['accuracy'],2) for p in d['position_metrics']]))
for r in rows: print(f"{r[0]:38s} {r[1]:7d} {r[2]:7.3f} {r[3]:8.2f} {r[4]:8.2f} {r[5]:7.1f}  {r[6]}")
v=[r[5] for r in rows if '60k_s' in r[0]]; e=[r[3] for r in rows if '60k_s' in r[0]]
if len(v)>1: print(f"\n100k unique @60k steps, {len(v)} seeds: MID mean={st.mean(v):.1f} sd={st.stdev(v):.1f} | EXACT mean={st.mean(e):.2f} sd={st.stdev(e):.2f}")
PY
echo; echo "1M@200k still training:"; ps -eo etimes,cmd | grep "[m]ul4_pool" | head -1

# --- 2026-08-21 14:54 UTC  Wait for the 200k run and evaluate it
# (wrote experiments/pass3/p1_finalize.sh)
chmod +x experiments/pass3/p1_finalize.sh; ./experiments/pass3/p1_finalize.sh

# --- 2026-08-21 15:54 UTC  Evaluate the converged 200k control
T=data/mul4_pool/mul_test.jsonl
for ck in best final; do O=results/pass3_p1/mul1M_200k_${ck}.json; [ -e "$O" ] && continue; CUDA_VISIBLE_DEVICES=$([ $ck = best ] && echo 0 || echo 1) ./bin/python -m src.eval --checkpoint runs/p3p1_mul1M_200k/$ck.pt --data-path $T --results-json "$O" --print-examples 0 --print-failures 0 > /dev/null 2>&1 & done; wait
./bin/python - <<'PY'
import json,glob,os
def mid(d):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    return 100*sum(pm[i] for i in (2,3,4,5))/4
print(f"{'run':30s} {'step':>7s} {'val':>7s} {'EXACT%':>8s} {'digit%':>8s} {'MID%':>6s}  per-position")
for f in ['results/pass1_step3/mulonly_uniq100000_20k_best.json']+sorted(glob.glob('results/pass3_p1/mul1M_200k_*.json')):
    d=json.load(open(f))
    print(f"{os.path.basename(f)[:-5][:30]:30s} {d['checkpoint_step']:7d} {d['checkpoint_val_loss']:7.3f} "
          f"{100*d['metrics']['exact_accuracy']:8.2f} {100*d['operation_metrics']['MUL']['digit_accuracy']:8.2f} {mid(d):6.1f}  "
          f"{[round(p['accuracy'],2) for p in d['position_metrics']]}")
PY

# --- 2026-08-21 17:04 UTC  Build Run 1 data and train Run 3
P=./bin/python; mkdir -p data/pass4 experiments/pass4
M100=data/pass3/mul100_clean.jsonl
# Matched-size 3-way: 4000 unique ADD-only vs 4000 unique SUB-only vs 2000+2000 mixed.
# Same row count, same MUL fraction, no repetition anywhere -> the only thing that differs is WHICH operation.
mk(){ local O=data/pass4/$1.jsonl; [ -e "$O" ] && { echo "skip $1"; return; }
  shift; $P -m src.make_mixed_dataset "$@" --source $M100 all --output "$O" \
     --manifest "${O%.jsonl}.manifest.json" --shuffle --seed 6001 > /dev/null; }
mk add4k_mul100  --source data/add2_disjoint/add_train.jsonl 4000
mk sub4k_mul100  --source data/sub2_disjoint/sub_train.jsonl 4000
mk addsub4k_mul100 --source data/add2_disjoint/add_train.jsonl 2000 --source data/sub2_disjoint/sub_train.jsonl 2000
for f in data/pass4/*.manifest.json; do $P -c "
import json;d=json.load(open('$f'));c=d['op_counts'];t=d['total_rows']
print(f\"  {'$f'.split('/')[-1][:-14]:20s} rows={t:6d}  {dict(sorted(c.items()))}  MUL={100*c['MUL']/t:.2f}%\")"; done
echo; echo "=== RUN 3: 10 extra seeds on the 2-digit MUL100 exact-accuracy comparison ==="
V=data/mul2_clean/mul_val.jsonl
C5="--batch-size 256 --learning-rate 3e-4 --max-steps 5000 --log-every 2500 --eval-every 250"
JOB=experiments/pass4/run3_trains.tsv; : > $JOB
for S in 303 404 505 606 707 808 909 111 222 333; do
  printf "runs/p4r3_addsub_mul100_s%s\tdata/pass3/addsub_plus_mul100_clean.jsonl\t%s\t--seed %s %s\n" $S "$V" $S "$C5" >> $JOB
  printf "runs/p4r3_mul100only_s%s\tdata/pass3/mul100_clean.jsonl\t%s\t--seed %s %s\n" $S "$V" $S "$C5" >> $JOB
done
wc -l < $JOB
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 20 logs/pass4 2>&1 | tail -2

# --- 2026-08-21 17:05 UTC  Train Run 1 and Run 2
V=data/mul2_clean/mul_val.jsonl
C5="--batch-size 256 --learning-rate 3e-4 --max-steps 5000 --log-every 2500 --eval-every 250"
JOB=experiments/pass4/run1_trains.tsv; : > $JOB
for A in add4k sub4k addsub4k; do for S in 123 456 789 101 202; do
  printf "runs/p4r1_%s_mul100_s%s\tdata/pass4/%s_mul100.jsonl\t%s\t--seed %s %s\n" $A $S $A "$V" $S "$C5" >> $JOB
done; done
wc -l < $JOB
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB "0 1 2 3" 1 15 logs/pass4 2>&1 | tail -2
echo; echo "=== RUN 2: 4-digit replication, 5 seeds, MUL exposure matched ==="
V4=data/mul4_pool/mul_val.jsonl
JOB2=experiments/pass4/run2_trains.tsv; : > $JOB2
for S in 123 456 789 101 202; do
  printf "runs/p4r2_A_exp_mul100_s%s\tdata/pass1_step2/A_exp_mul100.jsonl\t%s\t--seed %s --batch-size 256 --learning-rate 3e-4 --max-steps 20000 --log-every 5000 --eval-every 1000\n" $S "$V4" $S >> $JOB2
  printf "runs/p4r2_mulonly_mul100_s%s\tdata/mul4_sub/mul_uniq100.jsonl\t%s\t--seed %s --batch-size 256 --learning-rate 3e-4 --max-steps 1818 --log-every 1000 --eval-every 200\n" $S "$V4" $S >> $JOB2
done
wc -l < $JOB2
/usr/bin/time -f "WALL=%e s" ./analysis/run_trains.sh $JOB2 "0 1 2 3" 1 10 logs/pass4 2>&1 | tail -2

# --- 2026-08-21 17:09 UTC  Evaluate all Run 1-3 arms
mkdir -p results/pass4; JOB=experiments/pass4/evals_2digit.tsv; : > $JOB
T2=data/mul2_clean/mul_test.jsonl; AT=data/add2_disjoint/add_test.jsonl; ST=data/sub2_disjoint/sub_test.jsonl
for d in runs/p4r3_* runs/p4r1_*; do n=$(basename $d); printf "%s\t%s\tresults/pass4/%s_MUL.json\n" "$d/final.pt" "$T2" "$n" >> $JOB; done
# manipulation check: did each arm learn the operation it was given?
for d in runs/p4r1_add4k_*; do n=$(basename $d); printf "%s\t%s\tresults/pass4/%s_ADD.json\n" "$d/final.pt" "$AT" "$n" >> $JOB; done
for d in runs/p4r1_sub4k_*; do n=$(basename $d); printf "%s\t%s\tresults/pass4/%s_SUB.json\n" "$d/final.pt" "$ST" "$n" >> $JOB; done
for d in runs/p4r1_addsub4k_*; do n=$(basename $d); printf "%s\t%s\tresults/pass4/%s_ADD.json\n" "$d/final.pt" "$AT" "$n" >> $JOB
  printf "%s\t%s\tresults/pass4/%s_SUB.json\n" "$d/final.pt" "$ST" "$n" >> $JOB; done
wc -l < $JOB; /usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB "0 1 2 3" 2>&1 | tail -2
JOB2=experiments/pass4/evals_4digit.tsv; : > $JOB2; T4=data/mul4_pool/mul_test.jsonl
for d in runs/p4r2_*; do n=$(basename $d); printf "%s\t%s\tresults/pass4/%s.json\n" "$d/final.pt" "$T4" "$n" >> $JOB2; done
wc -l < $JOB2; /usr/bin/time -f "WALL=%e s" ./analysis/run_evals.sh $JOB2 "0 1 2 3" 2>&1 | tail -2

# --- 2026-08-21 17:14 UTC  Report Run 1 ADD vs SUB separation
echo "############ RUN 1 — which operation carries the magnitude transfer?"
echo "--- manipulation check: did each arm learn its own operation? ---"
./bin/python - <<'PY'
import json,glob,os,statistics as st
for op in ('ADD','SUB'):
    for arm in ('add4k','sub4k','addsub4k'):
        fs=glob.glob(f'results/pass4/p4r1_{arm}_mul100_s*_{op}.json')
        if not fs: continue
        v=[100*json.load(open(f))['metrics']['exact_accuracy'] for f in fs]
        print(f"  {arm:10s} on {op} test : {st.mean(v):6.2f}%  (n={len(v)} seeds, sd {st.pstdev(v):.2f})")
PY
for a in add4k sub4k addsub4k; do echo; ./bin/python -m analysis.transfer_stats_v1 results/pass4 p4r1_${a}_mul100 x final 2>/dev/null | head -6 || true; done 2>/dev/null
./bin/python - <<'PY'
import json,glob,re,math,statistics as st
T95={4:2.776}
def load(pat):
    out={}
    for f in sorted(glob.glob(pat)):
        s=int(re.search(r'_s(\d+)_MUL',f).group(1)); d=json.load(open(f))
        out[s]=dict(ex=100*d['metrics']['exact_accuracy'],
                    dg=100*d['operation_metrics']['MUL']['digit_accuracy'],
                    pos=[100*p['accuracy'] for p in d['position_metrics']])
    return out
arms={a:load(f'results/pass4/p4r1_{a}_mul100_s*_MUL.json') for a in ('add4k','sub4k','addsub4k')}
ctrl=load('results/pass3/p3p3_mul100only_s*.json') if glob.glob('results/pass3/p3p3_mul100only_s*.json') else {}
import os
ctrl={}
for f in glob.glob('results/pass3/p3p3_mul100only_s*.json'):
    s=int(re.search(r'_s(\d+)\.json',f).group(1)); d=json.load(open(f))
    ctrl[s]=dict(ex=100*d['metrics']['exact_accuracy'],dg=100*d['operation_metrics']['MUL']['digit_accuracy'],
                 pos=[100*p['accuracy'] for p in d['position_metrics']])
print("\n--- multiplication scores, 5 seeds each (2-digit, clean split) ---")
print(f"{'arm':12s} {'p0':>7s} {'p1':>7s} {'p2':>7s} {'p3 LEAD':>9s} {'digit':>7s} {'EXACT':>7s}")
for a,D in list(arms.items())+[('mul100only',ctrl)]:
    if not D: continue
    ss=sorted(D)
    pos=[st.mean(D[s]['pos'][i] for s in ss) for i in range(4)]
    print(f"{a:12s} "+" ".join(f"{v:7.2f}" for v in pos)+f" {st.mean(D[s]['dg'] for s in ss):7.2f} {st.mean(D[s]['ex'] for s in ss):7.2f}")
print("\n--- paired vs mul100-only control, leading digit (p3) ---")
for a,D in arms.items():
    ss=sorted(set(D)&set(ctrl))
    if not ss: continue
    d=[D[s]['pos'][3]-ctrl[s]['pos'][3] for s in ss]
    m=st.mean(d); h=T95[len(d)-1]*st.stdev(d)/math.sqrt(len(d))
    sig="  ***" if (m-h)*(m+h)>0 else "   ns"
    print(f"  {a:12s} {[round(x,1) for x in d]}  mean {m:+7.2f} pp  95% CI [{m-h:+6.2f},{m+h:+6.2f}]{sig}")
PY

# --- 2026-08-21 17:34 UTC  Run the 4-digit mechanism analysis
i=0
for S in 123 456 789 101 202; do
  G=$((i % 4)); i=$((i+1))
  CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v2 runs/p4r2_A_exp_mul100_s$S/final.pt data/mul4_pool/mul_test.jsonl w4mixed_s${S} 4 8 1000 > /dev/null 2>&1 &
  CUDA_VISIBLE_DEVICES=$G ./bin/python -m analysis.interp_v2 runs/p4r2_mulonly_mul100_s$S/final.pt data/mul4_pool/mul_test.jsonl w4only_s${S} 4 8 1000 > /dev/null 2>&1 &
done; wait
./bin/python - <<'PY'
import json,math,statistics as st
T95={4:2.776}
def load(t): return json.load(open(f'results/pass3_interp/{t}.json'))['attribution']
seeds=[123,456,789,101,202]; comps=sorted(load('w4mixed_s123'))
def ci(v):
    m=st.mean(v); h=T95[len(v)-1]*st.stdev(v)/math.sqrt(len(v)); return m,h
print("4-DIGIT MECHANISM — leading digit (p7), ablation drop in pp, 5 seeds")
print(f"{'component':10s} {'MIXED':>16s} {'MUL-ONLY':>16s} {'paired diff':>22s}")
print("-"*70)
tm=to=0
for c in comps:
    a=[load(f'w4mixed_s{s}')[c][-1] for s in seeds]; b=[load(f'w4only_s{s}')[c][-1] for s in seeds]
    ma,ha=ci(a); mb,hb=ci(b); md,hd=ci([x-y for x,y in zip(a,b)])
    tm+=abs(ma); to+=abs(mb)
    sig="  ***" if (md-hd)*(md+hd)>0 else ""
    print(f"{c:10s} {ma:8.1f} ±{ha:5.1f} {mb:8.1f} ±{hb:5.1f} {md:+9.1f} [{md-hd:+6.1f},{md+hd:+6.1f}]{sig}")
print(f"\ntotal causal mass on the leading digit:  MIXED {tm:.1f}   MUL-ONLY {to:.1f}   ratio {tm/to:.1f}x")
b=[st.mean(json.load(open(f'results/pass3_interp/w4{k}_s{s}.json'))['baseline'][-1] for s in seeds) for k in ('mixed','only')]
print(f"teacher-forced leading-digit accuracy:  MIXED {b[0]:.3f}   MUL-ONLY {b[1]:.3f}")
PY
