> The code is written in an attempt to be cross-compatible, but the results were compiled according to [`provenance/environment.md`](../provenance/environment.md).

# Experiments

The experiments ran in five passes. Pass 1 followed a seven-step plan, pass 3
was organized by priority, and pass 4 by run. This page lists what each part
tested and where its files are. It describes what was run, not what was found.

Checkpoints (`runs/`) and most datasets are in the Zenodo archive, and the
datasets can also be regenerated. Everything else listed here is in this
repository. How to re-run any of it is in [reproduction.md](reproduction.md).

## Common setup

All models are small decoder-only transformers trained on arithmetic written as
strings with reversed digits. For example, `ADD 16 03 = 190<EOS>` encodes
61 + 30 = 91. The baseline model has 2 layers, `d_model` 128, 4 attention heads
and an MLP width of 512, for 405,504 parameters.
[`provenance/spec_verification.txt`](../provenance/spec_verification.txt)
records the architecture and training settings of every checkpoint.

## Names in file names

| Name | Meaning |
|---|---|
| `p1s2` | pass 1, step 2 |
| `p2` | pass 2 |
| `p3p4` | pass 3, priority 4 |
| `p4r1` | pass 4, run 1 |
| `p5` | pass 5 |
| `s101`, `seed456` | training seed |
| `A`, `B` | auxiliary data size: A = 50,000 addition + 50,000 subtraction rows; B = 500,000 + 500,000 |
| `mul100`, `mul1000`, `uniq100000` | number of unique multiplication examples |
| `exp`, `naive` | exposure-controlled (multiplication rows repeated to a fixed 9.09% of all rows) or naive (each unique multiplication row once) |
| `mulonly`, `mul100only` | trained on multiplication alone, as a control |
| `S10k_N1000` | pass 1 step 4: addition/subtraction rows (S) and unique multiplication examples (N) |
| `L4_d256`, `L4d256` | number of layers and model width |
| `best`, `final` | the checkpoint with the lowest validation loss, or the one at the last step |

## Before the passes

**2-digit prototypes (July 2026).** Addition, subtraction, mixed and
multiplication models on disjoint 2-digit splits, and 2-digit transfer mixtures.
They are recorded in the original experiment log,
[xperiment_log.md](xperiment_log.md), and their commands and output in
`experiments/early_manual_session.txt`.

- Data: `data/add2_disjoint/`, `sub2_disjoint/`, `addsub2_disjoint/`,
  `mul2_disjoint/`, `transfer2_*/`, and `data/debug_add*.jsonl`
- Runs: `add2_*`, `sub2_*`, `addsub*`, `mul2_*`, `debug_add`

**Original 4-digit A/B comparison** (named `paper4` in file names). Models A and B
are each trained with the same 1,000 unique 4-digit multiplication examples:

- naive, in `data/paper4_ab/`;
- exposure-controlled, in `data/paper4_ab_exposure/`, with multiplication at
  9.09% of rows;
- plus a multiplication-only control.

Files:

- Runs: `paper4_*`
- Results: `results/paper4_exposure/`
- `experiments/early_manual_session.txt`: commands and output of the first runs,
  at seed 123
- `experiments/paper4_manual_runs/`: exported terminal sessions of the runs at
  seeds 456 and 789, one per GPU

## Pass 1: seven steps

Job files are in `experiments/pass1/`, results in `results/pass1_step<N>/`, and
training logs in `logs/pass1_step<N>/`.

| Step | What was tested | Job files | Runs |
|---|---|---|---|
| 1. Seed replication | exposure-controlled A, B and multiplication-only at further seeds (456, 789) | `step1_seed_replication.sh`, `step1_evals.tsv` | `p1s1_*`, `paper4_exposure_*` |
| 2. Behavioral controls | A against B at 100, 1,000 and 10,000 unique multiplication examples, naive against exposure-controlled | `step2_build_data.sh`, `step2_trains.tsv`, `step2_evals.tsv` | `p1s2_*` |
| 3. 4-digit multiplication positive control | multiplication-only training on increasing numbers of unique examples drawn from one pool (`data/mul4_pool/`, 1,020,000 pairs), plus one 60,000-step run | `step3_trains.tsv`, `step3_evals.tsv` | `p1s3_*` |
| 4. Scaling curves | addition/subtraction scale of 0, 10k, 100k and 1M rows at 1,000 unique multiplication examples, and 0 and 1M at 100,000; multiplication fixed at 9.09% of rows, and the 0-row (multiplication-only) arms matched on multiplication presentations | `step4_trains.tsv`, `step4_evals.tsv` | `p1s4_*` |
| 5. Algorithmic generalization | probe sets: commuted operands, carry-stratified, zero-heavy, powers of ten, single-digit by multi-digit, difficulty buckets; length extrapolation to digit widths 3, 5 and 6 (`data/probe_v1/`) | `step5_evals.tsv` | existing |
| 6. Capacity | multiplication-only on 100,000 unique examples, changing only the architecture: 4 or 8 layers, `d_model` 256, or both | `step6_trains.tsv`, `step6_evals.tsv` | `p1s6_*` |
| 7. Mechanistic analysis | per-position accuracy, ablation of every attention head and MLP, linear probes for carry state (`analysis/interp_v1.py`) | `experiments/command_history.sh` | existing |

Step-specific data are in `data/pass1_step2/` and `data/pass1_step4/`.
`results/pass1_step1_rerun/` holds two re-evaluations made to check a step 1
result.

## Pass 2: reordered program with added controls

Job files are in `experiments/pass2/` and data in `data/pass2/`.

| Part | What was tested | Files |
|---|---|---|
| Manipulation check | addition and subtraction accuracy of the A and B models | `step0_addsub_evals.tsv`, `results/pass2_step0/` |
| Null models | the accuracy reachable without computing a product | `analysis/nullmodels_v1.py` |
| Curriculum | addition and subtraction first, then multiplication, using `analysis/train_curriculum_v2.py --init-from` | `curr_evals.tsv`, `results/pass2_curriculum/`, runs `p2_*` |
| Width-2 replication | evaluation of the 2-digit prototype checkpoints | `w2_evals.tsv`, `results/pass2_width2/` |

## Pass 3: priority-ordered follow-ups

Job files are in `experiments/pass3/`, data in `data/pass3/`, results in
`results/pass3/` unless noted, and training logs in `logs/pass3/`.

| Priority | What was tested | Files |
|---|---|---|
| P1 | 4-digit multiplication positive control trained to convergence: 1M unique examples for 200,000 steps, and 100,000 unique examples for 60,000 steps at 3 seeds | `p1_positive_control_long.sh`, `p1_finalize.sh`, `p1_evals.tsv`, `results/pass3_p1/`, runs `p3p1_*` |
| P2 | product-disjoint ("clean") 2-digit multiplication splits | `analysis/make_clean_splits_v1.py`, `data/mul2_clean/` |
| P3 | addition and subtraction with 100 unique multiplication examples against multiplication-only, 5 seeds, clean splits | `p3p4_trains.tsv`, `p3p4_evals.tsv`, runs `p3p3_*` |
| P4 | the same with 1,000 unique multiplication examples | `p3p4_trains.tsv`, `p3p4_evals.tsv`, runs `p3p4_*` |
| P5 | per-position analysis of the 4-digit A/B comparison | `analysis/transfer_stats_v1.py`, `analysis/transfer_stats_v2.py` |
| P6 | whether multiplication reuses the addition and subtraction components, by causal attribution and ablation | `analysis/interp_v2.py`, `analysis/reuse_analysis_v1.py`, `analysis/reuse_analysis_v2.py`, `results/pass3_interp/` |
| P7 | P3 repeated with a larger model (4 layers, `d_model` 256), 3 seeds | `p7_trains.tsv`, `p7_evals.tsv`, runs `p3p7_*` |

## Pass 4: three runs

Job files are in `experiments/pass4/`, data in `data/pass4/`, results in
`results/pass4/` and training logs in `logs/pass4/`.

| Run | What was tested | Files |
|---|---|---|
| 1 | addition only, subtraction only, and both, each with 100 unique 2-digit multiplication examples; 5 seeds per arm | `run1_trains.tsv`, `evals_2digit.tsv`, runs `p4r1_*` |
| 2 | 4-digit replication: exposure-controlled A against multiplication-only, with 100 unique examples and the same 465,408 multiplication presentations; 5 seeds per arm | `run2_trains.tsv`, `evals_4digit.tsv`, runs `p4r2_*` |
| 3 | 10 more seeds of the pass 3 P3 comparison, 15 in total | `run3_trains.tsv`, `evals_2digit.tsv`, runs `p4r3_*` |

## Pass 5: three-arm auxiliary-task control

The design compares three arms that differ only in their auxiliary task:

- **Real:** the exposure-controlled A mixture with 100 unique 4-digit
  multiplication examples, unchanged. Its checkpoints are the pass 4 run 2
  checkpoints.
- **Shuffled:** the same data with the addition and subtraction answers permuted
  within each operation. The surface statistics are preserved, but there is no
  rule to learn.
- **Structured:** the addition and subtraction answers are replaced by a
  deterministic finite-state digit task. It is learnable and uses both operands,
  but it is not arithmetic.

The multiplication rows are byte-for-byte identical in all three arms.
`analysis/make_synthetic_aux_v1.py` builds the two control datasets from a
frozen design with a built-in acceptance test. The data are in `data/pass5/`,
and the training logs in `logs/pass5/`.

The control arms were trained with `analysis/train_ckpt_v1.py`, 5 seeds each.
Each run has a best and a final checkpoint plus 9 periodic checkpoints:
`p5_shuffled_*` and `p5_structured_*`.

| Results | Contents |
|---|---|
| `results/pass5/` | preflight evaluations of the structured arm on its own addition and subtraction test sets (`data/pass5/structured_*_test.jsonl`) |
| `results/pass5_checkpoint_comparison/` | best and final checkpoints of the pass 4 (2-digit and 4-digit) and pass 5 arms, evaluated with the batched evaluator |
| `results/pass5_interp/` | `analysis/interp_v3.py` applied to one checkpoint |
