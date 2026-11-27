> The code is written in an attempt to be cross-compatible, but the results were compiled according to [`provenance/environment.md`](../provenance/environment.md).

# Reproduction

How to rebuild the datasets, check the archived checkpoints, and re-run the
evaluations and training. What each experiment was is described in
[experiments.md](experiments.md), file layouts and formats in
[file_reference.md](file_reference.md), and limitations and corrections in
[code_limitations.md](code_limitations.md).

## What reproduces exactly

| | Reproduces | |
|---|---|---|
| Datasets | bit for bit | Regenerated from the seeds recorded in their manifests. 21 datasets have no manifest and are included as files; 18 of them can also be rebuilt from recorded commands (see [below](#the-21-tracked-datasets)). |
| Evaluations | byte for byte | Re-running an evaluation on an archived checkpoint reproduces its result file. Before release, every evaluation result (368 files) was re-run this way with the evaluator that wrote it: 367 were identical, and the exception is explained in [code_limitations.md](code_limitations.md). |
| Training | no | GPU training is not bit-reproducible, because cuDNN kernel selection and reduction order vary. Runs with identical seeds have finished 0.04 apart in final validation loss. Every training script also enables TF32 matrix multiplication, so results depend on the GPU type. To reproduce an evaluation exactly, use the archived checkpoints. |

## Requirements

- **Packages:** [`provenance/requirements.lock`](../provenance/requirements.lock)
  pins every package. Its 19 CUDA and Triton pins are marked Linux-only, so the
  file also installs on other systems. pytest is not in the lock; install it
  separately to run the unit tests.
- **Python:** the original runs used Python 3.14.4. Other versions may lack
  wheels for some of the pinned packages.
- **Hardware:** the original runs used four NVIDIA RTX 4090 GPUs. A GPU is
  optional: everything also runs on a CPU, more slowly. The full hardware and
  software record is [`provenance/environment.md`](../provenance/environment.md).
- **Platforms:** tested on Linux, with GPUs and CPU-only. `reproduce.py` uses
  only the standard library and PyTorch and is written to run on Windows, macOS
  and Linux, but it has been tested only on Linux. The shell scripts
  (`analysis/run_trains.sh`, `analysis/run_evals.sh`,
  `analysis/paper/repro_test.sh`) need bash.

## Set up

```bash
git clone https://github.com/SNASTechnologies/snas-arith.git
cd snas-arith
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r provenance/requirements.lock
pip install pytest                     # only needed for the unit tests
python reproduce.py check-env          # platform, interpreter, PyTorch, visible GPUs
```

## Get the archive

The checkpoints and datasets are archived on Zenodo:
<https://doi.org/10.5281/zenodo.24521512> (version 1.0.0).

| File | Size | Contents |
|---|---|---|
| `snas-arith-checkpoints.zip` | 764 MB | the 372 checkpoints of the study under `runs/`, and the end-to-end test's 4 checkpoints under `repro_check/run/` |
| `snas-arith-datasets.zip` | 463 MB (3.9 GB unpacked) | all 88 datasets under `data/`, and the end-to-end test's 6 data files under `repro_check/` |
| `SHA256SUMS` | 49 KB | the SHA-256 of all 470 files in the two archives |

Put the three files in the repository root, then unpack and check:

```bash
unzip -n snas-arith-checkpoints.zip
unzip -n snas-arith-datasets.zip
sha256sum -c --quiet SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
```

`-n` means "never overwrite". The 21 datasets that are tracked in this
repository are also in the archive, byte-identical, and without `-n` unzip stops
to ask about each one. `sha256sum --quiet` prints nothing when every file
matches. All archive files are ignored by git, so `git status` stays clean.

Then check the files against the hashes recorded in this repository,
independently of `SHA256SUMS`:

```bash
python reproduce.py verify                             # every dataset against its manifest
python -m analysis.paper.spec_verification --check     # every checkpoint against the inventory
```

The expected output ends with `88 verified, 0 mismatched, 0 not present` and
`provenance/spec_verification.txt: identical; checks passed`. The second command
also recomputes the architecture, tokenizer and training settings of every
checkpoint.

The checkpoints contain only tensors and plain Python values, so they load with
`torch.load(path, weights_only=True)`, which does not execute arbitrary code. The scripts in this
repository pass `weights_only=False`. `spec_verification.py` loads a checkpoint
only after its hash matches the inventory.

## Rebuild the datasets

```bash
python reproduce.py data
python reproduce.py verify
```

`data` rebuilds every dataset that can be regenerated, in dependency order, and
checks each against its recorded hash. It derives every command from the
manifests tracked in `data/`, so it cannot drift out of step with them. Datasets
that are already present and match their hash are skipped; `--force` rebuilds
them. This includes three generators that write to fixed paths:
`analysis.make_probe_sets_v2` and `analysis.make_length_sets_v1`
(`data/probe_v1/`), and `analysis.make_synthetic_aux_v1` (`data/pass5/`).

To rebuild into a separate directory and leave the originals untouched:

```bash
python reproduce.py data --out-root rebuild
python reproduce.py verify --out-root rebuild
```

This rebuilds the 48 seed-derived files and prints, rather than runs, the
commands for the three fixed-path generators. `--dry-run` prints every derived
command without running anything; `--quiet` sends generator output to
`repro_logs/`.

### The 21 tracked datasets

`reproduce.py` does not rebuild the 21 datasets tracked in `data/`, because they
have no manifest. Eighteen of them were made by commands recorded in
[`experiments/early_manual_session.txt`](../experiments/early_manual_session.txt):
`python -m src.make_splits` with seed 123 for the three 2-digit splits, then
joining files, taking the first rows of a file, and repeating a file 120 times
for the 2-digit mixtures. No command was recorded for the three
`data/debug_add*.jsonl` files.

The recorded commands, writing into a new directory and then comparing the
results with `data/`:

```bash
D=rebuild                              # a new directory; delete it afterwards
mkdir -p $D
python -m src.make_splits --op ADD --digit-width 2 --train-examples 8000 --val-examples 1000 --test-examples 1000 --seed 123 --output-dir $D/add2_disjoint
python -m src.make_splits --op SUB --digit-width 2 --train-examples 4000 --val-examples 500 --test-examples 500 --seed 123 --output-dir $D/sub2_disjoint
python -m src.make_splits --op MUL --digit-width 2 --train-examples 8000 --val-examples 1000 --test-examples 1000 --seed 123 --output-dir $D/mul2_disjoint
mkdir -p $D/addsub2_disjoint $D/transfer2_mul100 $D/transfer2_mul100_repeat120 $D/transfer2_mul1000
cat $D/add2_disjoint/add_train.jsonl $D/sub2_disjoint/sub_train.jsonl > $D/addsub2_disjoint/addsub_train.jsonl
cat $D/add2_disjoint/add_val.jsonl $D/sub2_disjoint/sub_val.jsonl > $D/addsub2_disjoint/addsub_val.jsonl
cat $D/add2_disjoint/add_test.jsonl $D/sub2_disjoint/sub_test.jsonl > $D/addsub2_disjoint/addsub_test.jsonl
head -n 100 $D/mul2_disjoint/mul_train.jsonl > $D/transfer2_mul100/mul100_train.jsonl
cat $D/addsub2_disjoint/addsub_train.jsonl $D/transfer2_mul100/mul100_train.jsonl > $D/transfer2_mul100/addsub_plus_mul100_train.jsonl
for i in $(seq 1 120); do cat $D/transfer2_mul100/mul100_train.jsonl; done > $D/transfer2_mul100_repeat120/mul100_repeat120_train.jsonl
cat $D/addsub2_disjoint/addsub_train.jsonl $D/transfer2_mul100_repeat120/mul100_repeat120_train.jsonl > $D/transfer2_mul100_repeat120/addsub_plus_mul100_repeat120_train.jsonl
head -n 1000 $D/mul2_disjoint/mul_train.jsonl > $D/transfer2_mul1000/mul1000_train.jsonl
cat $D/addsub2_disjoint/addsub_train.jsonl $D/transfer2_mul1000/mul1000_train.jsonl > $D/transfer2_mul1000/addsub_plus_mul1000_train.jsonl
for f in $(cd $D && ls */*.jsonl); do cmp -s $D/$f data/$f && echo "identical: $f" || echo "DIFFERS: $f"; done
```

All 18 files come out identical. Compared with the record, the paths here are
prefixed with `$D`, and one file extension is corrected (see
[code_limitations.md](code_limitations.md)).

## Re-run evaluations

Each evaluation job file in `experiments/` lists one job per line, tab-separated:
checkpoint, dataset, result file. With the archive unpacked:

```bash
python reproduce.py eval --jobs experiments/pass4/evals_2digit.tsv --gpus 0,1,2,3 --force
git diff --stat results/pass4          # no output: every result reproduced byte for byte
```

Without `--force`, jobs whose result file exists are skipped. With it, the
committed result files are overwritten in place, so `git diff` shows any
difference, and `git checkout -- results` restores them. `reproduce.py eval` runs
`src.eval` with `--max-new-tokens 16`, the value used for every evaluation in this
repository. `analysis/run_evals.sh` is the dispatcher used originally
(`bash analysis/run_evals.sh JOBFILE "0 1 2 3"`). It refuses to overwrite an
existing result file.

Any single result can be re-run from the fields it records: `checkpoint`,
`data_path`, `evaluated_examples` and `max_new_tokens`. Results written by
`src.eval` contain numeric-error metrics such as `numeric_parse_rate`; results
written by the batched evaluator, `analysis/fast_eval_v1.py`, do not.

```bash
python -m src.eval --checkpoint CHECKPOINT --data-path DATA --max-examples N \
    --max-new-tokens 16 --results-json OUT.json --print-examples 0 --print-failures 0
python -m analysis.fast_eval_v1 CHECKPOINT DATA OUT.json N
```

Pass `--max-new-tokens 16` explicitly: when it is omitted, `src.eval` derives the
limit from the data instead.

## Re-run training

Each training job file lists one run per line, tab-separated: output directory,
training data, validation data, then extra trainer arguments.

```bash
python reproduce.py train --jobs experiments/pass4/run1_trains.tsv --gpus 0,1,2,3
```

This runs one job per GPU at a time with `src.train`. It skips runs whose
`final.pt` exists and re-runs incomplete ones.

The dispatcher used originally is:

```bash
bash analysis/run_trains.sh JOBFILE "0 1 2 3" FIRST LAST LOGDIR
```

It starts job lines FIRST to LAST (counting from 1) all at once, assigning GPUs
in turn, so several jobs can share a GPU, as in the original runs. It writes one
log per run to LOGDIR and exits with an error if any run failed.

Retrained checkpoints will not match the archived ones bit for bit (see above),
so compare them statistically. Train in a separate clone or under different
output directories: with the archive unpacked, the archived runs already have a
`final.pt` and are skipped, and `--force` would overwrite them.

Two other trainers were used: `analysis/train_ckpt_v1.py` adds periodic
checkpoints (`--ckpt-steps`), and `analysis/train_curriculum_v2.py` adds
`--init-from` for sequential training. Commands that were run outside the job
files are recorded in `experiments/command_history.sh`.

## Check the provenance records

```bash
python -m analysis.paper.freeze_manifest
git diff --stat provenance             # no output: the records are reproduced exactly
```

This rebuilds `provenance/paper_data_manifest.json` and
`provenance/checkpoint_inventory.json` from the files on disk, so it needs the
full archive. Hashing the checkpoints takes a couple of minutes; `--skip-hash`
skips the checkpoint content hashes. It refuses to drop the entry of a file that
is missing unless given `--force`.

## Unit tests

```bash
python -m pytest -q                    # 35 tests
python -m tests.test_stats_v1          # the statistics reference tests, without pytest
```

## End-to-end test

```bash
bash analysis/paper/repro_test.sh
CUDA_VISIBLE_DEVICES= bash analysis/paper/repro_test.sh      # CPU only
```

This runs the whole chain at small scale, inside `repro_check/`:

1. Generates a 2-digit multiplication dataset from seed 4242 and checks its hash.
2. Regenerates it and confirms the copy is byte-identical.
3. Trains a 300-step run with `analysis/train_ckpt_v1.py`.
4. Evaluates the run with both evaluators.
5. Writes a statistical summary.

`repro_check/` holds the tracked record of the original run, and the test deletes
and rewrites it. Afterwards the two data manifests are unchanged, because data
generation is exact, while the training-dependent files differ, because training
is not. `git checkout -- repro_check` restores the original record.
