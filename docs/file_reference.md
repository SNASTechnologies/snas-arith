> The code is written in an attempt to be cross-compatible, but the results were compiled according to [`provenance/environment.md`](../provenance/environment.md).

# File reference

What each directory and file type contains. How to use these files is described
in [reproduction.md](reproduction.md), and which experiment produced which
files in [experiments.md](experiments.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | core package: tokenizer, model, data generation, datasets, training (`src.train`) and evaluation (`src.eval`) |
| `analysis/` | experiment scripts: evaluators, trainers, dataset generators, statistics, interpretability, GPU dispatchers |
| `analysis/paper/` | provenance and verification tools, the end-to-end test, and the table and figure generators |
| `experiments/` | job files and drivers for every pass, and the record of interactive commands |
| `data/` | dataset manifests, and the 21 datasets that have no manifest |
| `results/` | one JSON file per evaluation or analysis, and `src.eval` console output |
| `logs/` | training and launcher logs |
| `provenance/` | hash inventories, the package lock, the specification check and the environment record |
| `repro_check/` | the record of the original end-to-end test run |
| `tests/` | unit tests |
| `docs/` | this documentation and the original experiment log |
| `reproduce.py` | reproduction driver: `check-env`, `verify`, `data`, `train`, `eval` |
| `CITATION.cff` | citation metadata |
| `LICENSE` | MIT license |

The checkpoints, and the datasets that are not tracked here, are archived on
Zenodo: <https://doi.org/10.5281/zenodo.24521512>.

## `src/`

The core package. It was refactored after the experiments (November 2026, to a
camelCase API), and the scripts in `analysis/` were updated to match. The
refactored code was checked against the version that produced the results:
regenerated datasets are bit-identical, evaluations give identical result
files, CPU training is bit-identical, and every file format is unchanged.

## `analysis/`

Scripts carry a version suffix. A later version is a variant that corrects or
extends an earlier one, and the earlier version is kept as the record of what
produced the earlier results.

| Script | Purpose |
|---|---|
| `aggregate_v1.py` | means, standard deviations, t-based 95% intervals and paired differences across seeds (see [code_limitations.md](code_limitations.md)) |
| `fast_eval_v1.py` | batched re-implementation of `src.eval`'s greedy decoding |
| `interp_v1.py` | mechanistic analysis: per-position accuracy, ablation of every component, carry probes |
| `interp_v2.py` | within-model causal attribution at any digit width and operation |
| `interp_v3.py` | variant of `interp_v1` with a corrected carry probe |
| `make_clean_splits_v1.py` | product-disjoint 2-digit multiplication splits |
| `make_length_sets_v1.py` | length-extrapolation probe sets at digit widths 3, 5 and 6 |
| `make_probe_sets_v1.py`, `make_probe_sets_v2.py` | stratified probe sets for the algorithmic-generalization tests; v1 crashes and writes nothing |
| `make_synthetic_aux_v1.py` | the shuffled and structured auxiliary-task datasets of pass 5 |
| `nullmodels_v1.py` | the accuracy reachable without computing a product |
| `report_v1.py` | a flat table of every result file in a directory |
| `reuse_analysis_v1.py`, `reuse_analysis_v2.py` | causal-reuse test; v2 measures mediation by component ablation instead |
| `stats_v1.py` | Student-t utilities with exact t values, intervals, paired tests and Holm correction; standard library only |
| `train_ckpt_v1.py` | `src.train` with periodic checkpoints (`--ckpt-steps`) |
| `train_curriculum_v1.py`, `train_curriculum_v2.py` | trainer with `--init-from` for sequential training; v1 crashes and writes nothing |
| `transfer_stats_v1.py`, `transfer_stats_v2.py` | seed-paired transfer statistics; v2 corrects the statistics |
| `run_trains.sh`, `run_evals.sh` | parallel GPU dispatchers for training and evaluation job files |
| `paper/freeze_manifest.py` | writes the two hash inventories in `provenance/` |
| `paper/spec_verification.py` | writes and checks `provenance/spec_verification.txt` |
| `paper/repro_test.sh` | the end-to-end test |
| `paper/make_tables.py`, `paper/make_figures.py` | generate tables and figures from the result files; their outputs are not included in this repository |

## `experiments/`

| File | Contents |
|---|---|
| `*_trains.tsv` | training jobs, one per line, tab-separated: output directory, training data, validation data, extra trainer arguments |
| `*_evals.tsv` | evaluation jobs, one per line, tab-separated: checkpoint, dataset, result file |
| `*.sh` in the pass directories | the drivers that ran a step, each described in its header |
| `command_history.sh` | commands run interactively, in chronological order |
| `early_manual_session.txt` | exported terminal session of the earliest work (the 2-digit prototypes, `debug_add`, and the first A/B runs at seed 123), with commands and output |
| `paper4_manual_runs/gpu*_export.txt` | exported terminal sessions of the manually started A/B runs at seeds 456 and 789, one per GPU, with commands and output |

## `data/`

Each dataset is a JSONL file with one example per line:

```json
{"id": "test_add_000000", "split": "test", "op": "ADD", "a": 61, "b": 30, "result": 91,
 "digit_width": 2, "result_width": 3, "reversed_digits": true, "rendered": "ADD 16 03 = 190<EOS>"}
```

`rendered` is the string the model sees, with every number's digits reversed.

Manifests (`*manifest*.json`) record how each dataset was made (operation, digit
width, sizes, seed, digit order) and the SHA-256 of every file it produced.
`reproduce.py` derives its commands from them.

This repository tracks the manifests and the 21 datasets that have no manifest,
several of which are inputs to datasets that can be regenerated. Eighteen of the
21 can be rebuilt from the commands recorded in
`experiments/early_manual_session.txt`, as described in
[reproduction.md](reproduction.md#the-21-tracked-datasets); the three `debug_add`
files cannot. Every other dataset is regenerated by `python reproduce.py data`
and is ignored by git. All 88 are also in the Zenodo archive.

## `results/`

Every evaluation result is a JSON file with these top-level fields:

| Field | Contents |
|---|---|
| `checkpoint`, `checkpoint_step`, `checkpoint_val_loss`, `checkpoint_best_val_loss` | the evaluated checkpoint |
| `data_path`, `evaluated_examples`, `max_new_tokens` | what it was evaluated on, and the decoding limit |
| `model_config`, `training_args` | copied from the checkpoint |
| `metrics` | exact and digit accuracy, EOS, answer-length and digit-only rates |
| `position_metrics`, `prefix_metrics`, `operation_metrics` | accuracy at each answer position, accuracy of the first k answer digits for each k, and results by operation |

`src.eval` also writes numeric-error metrics, such as `numeric_parse_rate` and
the absolute numeric error. The batched evaluator, `analysis/fast_eval_v1.py`,
does not, which is how to tell which evaluator wrote a file.

`*.evallog` files are the console output of `src.eval` runs started by
`analysis/run_evals.sh`. The analysis outputs in `results/pass1_step7/`,
`results/pass3_interp/` and `results/pass5_interp/` have their own structure,
written by the interpretability and reuse-analysis scripts
(`analysis/interp_v*.py`, `analysis/reuse_analysis_v*.py`). Directory names
follow [experiments.md](experiments.md).

## `logs/`

The console output of the training runs, by pass, plus the launchers' logs. The
top level of `logs/` holds logs that were not filed by pass: the
interpretability runs, the pass 2 curriculum and scratch runs, the pass 3 P1
runs, and the original A/B runs.

## `provenance/`

| File | Contents |
|---|---|
| `checkpoint_inventory.json` | every archived checkpoint (372): kind (best, final or periodic), SHA-256, step, validation losses, model configuration, optimizer settings, seed, and the paths and SHA-256 of its training and validation data |
| `paper_data_manifest.json` | every dataset (88): SHA-256, rows, seeds, parent datasets, operation counts, unique operand pairs and products, and a train/test leakage audit |
| `requirements.lock` | the exact version of every package (32 pins) |
| `spec_verification.txt` | written by `analysis/paper/spec_verification.py`: parameter counts recomputed from `src.model`, the tokenizer, every checkpoint's configuration and training settings, the matrix-multiplication precision settings in the code, and the dataset hashes |
| `environment.md` | the hardware and software of the original runs, recorded on 24 August 2026: Python, PyTorch, CUDA and cuDNN versions, GPUs and driver, CPU, and how devices were assigned |

Notes on `environment.md`:

- Its line `allow_tf32 (matmul) default at import: False` records PyTorch's
  default. Every training script enables TF32 matrix multiplication; see the
  NUMERICAL PRECISION section of `spec_verification.txt`.
- Its `commit` and `tag` lines refer to the authors' private working repository
  at the time of recording, not to this repository.
- For this release, the note in its first line was added, and two paths in it
  were changed to repository-relative form: the interpreter path and the
  training dispatcher's path. Nothing else was changed.

The two inventories and the archive's `SHA256SUMS` are independent records. A
downloaded checkpoint or dataset can be checked against either, as described in
[reproduction.md](reproduction.md).

## `repro_check/`

The record of the original run of `analysis/paper/repro_test.sh`:

- the logs `01_datagen.log` to `05_stats.log` (data generation, training, the
  two evaluations, statistics);
- the evaluation result `eval_src.json`, and the summaries `summary.tsv` and
  `figure_source.tsv`;
- the manifests of the two generated datasets, in `data/` and `data_again/`.

The run's checkpoints and data are in the Zenodo archive. Running the test
again rewrites this directory, as described in [reproduction.md](reproduction.md).
