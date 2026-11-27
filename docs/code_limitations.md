> The code is written in an attempt to be cross-compatible, but the results were compiled according to [`provenance/environment.md`](../provenance/environment.md).

# Code limitations

Limitations of the code and records, and every change that affected a measured
result. Training nondeterminism is covered in [reproduction.md](reproduction.md).

## Corrected before release: three batched-evaluator results

The batched evaluator, `analysis/fast_eval_v1.py`, treated a padding token
generated in the middle of an answer as the end of the answer. `src.eval` keeps
such a token. The evaluator was fixed, and the three result files it affected
were regenerated:

| File | Examples affected (of 10,000) |
|---|---|
| `results/pass5_checkpoint_comparison/p5_shuffled_mul100_s123_final.json` | 1 |
| `results/pass5_checkpoint_comparison/p5_shuffled_mul100_s202_final.json` | 5 |
| `results/pass5_checkpoint_comparison/p5_shuffled_mul100_s456_final.json` | 2 |

In each file:

- the EOS rate became 100%, and the correct-length rate rose by the same
  amount (0.01 to 0.05 percentage points);
- the digit-only rate fell by 0.01 to 0.03 points;
- digit accuracy rose by at most 0.005 points, and accuracy at answer positions
  6 and 7 by at most 0.02 points;
- exact accuracy and every other position are unchanged.

The corrected files agree with `src.eval` on every shared field, as do the other
85 batched-evaluator results.

## Other changes made while preparing the release

None of these changed a measured value.

- **Layout.** The working directories were reorganized into this repository's
  layout. Paths inside code, job files, logs and result files were rewritten to
  match, and absolute paths in logs were made relative. In the exported terminal
  session `experiments/early_manual_session.txt`, the shell prompt, which showed
  the user and machine names, was shortened to `$`.
- **Core API.** The scripts in `analysis/` were adapted to the refactored core
  package (see [file_reference.md](file_reference.md)).
- **Code review fixes.** Three automated code reviews led to fixes in the
  dispatchers, `reproduce.py`, the batched evaluator, the provenance tools, the
  statistics scripts and the trainers. They are recorded in this repository's
  history.
- **Checkpoint metadata.** The training arguments stored inside each archived
  checkpoint were rewritten to this repository's paths, and stored as plain
  strings rather than path objects so that they load on any operating system.
  The model weights are bit-identical to the original files. The hashes in
  `provenance/checkpoint_inventory.json` refer to the archived files.

After all changes, every evaluation result was re-run with this code on the
archived checkpoints. 367 of 368 were identical; the exception is below.

## A result that cannot be reproduced from the archive

`results/pass3_p1/mul1M_200k_partial.json` is an interim evaluation of
`runs/p3p1_mul1M_200k/best.pt`, taken while that run was still training, at step
72,000. Training continued and overwrote `best.pt`; the archived file is from
step 154,000. Re-running the evaluation therefore gives a different file. It is
kept as the record of the interim evaluation. `mul1M_200k_best.json` and
`mul1M_200k_final.json` evaluate the archived checkpoints.

## A result written by an earlier version of its script

`results/pass5_interp/w4mixed_s123.json` was written by an earlier version of
`analysis/interp_v3.py`, before column 7 was excluded from the probe reporting.
Re-running the current script gives a different file. It is kept as committed.

## Gaps in the records

- No creation command was recorded for the three small debug datasets,
  `data/debug_add.jsonl`, `data/debug_add_train.jsonl` and
  `data/debug_add_val.jsonl`. The other 18 tracked datasets can be rebuilt from
  recorded commands; see [reproduction.md](reproduction.md#the-21-tracked-datasets).
- In `experiments/early_manual_session.txt`, the recorded command for
  `data/addsub2_disjoint`'s validation file writes `addsub_val.json`, and no
  later rename is recorded. The tracked `addsub_val.jsonl` has exactly the
  content that command produces.

## Analyses that vary between runs

- `analysis/interp_v1.py` and `analysis/interp_v3.py` train their carry probes on
  the GPU, which is not deterministic. Re-runs differ slightly in the
  carry-probe section only: for `interp_v1`, by 0.01 to 0.02 in 8 of its 107
  values. `analysis/interp_v2.py` reproduces its results byte for byte.
- `analysis/paper/repro_test.sh` rewrites the training-dependent files in
  `repro_check/` with different values on each run; see
  [reproduction.md](reproduction.md).

## Behavior documented rather than changed

These behaviors are part of how recorded results were produced, so they were
left as they are.

- **`analysis/aggregate_v1.py` uses a truncated t table.** Its 95% intervals use
  t values up to 8 degrees of freedom and fall back to t = 2.0 beyond that. This
  makes intervals over 10 or more seeds too narrow, by about 7% at 15 seeds.
  `analysis/stats_v1.py` computes exact t values, and `transfer_stats_v2.py` and
  `reuse_analysis_v2.py` use it.
- **`analysis/train_curriculum_v2.py` skips the final validation.** Unlike
  `src.train`, it does not validate after the last step. `final.pt` records the
  validation loss of the last periodic evaluation, or none if training stopped
  before the first one. `best.pt` never considers the final weights, and is not
  written at all if training stops before the first evaluation.
- **`analysis/train_ckpt_v1.py` records the previous validation loss.** Its
  periodic checkpoints record the validation loss of the previous evaluation,
  not of their own step. `best.pt` and `final.pt` are not affected.
- **Two v1 scripts crash.** `analysis/make_probe_sets_v1.py` and
  `analysis/train_curriculum_v1.py` crash and write nothing. They are kept as the
  record; their v2 versions produced the results.
