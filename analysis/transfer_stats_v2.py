"""Seed-paired transfer statistics. Variant of transfer_stats_v1 with corrected stats.

Changes from v1:
  * t critical values come from analysis.stats_v1 (exact for any df). v1 used a
    lookup table that stopped at df=9 and silently fell back to 2.0, so every
    interval at n>=11 was too narrow -- at n=15 by about 7%.
  * per-position tests are Holm-corrected within the position family.
  * two-sided p-values are reported alongside each interval.

Two distinct questions, reported separately (per the frozen methodology):
  TRANSFER              -> per-position accuracy on multiplication subcomputations
  ALGORITHM ACQUISITION -> exact-product accuracy

Usage: python -m analysis.transfer_stats_v2 <results_dir> <armA_prefix> <armB_prefix> <ckpt>
       ckpt is the filename suffix, e.g. 'final', 'best', or 'MUL' for the
       pass4 naming where the suffix slot holds the operation.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

from analysis.stats_v1 import holm, mean_ci, paired_t


def load(results_dir: str, prefix: str, ckpt: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, f"{prefix}_s*_{ckpt}.json"))):
        seed = int(re.search(r"_s(\d+)_", os.path.basename(f)).group(1))
        d = json.load(open(f))
        out[seed] = dict(
            exact=100 * d["metrics"]["exact_accuracy"],
            digit=100 * d["operation_metrics"]["MUL"]["digit_accuracy"],
            pos=[100 * p["accuracy"] for p in d["position_metrics"]],
            step=d["checkpoint_step"],
        )
    return out


def main() -> None:
    if len(sys.argv) != 5:
        print(__doc__)
        raise SystemExit(2)

    rd, pa, pb, ck = sys.argv[1:5]
    A, B = load(rd, pa, ck), load(rd, pb, ck)
    seeds = sorted(set(A) & set(B))
    if not seeds:
        raise SystemExit(f"no seed-matched pairs for {pa} / {pb} at [{ck}]")
    if len(seeds) < 2:
        raise SystemExit(f"only {len(seeds)} seed-matched pair for {pa} / {pb} at [{ck}]; "
                         "paired statistics need at least two")

    npos = len(A[seeds[0]]["pos"])
    steps = sorted({A[s]["step"] for s in seeds} | {B[s]["step"] for s in seeds})

    print(f"\n=== {pa}  vs  {pb}   [{ck}]   seeds={seeds} (n={len(seeds)})")
    print(f"    checkpoint steps present: {steps}")

    header = " ".join(f"{'p' + str(i):>9s}" for i in range(npos))
    print(f"\n{'':22s} {header} {'digit':>9s} {'EXACT':>9s}")
    for tag, D in ((pa, A), (pb, B)):
        pos = [mean_ci([D[s]["pos"][i] for s in seeds]) for i in range(npos)]
        dg = mean_ci([D[s]["digit"] for s in seeds])
        ex = mean_ci([D[s]["exact"] for s in seeds])
        print(f"{tag[:22]:22s} " + " ".join(f"{m:9.2f}" for m, _, _ in pos)
              + f" {dg[0]:9.2f} {ex[0]:9.2f}")
        print(f"{'  +/-95% CI':22s} " + " ".join(f"{h:9.2f}" for _, _, h in pos)
              + f" {dg[2]:9.2f} {ex[2]:9.2f}")

    # ---- paired differences -------------------------------------------------
    pos_rows = [(f"p{i}", [A[s]["pos"][i] - B[s]["pos"][i] for s in seeds])
                for i in range(npos)]
    other_rows = [("digit", [A[s]["digit"] - B[s]["digit"] for s in seeds]),
                  ("EXACT", [A[s]["exact"] - B[s]["exact"] for s in seeds])]

    pos_p = [paired_t(d)[1] for _, d in pos_rows]
    corrected = {i: adj for i, _, adj, _ in holm(pos_p)}

    print(f"\nPAIRED {pa} - {pb}, seed-matched")
    print("  positions are one Holm family (n = %d tests); digit/EXACT reported "
          "uncorrected" % npos)
    print(f"\n{'endpoint':10s} {'mean':>9s} {'95% CI':>20s} {'p':>10s} {'p_holm':>10s}  sig")

    for i, (name, d) in enumerate(pos_rows):
        m, _, h = mean_ci(d)
        _, p, _ = paired_t(d)
        ph = corrected[i]
        sig = "***" if ph <= 0.05 else ("*" if p <= 0.05 else "")
        print(f"{name:10s} {m:+9.2f} [{m - h:+7.2f},{m + h:+7.2f}] "
              f"{p:10.2e} {ph:10.2e}  {sig}")

    for name, d in other_rows:
        m, _, h = mean_ci(d)
        _, p, _ = paired_t(d)
        sig = "*" if p <= 0.05 else ""
        print(f"{name:10s} {m:+9.2f} [{m - h:+7.2f},{m + h:+7.2f}] "
              f"{p:10.2e} {'':>10s}  {sig}")

    print("\n  *** = survives Holm within the position family")
    print("  *   = uncorrected p <= 0.05 only")
    print("\nper-seed position differences:")
    for name, d in pos_rows:
        print(f"  {name:4s} {[round(x, 1) for x in d]}")


if __name__ == "__main__":
    main()
