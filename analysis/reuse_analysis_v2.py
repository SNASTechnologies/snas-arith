"""Mediation of the transfer effect by component ablation. Replaces v1's summed
"total causal mass".

Why v1's headline was dropped
-----------------------------
reuse_analysis_v1 summed |accuracy drop| over ten independently ablated
components and reported the total as "causal mass" (mixed 246.4 vs MUL-only 36.8,
"6.7x"). That is not an additive causal decomposition: redundant or overlapping
components are counted once each, which is why the total can exceed 100
percentage points. The ratio of two such sums is not interpretable.

What replaces it
----------------
The quantity the paper actually needs is how much of the *transfer effect* each
component carries:

    transfer            = acc(mixed)          - acc(control)
    transfer | ablate c = acc(mixed, ablate c) - acc(control, ablate c)
    mediated by c       = transfer - (transfer | ablate c)
                        = drop_mixed(c) - drop_control(c)

so the paired difference of the two arms' ablation drops IS the mediated share,
and it is reported against the transfer effect it is a share of. A component that
mediates the whole effect drives `transfer | ablate c` to zero.

Ablation numbers come from interp_v1/interp_v3 attribution, which was never
affected by the carry-probe defect.

READ THIS BEFORE INTERPRETING THE OUTPUT -- the raw quantity is confounded
--------------------------------------------------------------------------
The mediated share is bounded by how much accuracy each arm has ABOVE the
no-information floor. At the most-significant position on the 4-digit test set the
floor is 31.05%, and the arms sit very differently above it:

    mixed    p7 = 79.78%  ->  headroom +48.73 pp
    control  p7 = 35.82%  ->  headroom  +4.77 pp

An ablation of the control can remove at most ~4.8 pp of information-bearing
accuracy; the mixed arm has ten times that available to lose. So drop_mixed minus
drop_control is bounded to be positive and large whenever the mixed arm is the more
accurate one, with or without a component-specific mechanism. Normalising each drop
by its own arm's headroom removes the effect and in places reverses it (L0MLP:
1.103 of mixed headroom against 4.083 of control headroom, normalised mediation
-2.980, Holm p = 0.42; no component significant in either direction).

A random-init baseline does not apply here -- that is the right control for a probe,
not an ablation. An untrained network sits at 10.90% at p7, BELOW the floor, and its
ablation drops range -7.10 to +8.65. A model already at the floor cannot fall further.

This module therefore prints the headroom alongside every table. A difference cannot
be decomposed into component contributions when one arm barely performs the task, and
more seeds tighten a confounded estimate rather than resolving it. No component-level
mechanistic claim was made from this output.

Usage: python -m analysis.reuse_analysis_v2 <interp_dir> <mixed_prefix> <control_prefix> [position] [floor]
       position defaults to -1 (most-significant output position)
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

from analysis.stats_v1 import holm, mean_ci, paired_t


def load_arm(interp_dir: str, prefix: str) -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(interp_dir, f"{prefix}_s*.json"))):
        m = re.search(r"_s(\d+)", os.path.basename(f))
        if not m:
            continue
        d = json.load(open(f))
        key = "attribution" if "attribution" in d else "ablation"
        out[int(m.group(1))] = dict(baseline=d["baseline"], drop=d[key])
    return out


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(2)

    interp_dir, pm, pc = sys.argv[1:4]
    pos = int(sys.argv[4]) if len(sys.argv) > 4 else -1
    floor = float(sys.argv[5]) if len(sys.argv) > 5 else None

    M, C = load_arm(interp_dir, pm), load_arm(interp_dir, pc)
    seeds = sorted(set(M) & set(C))
    if not seeds:
        raise SystemExit(f"no seed-matched interp results for {pm} / {pc}")
    if len(seeds) < 2:
        raise SystemExit(f"only {len(seeds)} seed-matched result for {pm} / {pc}; "
                         "paired statistics need at least two")

    comps = list(M[seeds[0]]["drop"])
    npos = len(M[seeds[0]]["baseline"])
    pos_i = pos % npos

    base_m = [100 * M[s]["baseline"][pos_i] for s in seeds]
    base_c = [100 * C[s]["baseline"][pos_i] for s in seeds]
    transfer = [m - c for m, c in zip(base_m, base_c)]
    t_mean, _, t_half = mean_ci(transfer)

    print(f"\n=== mediation of the transfer effect at position p{pos_i} "
          f"(of {npos})   seeds={seeds} (n={len(seeds)})")
    print(f"\n  acc(mixed)      = {mean_ci(base_m)[0]:6.2f}")
    print(f"  acc(control)    = {mean_ci(base_c)[0]:6.2f}")
    if floor is not None:
        hm, hc = mean_ci(base_m)[0] - floor, mean_ci(base_c)[0] - floor
        print(f"  no-info floor   = {floor:6.2f}   headroom: mixed {hm:+.2f} pp, "
              f"control {hc:+.2f} pp")
        print(f"  ** an ablation of the control can remove at most {hc:.2f} pp; the")
        print(f"     mixed arm has {hm:.2f} pp to lose, so the raw mediated share below")
        print(f"     is bounded positive by construction. See the module docstring. **")
    print(f"  TRANSFER EFFECT = {t_mean:+6.2f} pp  "
          f"[{t_mean - t_half:+.2f}, {t_mean + t_half:+.2f}]")

    rows, pvals = [], []
    for c in comps:
        dm = [M[s]["drop"][c][pos_i] for s in seeds]
        dc = [C[s]["drop"][c][pos_i] for s in seeds]
        med = [a - b for a, b in zip(dm, dc)]          # mediated share, pp
        rem = [t - m for t, m in zip(transfer, med)]   # transfer | ablate c

        m_mean, _, m_half = mean_ci(med)
        _, p, _ = paired_t(med)
        pvals.append(p)
        rows.append((c, mean_ci(dm)[0], mean_ci(dc)[0], m_mean, m_half,
                     mean_ci(rem)[0], 100 * m_mean / t_mean if t_mean else float("nan")))

    adj = {i: a for i, _, a, _ in holm(pvals)}

    print(f"\n{'component':10s} {'drop(mix)':>10s} {'drop(ctl)':>10s} "
          f"{'MEDIATED':>10s} {'95% CI':>18s} {'transfer|abl':>13s} "
          f"{'% of eff':>9s} {'p_holm':>10s}  sig")
    order = sorted(range(len(rows)), key=lambda i: -rows[i][3])
    for i in order:
        c, dm, dc, mm, mh, rem, pct = rows[i]
        sig = "***" if adj[i] <= 0.05 else ""
        print(f"{c:10s} {dm:10.1f} {dc:10.1f} {mm:+10.2f} "
              f"[{mm - mh:+7.2f},{mm + mh:+7.2f}] {rem:13.2f} {pct:8.1f}% "
              f"{adj[i]:10.2e}  {sig}")

    print("\n  MEDIATED  = drop(mixed) - drop(control): the share of the transfer")
    print("              effect that disappears when the component is ablated.")
    print("  transfer|abl = what remains of the effect with the component ablated.")
    print("  Shares do NOT sum to the effect -- components overlap. That is exactly")
    print("  why v1's summed 'total causal mass' was withdrawn; read each row alone.")
    print("  *** = Holm-significant across the component family.")


if __name__ == "__main__":
    main()
