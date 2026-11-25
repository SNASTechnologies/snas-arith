"""Aggregate eval JSONs across seeds: means, SDs, t-based 95% CIs, paired diffs.

Reads results written by src/eval.py. Never mutates inputs.
Usage: python -m analysis.aggregate_v1 <results_dir> <ckpt_kind:best|final>
"""
from __future__ import annotations
import json, glob, os, re, sys, statistics as st, math

# t critical values, two-sided 95%, df = n-1
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306}

def mid_digit_acc(d):
    """Primary endpoint: mean accuracy over interior output positions 2..5.
    Positions 0/1 and 6/7 are solvable by units-digit and magnitude heuristics."""
    pm = {p["position"]: p["accuracy"] for p in d["position_metrics"]}
    interior = [pm[i] for i in (2, 3, 4, 5) if i in pm]
    return sum(interior) / len(interior)

def load(results_dir, kind):
    out = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        b = os.path.basename(f)
        m = re.match(r"(\w+)_seed(\d+)_(best|final)_multest\.json$", b)
        if not m or m.group(3) != kind:
            continue
        cond, seed = m.group(1), int(m.group(2))
        d = json.load(open(f))
        mm = d["metrics"]
        out.setdefault(cond, {})[seed] = dict(
            exact=mm["exact_accuracy"],
            digit=d["operation_metrics"]["MUL"]["digit_accuracy"],
            mid=mid_digit_acc(d),
            eos=mm["eos_rate"],
            pos=[p["accuracy"] for p in d["position_metrics"]],
            prefix=[p["accuracy"] for p in d["prefix_metrics"]],
            step=d["checkpoint_step"],
            val=d["checkpoint_val_loss"],
        )
    return out

def msd(vals):
    n = len(vals); m = st.mean(vals)
    if n < 2: return m, 0.0, 0.0
    s = st.stdev(vals); half = T95.get(n - 1, 2.0) * s / math.sqrt(n)
    return m, s, half

def main():
    rd, kind = sys.argv[1], sys.argv[2]
    data = load(rd, kind)
    conds = sorted(data, key=lambda c: {"A": 0, "B": 1, "MULONLY": 2}.get(c, 9))
    seeds = sorted(set().union(*[set(v) for v in data.values()]))
    print(f"\n### checkpoint = {kind}.pt   seeds = {seeds}\n")
    print(f"{'cond':9s} {'n':>2s} | {'exact %':>18s} | {'digit %':>18s} | {'MID(2-5) %':>18s} | {'step':>6s}")
    print("-" * 88)
    summary = {}
    for c in conds:
        for key in ("exact", "digit", "mid"):
            pass
        row = []
        for key in ("exact", "digit", "mid"):
            v = [data[c][s][key] * 100 for s in seeds if s in data[c]]
            m, s_, h = msd(v); row.append((m, s_, h))
        n = len([s for s in seeds if s in data[c]])
        steps = {data[c][s]["step"] for s in seeds if s in data[c]}
        cells = " | ".join(f"{m:7.3f} +-{h:6.3f}" for m, _, h in row)
        print(f"{c:9s} {n:2d} | {cells} | {sorted(steps)}")
        summary[c] = {k: dict(mean=r[0], sd=r[1], ci95_half=r[2])
                      for k, r in zip(("exact", "digit", "mid"), row)}

    # paired differences, seed-matched
    if "A" in data and "B" in data:
        print("\n### paired A - B, seed-matched (percentage points)\n")
        print(f"{'metric':10s} " + " ".join(f"{'seed'+str(s):>10s}" for s in seeds) + f" {'mean':>9s} {'95% CI':>18s}")
        for key in ("exact", "digit", "mid"):
            diffs = [(data["A"][s][key] - data["B"][s][key]) * 100 for s in seeds
                     if s in data["A"] and s in data["B"]]
            m, s_, h = msd(diffs)
            cells = " ".join(f"{d:10.3f}" for d in diffs)
            ci = f"[{m-h:7.3f},{m+h:7.3f}]"
            star = "" if (m - h) * (m + h) > 0 else "   (spans 0)"
            print(f"{key:10s} {cells} {m:9.3f} {ci:>18s}{star}")
            summary.setdefault("A_minus_B", {})[key] = dict(diffs=diffs, mean=m, sd=s_, ci95_half=h)

    print("\n### per-position accuracy, mean over seeds (reversed: units -> leading)\n")
    print(f"{'cond':9s} " + " ".join(f"{'p'+str(i):>7s}" for i in range(8)))
    for c in conds:
        vals = [data[c][s]["pos"] for s in seeds if s in data[c]]
        mean_pos = [st.mean(x[i] for x in vals) for i in range(len(vals[0]))]
        print(f"{c:9s} " + " ".join(f"{v:7.3f}" for v in mean_pos))
        summary[c]["pos_mean"] = mean_pos

    print("\n### prefix accuracy, mean over seeds (how many leading digits correct)\n")
    print(f"{'cond':9s} " + " ".join(f"{'>='+str(i+1):>7s}" for i in range(8)))
    for c in conds:
        vals = [data[c][s]["prefix"] for s in seeds if s in data[c]]
        mean_pre = [st.mean(x[i] for x in vals) for i in range(len(vals[0]))]
        print(f"{c:9s} " + " ".join(f"{v:7.3f}" for v in mean_pre))
        summary[c]["prefix_mean"] = mean_pre

    out = os.path.join(rd, f"_summary_{kind}.json")
    if os.path.exists(out):
        print(f"\nREFUSING to overwrite {out}")
    else:
        json.dump(summary, open(out, "w"), indent=2)
        print(f"\nwrote {out}")

main()
