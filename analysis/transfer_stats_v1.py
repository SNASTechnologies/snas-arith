"""Seed-paired transfer statistics with per-position as a primary endpoint.

Two distinct questions, reported separately:
  TRANSFER            -> per-position accuracy on multiplication-relevant subcomputations
  ALGORITHM ACQUISITION -> exact-product accuracy

Usage: python -m analysis.transfer_stats_v1 <results_dir> <armA_prefix> <armB_prefix> <ckpt>
"""
from __future__ import annotations
import json, glob, os, re, sys, math, statistics as st
T95 = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262}

def load(rd, prefix, ck):
    out = {}
    for f in sorted(glob.glob(os.path.join(rd, f"{prefix}_s*_{ck}.json"))):
        s = int(re.search(r"_s(\d+)_", os.path.basename(f)).group(1))
        d = json.load(open(f))
        out[s] = dict(exact=100*d["metrics"]["exact_accuracy"],
                      digit=100*d["operation_metrics"]["MUL"]["digit_accuracy"],
                      pos=[100*p["accuracy"] for p in d["position_metrics"]])
    return out

def ci(v):
    n=len(v); m=st.mean(v)
    if n<2: return m,0.0,0.0
    s=st.stdev(v); return m,s,T95.get(n-1,2.0)*s/math.sqrt(n)

rd, pa, pb, ck = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
A, B = load(rd,pa,ck), load(rd,pb,ck)
seeds = sorted(set(A) & set(B))
npos = len(A[seeds[0]]["pos"])
print(f"\n=== {pa}  vs  {pb}   [{ck}.pt]   seeds={seeds} (n={len(seeds)})")

print(f"\n{'':22s} " + " ".join(f"{'p'+str(i):>9s}" for i in range(npos)) + f" {'digit':>9s} {'EXACT':>9s}")
for tag, D in ((pa, A), (pb, B)):
    pos=[ci([D[s]['pos'][i] for s in seeds]) for i in range(npos)]
    dg=ci([D[s]['digit'] for s in seeds]); ex=ci([D[s]['exact'] for s in seeds])
    print(f"{tag[:22]:22s} " + " ".join(f"{m:9.2f}" for m,_,_ in pos) + f" {dg[0]:9.2f} {ex[0]:9.2f}")
    print(f"{'  ±95% CI':22s} " + " ".join(f"{h:9.2f}" for _,_,h in pos) + f" {dg[2]:9.2f} {ex[2]:9.2f}")

print(f"\nPAIRED {pa} − {pb}, seed-matched:")
print(f"{'endpoint':22s} {'per-seed':>44s} {'mean':>9s} {'95% CI':>20s}")
rows=[("p"+str(i), [A[s]['pos'][i]-B[s]['pos'][i] for s in seeds]) for i in range(npos)]
rows += [("digit",[A[s]['digit']-B[s]['digit'] for s in seeds]),
         ("EXACT",[A[s]['exact']-B[s]['exact'] for s in seeds])]
for name, d in rows:
    m,s_,h = ci(d)
    sig = "" if (m-h)*(m+h) <= 0 else "  ***"
    print(f"{name:22s} {str([round(x,1) for x in d]):>44s} {m:+9.2f} [{m-h:+7.2f},{m+h:+7.2f}]{sig}")
print("\n  *** = 95% CI excludes zero")
