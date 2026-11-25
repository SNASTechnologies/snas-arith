"""Flat table of every eval JSON in a directory. Read-only.
Usage: python -m analysis.report_v1 <dir> [name_filter]"""
from __future__ import annotations
import json, glob, os, sys

def mid(d):
    pm={p["position"]:p["accuracy"] for p in d["position_metrics"]}
    ii=[pm[i] for i in (2,3,4,5) if i in pm]
    return sum(ii)/len(ii) if ii else float("nan")

rd=sys.argv[1]; filt=sys.argv[2] if len(sys.argv)>2 else ""
rows=[]
for f in sorted(glob.glob(os.path.join(rd,"*.json"))):
    b=os.path.basename(f)
    if b.startswith("_") or filt not in b: continue
    d=json.load(open(f))
    m=d["metrics"]
    rows.append((b[:-5], d["checkpoint_step"], round(d["checkpoint_val_loss"],3),
                 100*m["exact_accuracy"],
                 100*d["operation_metrics"]["MUL"]["digit_accuracy"],
                 100*mid(d),
                 [round(p["accuracy"],3) for p in d["position_metrics"]]))
print(f"{'result':46s} {'step':>6s} {'val':>7s} {'exact%':>8s} {'digit%':>8s} {'MID%':>7s}  per-position (units->leading)")
print("-"*130)
for r in rows:
    print(f"{r[0]:46s} {r[1]:6d} {r[2]:7.3f} {r[3]:8.3f} {r[4]:8.3f} {r[5]:7.3f}  {r[6]}")
