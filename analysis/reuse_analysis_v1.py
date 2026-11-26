"""Causal-reuse test for the leading-digit transfer effect.

Q1  Does the MUL leading-digit circuit in the MIXED model overlap the ADD leading-digit
    circuit in the SAME model? (within-model, no cross-model coordinates assumed)
Q2  Is the MUL leading-digit circuit stronger in MIXED than in MUL-ONLY?
"""
from __future__ import annotations
import json, glob, os, math, statistics as st
T95={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571}
def ci(v):
    n=len(v); m=st.mean(v)
    if n<2: return m,0.0,0.0
    s=st.stdev(v); return m,s,T95.get(n-1,2.0)*s/math.sqrt(n)
def cos(a,b):
    na=math.sqrt(sum(x*x for x in a)); nb=math.sqrt(sum(x*x for x in b))
    return sum(x*y for x,y in zip(a,b))/(na*nb) if na and nb else float('nan')
def pear(a,b):
    ma,mb=st.mean(a),st.mean(b)
    da=[x-ma for x in a]; db=[y-mb for y in b]
    na=math.sqrt(sum(x*x for x in da)); nb=math.sqrt(sum(y*y for y in db))
    return sum(x*y for x,y in zip(da,db))/(na*nb) if na and nb else float('nan')

def load(tag):
    d=json.load(open(f'results/pass3_interp/{tag}.json'))
    return d, list(d['attribution'])
seeds=[123,456,789,101,202]
COMPS=load('mixed_s123_MUL')[1]

print("LEADING-DIGIT ATTRIBUTION (ablation drop, pp), mean ± 95% CI over 5 seeds\n")
print(f"{'component':10s} {'MIXED: MUL p3':>22s} {'MULONLY: MUL p3':>22s} {'MIXED: ADD p2':>22s}")
print("-"*80)
tbl={}
for c in COMPS:
    row=[]
    for kind,task,idx in (('mixed','MUL',-1),('mulonly','MUL',-1),('mixed','ADD',-1)):
        v=[json.load(open(f'results/pass3_interp/{kind}_s{s}_{task}.json'))['attribution'][c][idx] for s in seeds]
        row.append(ci(v))
    tbl[c]=row
    print(f"{c:10s} " + "  ".join(f"{m:9.1f} ±{h:6.1f}" for m,_,h in row))

mixMUL=[tbl[c][0][0] for c in COMPS]; onlyMUL=[tbl[c][1][0] for c in COMPS]; mixADD=[tbl[c][2][0] for c in COMPS]

print(f"\nTOTAL causal mass on the leading digit (sum of |drop| over components):")
for lab,v in (('MIXED  MUL p3',mixMUL),('MULONLY MUL p3',onlyMUL),('MIXED  ADD p2',mixADD)):
    print(f"  {lab:16s} {sum(abs(x) for x in v):7.1f}")

print(f"\nQ1  within MIXED: MUL-leading vs ADD-leading circuit similarity")
print(f"    cosine  = {cos(mixMUL,mixADD):+.3f}     pearson = {pear(mixMUL,mixADD):+.3f}")
print(f"Q2  MUL-leading circuit, MIXED vs MUL-ONLY")
print(f"    cosine  = {cos(mixMUL,onlyMUL):+.3f}     pearson = {pear(mixMUL,onlyMUL):+.3f}")

print(f"\nPer-component MIXED − MULONLY on MUL p3 (paired over seeds):")
for c in COMPS:
    d=[json.load(open(f'results/pass3_interp/mixed_s{s}_MUL.json'))['attribution'][c][-1]
       - json.load(open(f'results/pass3_interp/mulonly_s{s}_MUL.json'))['attribution'][c][-1] for s in seeds]
    m,_,h=ci(d); sig="  ***" if (m-h)*(m+h)>0 else ""
    print(f"  {c:10s} {m:+7.1f} [{m-h:+7.1f},{m+h:+7.1f}]{sig}")

print(f"\nShared vs task-specific components (MIXED model):")
for c in COMPS:
    mu,ad=tbl[c][0][0],tbl[c][2][0]
    kind = "SHARED (both)" if mu>15 and ad>15 else ("MUL-specific" if mu>15 else ("ADD-specific" if ad>15 else "neither"))
    print(f"  {c:10s} MUL={mu:6.1f}  ADD={ad:6.1f}   {kind}")
