"""Null-model battery: what accuracy is reachable WITHOUT computing a product.

Each null is fit on a reference sample and scored on the same held-out test set the
models use, so model numbers can be read against a floor rather than against zero.
Usage: python -m analysis.nullmodels_v1 <test.jsonl> [fit.jsonl]
"""
from __future__ import annotations
import json, sys, collections, random
def load(p): return [json.loads(l) for l in open(p)]
def ans(r): return r["rendered"].split("=")[1].replace("<EOS>","").strip()

test = load(sys.argv[1])
W = len(ans(test[0]))
rng = random.Random(0)
fit = load(sys.argv[2]) if len(sys.argv) > 2 else [
    {"a": (a := rng.randint(0, 9999)), "b": (b := rng.randint(0, 9999)),
     "rendered": f"MUL x y = {str(a*b).zfill(W)[::-1]}<EOS>"} for _ in range(200000)]

def run(name, key):
    tab = collections.defaultdict(collections.Counter)
    for r in fit:
        a = ans(r)
        for i in range(W): tab[(i, key(r))][a[i]] += 1
    glob = [collections.Counter(ans(r)[i] for r in fit).most_common(1)[0][0] for i in range(W)]
    cor = [0]*W; ex = 0
    for r in test:
        a = ans(r); pred = ""
        for i in range(W):
            c = tab.get((i, key(r)))
            p = c.most_common(1)[0][0] if c else glob[i]
            pred += p
            if p == a[i]: cor[i] += 1
        if pred == a: ex += 1
    n = len(test)
    mid = 100*sum(cor[i] for i in (2,3,4,5))/(4*n)
    print(f"{name:44s} digit={100*sum(cor)/(n*W):6.2f}  MID={mid:6.2f}  exact={100*ex/n:6.3f}  "
          f"per-pos={[round(c/n,3) for c in cor]}")

print(f"test n={len(test)}  answer width={W}  fit n={len(fit)}\n")
run("uniform random digit (analytic)", None) if False else None
print(f"{'uniform random digit (analytic)':44s} digit= 10.00  MID= 10.00  exact= 0.000")
run("positional marginal", lambda r: 0)
run("units-digit lookup  (a%10, b%10)", lambda r: (r["a"] % 10, r["b"] % 10))
run("last-2-digit lookup (a%100, b%100)", lambda r: (r["a"] % 100, r["b"] % 100))
