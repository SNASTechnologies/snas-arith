"""Product-disjoint 2-digit MUL splits.

data/mul2_disjoint is disjoint at the PAIR level only: 91.5% of its test
products and 80.4% of its commuted twins (b,a) also appear in train, across just 2,790
distinct products in 8,000 rows. Since these models are commutation-invariant, that makes
the split largely a retrieval benchmark.

Fix: partition on the PRODUCT VALUE. Every pair sharing a product goes to the same split,
which makes commuted-twin leakage structurally impossible (a*b == b*a is the same group)
and product leakage zero by construction.

Usage: python -m analysis.make_clean_splits_v1 <out_dir> [seed]
"""
from __future__ import annotations
import collections, json, random, sys, hashlib
from pathlib import Path
from src.data_gen import makeExample, writeJsonl

W = 2
out = Path(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 5001
if out.exists(): raise SystemExit(f"REFUSING: {out} exists")
rng = random.Random(seed)

groups = collections.defaultdict(list)
for a in range(10**W):
    for b in range(10**W):
        groups[a * b].append((a, b))
keys = sorted(groups)
rng.shuffle(keys)
sizes = {k: len(groups[k]) for k in keys}
print(f"all pairs={sum(sizes.values())}  distinct products={len(keys)}  "
      f"largest group={max(sizes.values())} (product {max(sizes,key=sizes.get)})")

# greedy fill: test ~1000 pairs, val ~1000, remainder train. Whole groups only.
targets = {"test": 1000, "val": 1000}
assign = {}
for split, tgt in targets.items():
    n = 0
    for k in keys:
        if k in assign: continue
        if n >= tgt: break
        # skip a group so large it would blow the target by >40%
        if sizes[k] > tgt * 0.4 and n > 0: continue
        assign[k] = split; n += sizes[k]
    print(f"{split}: {n} pairs across {sum(1 for v in assign.values() if v==split)} products")
for k in keys: assign.setdefault(k, "train")

split_pairs = collections.defaultdict(list)
for k in keys: split_pairs[assign[k]].extend(groups[k])
for s in split_pairs: rng.shuffle(split_pairs[s])

out.mkdir(parents=True)
manifest = {"seed": seed, "policy": "product-disjoint (commuted twins co-assigned)",
            "digit_width": W, "splits": {}}
for s in ("train", "val", "test"):
    ex = [makeExample(exampleId=f"{s}_mul_{i:06d}", split=s, op="MUL", a=a, b=b,
                       digitWidth=W, reversedDigits=True)
          for i, (a, b) in enumerate(split_pairs[s])]
    p = out / f"mul_{s}.jsonl"
    writeJsonl(ex, p)
    prods = {a * b for a, b in split_pairs[s]}
    manifest["splits"][s] = {"rows": len(ex), "distinct_products": len(prods),
                             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    print(f"wrote {p}  rows={len(ex)}  distinct_products={len(prods)}")

# verification: the whole point of the module
tr = {(r["a"], r["b"]) for r in (json.loads(l) for l in open(out / "mul_train.jsonl"))}
trp = {a * b for a, b in tr}
for s in ("val", "test"):
    rows = [json.loads(l) for l in open(out / f"mul_{s}.jsonl")]
    ex = sum(1 for r in rows if (r["a"], r["b"]) in tr)
    cm = sum(1 for r in rows if (r["b"], r["a"]) in tr)
    pc = sum(1 for r in rows if r["a"] * r["b"] in trp)
    n = len(rows)
    manifest["splits"][s].update(exact_pair_leak=ex/n, commuted_twin_leak=cm/n, product_collision=pc/n)
    print(f"VERIFY {s}: exact-pair {ex/n:.2%}  commuted-twin {cm/n:.2%}  product {pc/n:.2%}")
json.dump(manifest, open(out / "manifest.json", "w"), indent=2)
print(f"wrote {out/'manifest.json'}")
