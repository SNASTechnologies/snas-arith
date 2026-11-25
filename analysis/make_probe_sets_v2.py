"""Generate stratified probe sets for algorithmic-generalization testing.

v2: supersedes make_probe_sets_v1, which called src.data_gen.writeJsonl with the
arguments transposed. Real signature is writeJsonl(examples, Path). v1 wrote no
files before failing.

Reuses src.data_gen.makeExample so the rendering is byte-identical to the
training format. Writes JSONL to data/probe_v1/.

Usage: python -m analysis.make_probe_sets_v2
"""
from __future__ import annotations
import json, os, random
from pathlib import Path
from src.data_gen import makeExample, writeJsonl

OUT = "data/probe_v1"
W = 4
N = 4000
rng = random.Random(7777)

def carries(a: int, b: int, width: int = W) -> int:
    """Number of carry events in schoolbook column multiplication of a*b."""
    da = [int(c) for c in str(a).zfill(width)][::-1]
    db = [int(c) for c in str(b).zfill(width)][::-1]
    cols = [0] * (2 * width)
    for i, x in enumerate(da):
        for j, y in enumerate(db):
            cols[i + j] += x * y
    n, carry = 0, 0
    for c in cols:
        t = c + carry
        if t > 9:
            n += 1
        carry = t // 10
    return n

def emit(name, pairs):
    ex = [makeExample(exampleId=f"{name}_{i:06d}", split=name, op="MUL",
                       a=a, b=b, digitWidth=W, reversedDigits=True)
          for i, (a, b) in enumerate(pairs)]
    p = os.path.join(OUT, f"{name}.jsonl")
    if os.path.exists(p):
        print(f"skip(exists) {name}"); return
    writeJsonl(ex, Path(p))
    print(f"{name:26s} n={len(ex):5d}  {p}")

os.makedirs(OUT, exist_ok=True)
M = 10**W - 1
base = [json.loads(l) for l in open("data/mul4_pool/mul_test.jsonl")]

# 1. identity + commuted twin of the real test set (same products, operands swapped)
sub = base[:N]
emit("identity",  [(r["a"], r["b"]) for r in sub])
emit("commuted",  [(r["b"], r["a"]) for r in sub])

# 2. carry-stratified
buckets = {}
for r in base:
    buckets.setdefault(carries(r["a"], r["b"]), []).append((r["a"], r["b"]))
for k in sorted(buckets):
    if len(buckets[k]) >= 300:
        emit(f"carry{k:02d}", buckets[k][:1500])

# 3. zero-heavy: operands containing >=2 zero digits each
zh = [(a, b) for a, b in ((rng.randint(0, M), rng.randint(0, M)) for _ in range(400000))
      if str(a).zfill(W).count("0") >= 2 and str(b).zfill(W).count("0") >= 2][:N]
emit("zero_heavy", zh)

# 4. powers of ten
emit("power_of_ten", [(rng.randint(0, M), 10**rng.randint(0, 3)) for _ in range(N)])

# 5. single-digit x multi-digit
emit("single_by_multi", [(rng.randint(0, M), rng.randint(0, 9)) for _ in range(N)])

# 6. difficulty buckets by product magnitude (digits in the true product)
mag = {}
for r in base:
    mag.setdefault(len(str(r["a"] * r["b"])), []).append((r["a"], r["b"]))
for k in sorted(mag):
    if len(mag[k]) >= 300:
        emit(f"prodlen{k:02d}", mag[k][:1500])

# 7. unseen units-digit-product combination: (a%10,b%10) pairs absent from the
#    100k training subset actually used by the reference model
tr = [json.loads(l) for l in open("data/mul4_sub/mul_uniq100000.jsonl")]
seen = {(r["a"] % 10, r["b"] % 10) for r in tr}
unseen = [(a, b) for a, b in ((rng.randint(0, M), rng.randint(0, M)) for _ in range(200000))
          if (a % 10, b % 10) not in seen][:N]
print(f"units-digit combos seen in 100k train: {len(seen)}/100 -> unseen pool {len(unseen)}")
if unseen:
    emit("unseen_units_combo", unseen)
