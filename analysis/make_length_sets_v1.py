"""Length-extrapolation probe sets at digit widths 3,5,6.

Sequence length is 8+4w tokens, so w=6 lands exactly on the trained max_seq_len of 32
and w>=7 cannot be represented at all. Width-4 training only ever occupies positions
0..23, so positions 24+ carry random-initialised absolute position embeddings.
These sets exist to document that limit, not to expect success.
"""
from __future__ import annotations
import random
from pathlib import Path
from src.data_gen import makeExample, writeJsonl
rng = random.Random(31337)
for w in (3, 5, 6):
    M = 10**w - 1
    ex = [makeExample(exampleId=f"len{w}_{i:05d}", split=f"len{w}", op="MUL",
                       a=rng.randint(0, M), b=rng.randint(0, M),
                       digitWidth=w, reversedDigits=True) for i in range(1500)]
    p = Path(f"data/probe_v1/length_w{w}.jsonl")
    if p.exists(): print(f"skip {p}"); continue
    writeJsonl(ex, p)
    print(f"length_w{w}: n={len(ex)} seq_tokens={8+4*w} answer_tokens={2*w+1}")
