"""Build the two auxiliary-task control datasets for the three-arm study.

Arm A (real)       : the existing mixture, untouched.
Arm B (shuffled)   : ADD/SUB answers permuted within operation. Surface
                     statistics preserved exactly; no input-output rule to learn.
Arm C (structured) : ADD/SUB answers replaced by a deterministic, propagating,
                     non-arithmetic finite-state digit task. Learnable, uses both
                     operands, has cross-position state -- but no arithmetic.

MUL rows are byte-for-byte identical to the real arm in both controls, row order
is preserved, and prompts are untouched. Only the answer span changes.

Frozen design (do not tune):
  synthetic_seed = 6001   FSM tables
  shuffle_seed   = 6002   answer permutation for the shuffled arm
  ADD  positions 0-3 : y_k = OUT[op][state][a_k][b_k]; state = NEXT[op][state][a_k][b_k]
  ADD  position  4   : final state bit (real ADD p4 is binary at P(0)=0.505)
  SUB  positions 0-2 : same FSM
  SUB  position  3   : deterministic table over the 110 reachable
                       (state, a3, b3) cells, assigned to match the real SUB p3
                       marginal measured on TRAINING rows only.

Acceptance test (all three must hold, else abort rather than re-tune):
  SUB p3 table sha256[:16] == c6580ab5d04fefb1
  train max |delta marginal|  == 0.0022
  held-out max |delta marginal| == 0.0082

Usage: python -m analysis.make_synthetic_aux_v1
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random

W = 4
SYNTHETIC_SEED = 6001
SHUFFLE_SEED = 6002
OUT_DIR = "data/pass5"

REAL_TRAIN = "data/pass1_step2/A_exp_mul100.jsonl"
ADD_HELDOUT = "data/add4_sampled/add_test.jsonl"
SUB_HELDOUT = "data/sub4_sampled/sub_test.jsonl"

EXPECT_TABLE_HASH = "c6580ab5d04fefb1"
EXPECT_TRAIN_DEV = 0.0022
EXPECT_HELDOUT_DEV = 0.0082


# ---------------------------------------------------------------- primitives

def digits_rev(n: int, width: int = W) -> list[int]:
    """Digits low-order first, matching the dataset's reversed rendering."""
    return [int(c) for c in str(n).zfill(width)][::-1]


def answer_of(row: dict) -> str:
    return row["rendered"].split("= ")[1].replace("<EOS>", "")


def render_row(row: dict, answer: str) -> str:
    """Rebuild `rendered` with a new answer span, prompt untouched."""
    prompt = row["rendered"].split("= ")[0]
    return f"{prompt}= {answer}<EOS>"


def result_from_answer(answer: str) -> int:
    """Reversed rendering -> integer. The answer is low-order first."""
    return int(answer[::-1])


def build_fsm(seed: int = SYNTHETIC_SEED):
    """OUT[op][state][a] = permutation of 0..9 indexed by b.
    NEXT[op][state][a] = five 0s and five 1s in fixed random order, indexed by b.
    Generation order is part of the frozen spec: op, then state, then a."""
    rng = random.Random(seed)
    out, nxt = {}, {}
    for op in ("ADD", "SUB"):
        out[op], nxt[op] = {}, {}
        for state in (0, 1):
            out[op][state], nxt[op][state] = {}, {}
            for a in range(10):
                perm = list(range(10))
                rng.shuffle(perm)
                out[op][state][a] = perm
                step = [0] * 5 + [1] * 5
                rng.shuffle(step)
                nxt[op][state][a] = step
    return out, nxt


def run_fsm(op: str, a: int, b: int, out, nxt, upto: int):
    """Emit y_0..y_{upto-1} and return (digits, state after those positions).

    ``out`` may be None when only the propagated state is wanted.
    """
    da, db = digits_rev(a), digits_rev(b)
    state, ys = 0, []
    for k in range(upto):
        if out is not None:
            ys.append(out[op][state][da[k]][db[k]])
        state = nxt[op][state][da[k]][db[k]]
    return ys, state


# --------------------------------------------------- SUB p3 marginal matching

def sub_p3_cells(rows, nxt):
    """Frequency of each reachable (state, a3, b3) cell, over SUB rows."""
    cells = collections.Counter()
    for r in rows:
        _, state = run_fsm("SUB", r["a"], r["b"], None, nxt, 3)
        cells[(state, digits_rev(r["a"])[3], digits_rev(r["b"])[3])] += 1
    return cells


def fit_sub_p3_table(rows, nxt):
    """Assign one output digit per reachable cell to match the real SUB p3
    marginal. Deterministic: cells sorted by (-count, cell); digit ties go to the
    lowest digit."""
    cells = sub_p3_cells(rows, nxt)
    total = sum(cells.values())

    target = collections.Counter(int(answer_of(r)[3]) for r in rows)
    target = {k: v / total for k, v in target.items()}

    table, got = {}, collections.defaultdict(float)
    for cell, count in sorted(cells.items(), key=lambda kv: (-kv[1], kv[0])):
        digit = max(range(10), key=lambda d: (target.get(d, 0.0) - got[d], -d))
        table[cell] = digit
        got[digit] += count / total

    dev = max(abs(got[d] - target.get(d, 0.0)) for d in range(10))
    return table, target, dev, cells


def table_hash(table: dict) -> str:
    payload = json.dumps({str(k): v for k, v in sorted(table.items())},
                         sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def marginal_dev(rows, nxt, table) -> tuple[float, int]:
    """Deviation of the synthetic p3 marginal from THIS row set's own real p3
    marginal -- i.e. does the frozen table still match on data it was not fit to.
    Comparing against the frozen training target instead would measure something
    weaker (train/test sampling noise cancels rather than showing up)."""
    got, unseen, total = collections.defaultdict(float), 0, len(rows)
    real = collections.Counter()
    for r in rows:
        _, state = run_fsm("SUB", r["a"], r["b"], None, nxt, 3)
        cell = (state, digits_rev(r["a"])[3], digits_rev(r["b"])[3])
        if cell not in table:
            unseen += 1
        got[table.get(cell, 0)] += 1 / total
        real[int(answer_of(r)[3])] += 1 / total
    return max(abs(got[d] - real.get(d, 0.0)) for d in range(10)), unseen


# ------------------------------------------------------------ transformations

def structured_answer(row: dict, out, nxt, sub_p3) -> str:
    op, a, b = row["op"], row["a"], row["b"]
    if op == "ADD":
        ys, state = run_fsm("ADD", a, b, out, nxt, 4)
        ys.append(state)                       # p4 = final state bit
    elif op == "SUB":
        ys, state = run_fsm("SUB", a, b, out, nxt, 3)
        ys.append(sub_p3[(state, digits_rev(a)[3], digits_rev(b)[3])])
    else:
        raise ValueError(f"structured_answer called on {op}")
    return "".join(str(d) for d in ys)


def transform(rows, mode, out, nxt, sub_p3, rng=None):
    """Return new rows, same order, MUL untouched."""
    new = [dict(r) for r in rows]

    if mode == "structured":
        for r in new:
            if r["op"] == "MUL":
                continue
            ans = structured_answer(r, out, nxt, sub_p3)
            r["_original_result"] = r["result"]
            r["result"] = result_from_answer(ans)
            r["rendered"] = render_row(r, ans)

    elif mode == "shuffled":
        for op in ("ADD", "SUB"):
            idx = [i for i, r in enumerate(new) if r["op"] == op]
            answers = [answer_of(new[i]) for i in idx]

            # derangement on answer VALUE, not on index: a different row can
            # carry the same answer string.
            for attempt in range(1000):
                perm = list(answers)
                rng.shuffle(perm)
                if all(p != a for p, a in zip(perm, answers)):
                    break
            else:
                raise RuntimeError(f"could not derange {op} answers")

            for i, ans in zip(idx, perm):
                r = new[i]
                r["_original_result"] = r["result"]
                r["result"] = result_from_answer(ans)
                r["rendered"] = render_row(r, ans)
    else:
        raise ValueError(mode)

    return new


def audit(original, new, mode):
    """Every invariant the protocol requires, checked rather than assumed."""
    errs = []
    if len(original) != len(new):
        errs.append("row count changed")

    op_o = collections.Counter(r["op"] for r in original)
    op_n = collections.Counter(r["op"] for r in new)
    if op_o != op_n:
        errs.append(f"op counts changed: {op_o} -> {op_n}")

    n_same = 0
    for o, n in zip(original, new):
        if o["op"] != n["op"] or o["a"] != n["a"] or o["b"] != n["b"]:
            errs.append("row order or operands changed")
            break
        if o["rendered"].split("= ")[0] != n["rendered"].split("= ")[0]:
            errs.append("prompt changed")
            break

        ao, an = answer_of(o), answer_of(n)
        if len(ao) != len(an):
            errs.append(f"answer width changed for {o['op']}")
            break

        if o["op"] == "MUL":
            if json.dumps(o, sort_keys=True) != json.dumps(n, sort_keys=True):
                errs.append("MUL row was modified")
                break
        else:
            if an == ao:
                n_same += 1
            # result must reconstruct the rendered answer exactly
            if str(n["result"]).zfill(len(an))[::-1] != an:
                errs.append(f"result disagrees with rendered answer: {n['id']}")
                break
            if n.get("_original_result") != o["result"]:
                errs.append(f"_original_result not preserved: {n['id']}")
                break

    if mode == "shuffled" and n_same:
        errs.append(f"{n_same} shuffled answers equal their true answer")
    return errs, n_same


def per_position_marginal(rows, op, width):
    sel = [answer_of(r) for r in rows if r["op"] == op]
    n = len(sel)
    return [{str(d): round(sum(1 for a in sel if int(a[k]) == d) / n, 5)
             for d in range(10)} for k in range(width)]


# -------------------------------------------------------------------- driver

def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return h


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    real = [json.loads(l) for l in open(REAL_TRAIN)]
    sub_rows = [r for r in real if r["op"] == "SUB"]
    print(f"real train: {len(real)} rows  "
          f"{dict(collections.Counter(r['op'] for r in real))}")

    out, nxt = build_fsm()
    sub_p3, target, train_dev, cells = fit_sub_p3_table(sub_rows, nxt)

    held = [json.loads(l) for l in open(SUB_HELDOUT)]
    held_dev, unseen = marginal_dev(held, nxt, sub_p3)
    thash = table_hash(sub_p3)

    print(f"\nSUB p3 table: {len(sub_p3)} reachable cells of 200")
    print(f"  sha256[:16]        = {thash}   expect {EXPECT_TABLE_HASH}")
    print(f"  train  max|delta|  = {train_dev:.4f}   expect {EXPECT_TRAIN_DEV}")
    print(f"  heldout max|delta| = {held_dev:.4f}   expect {EXPECT_HELDOUT_DEV}")
    print(f"  unseen held-out cells = {unseen}")

    ok = (thash == EXPECT_TABLE_HASH
          and round(train_dev, 4) == EXPECT_TRAIN_DEV
          and round(held_dev, 4) == EXPECT_HELDOUT_DEV)
    if not ok:
        raise SystemExit(
            "ACCEPTANCE TEST FAILED -- the generator differs from the validated "
            "procedure. Stop and reconcile; do not re-tune the table."
        )
    print("  ACCEPTANCE TEST PASSED")

    manifest = {
        "synthetic_seed": SYNTHETIC_SEED,
        "shuffle_seed": SHUFFLE_SEED,
        "source": REAL_TRAIN,
        "source_sha256": hashlib.sha256(open(REAL_TRAIN, "rb").read()).hexdigest(),
        "sub_p3_table_sha256_16": thash,
        "sub_p3_reachable_cells": len(sub_p3),
        "sub_p3_unreachable_cells": 200 - len(sub_p3),
        "sub_p3_reachable_note": (
            "SUB enforces a>=b, which forces a3>=b3: only 55 of 100 digit pairs "
            "occur, x2 states = 110. The other 90 entries are reserved and never "
            "exercised -- not a gap to fill."
        ),
        "sub_p3_train_max_marginal_dev": round(train_dev, 6),
        "sub_p3_heldout_max_marginal_dev": round(held_dev, 6),
        "sub_p3_table": {str(k): v for k, v in sorted(sub_p3.items())},
        "tie_break_rules": {
            "cell_sort": "(-count, (state, a3, b3))",
            "digit_tie": "lowest digit wins",
        },
        "arms": {},
    }

    rng = random.Random(SHUFFLE_SEED)
    for mode in ("shuffled", "structured"):
        new = transform(real, mode, out, nxt, sub_p3, rng=rng)
        errs, n_same = audit(real, new, mode)
        path = os.path.join(OUT_DIR, f"A_exp_mul100_{mode}.jsonl")

        print(f"\n[{mode}]")
        if errs:
            for e in errs:
                print(f"  AUDIT FAIL: {e}")
            raise SystemExit(f"{mode} arm failed its audit")
        print("  audit: row count, op counts, row order, prompts, answer widths, "
              "MUL bytes, result<->rendered, _original_result  ALL OK")

        if os.path.exists(path):
            print(f"  REFUSING to overwrite {path}")
            continue
        sha = write_jsonl(new, path)
        print(f"  wrote {path}  sha256={sha[:16]}...")

        manifest["arms"][mode] = {
            "path": path,
            "sha256": sha,
            "rows": len(new),
            "op_counts": dict(collections.Counter(r["op"] for r in new)),
            "add_marginals": per_position_marginal(new, "ADD", 5),
            "sub_marginals": per_position_marginal(new, "SUB", 4),
        }

    manifest["real_add_marginals"] = per_position_marginal(real, "ADD", 5)
    manifest["real_sub_marginals"] = per_position_marginal(real, "SUB", 4)

    # preflight sets: synthetic targets on held-out ADD/SUB prompts
    for op, src in (("ADD", ADD_HELDOUT), ("SUB", SUB_HELDOUT)):
        rows = [json.loads(l) for l in open(src)]
        new = transform(rows, "structured", out, nxt, sub_p3)
        p = os.path.join(OUT_DIR, f"structured_{op.lower()}_test.jsonl")
        if os.path.exists(p):
            print(f"REFUSING to overwrite {p}")
            continue
        sha = write_jsonl(new, p)
        print(f"preflight {op}: wrote {p} ({len(new)} rows) sha256={sha[:16]}...")
        manifest.setdefault("preflight", {})[op] = dict(path=p, sha256=sha,
                                                        rows=len(new), source=src)

    mpath = os.path.join(OUT_DIR, "synthetic_aux_manifest.json")
    if os.path.exists(mpath):
        print(f"\nREFUSING to overwrite {mpath}")
    else:
        json.dump(manifest, open(mpath, "w"), indent=2)
        print(f"\nwrote {mpath}")


if __name__ == "__main__":
    main()
