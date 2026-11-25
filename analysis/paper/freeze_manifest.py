"""Freeze the data and checkpoint inventory for Paper 1.

Produces two machine-readable manifests:

  provenance/paper_data_manifest.json
      every dataset: rows, op counts, unique pairs/products, digit width,
      SHA-256, generation seed and parent hashes where a manifest records them,
      and the leakage-audit result where splits exist.

  provenance/checkpoint_inventory.json
      every checkpoint: SHA-256, run, seed, step, best/final status, model
      config, optimiser arguments, and the SHA-256 of the train and validation
      corpora it was trained on.

Both are idempotent and safe to re-run, and refuse to drop files from an existing
record unless --force is given. Hashing ~780 MB of checkpoints takes a
couple of minutes; --skip-hash omits checkpoint content hashes for a fast pass
(written to repro_logs/; the recorded inventory is never replaced).

Usage: python -m analysis.paper.freeze_manifest [--skip-hash] [--force]
"""
from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import re
import sys

OUT = "provenance"
FORCE = "--force" in sys.argv     # allow recording fewer files than the existing record


def sha(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def rows_of(p):
    return [json.loads(l) for l in open(p) if l.strip()]


# ---------------------------------------------------------------- data

def data_manifest():
    # generation seeds / parent hashes recorded by the original manifests
    recorded = {}
    for m in glob.glob("**/*manifest*.json", recursive=True):
        try:
            d = json.load(open(m))
        except Exception:
            continue
        for k, v in (d.get("files") or {}).items():
            if isinstance(v, dict) and v.get("path"):
                recorded[v["path"]] = {"manifest": m, "seed": d.get("seed"),
                                       "recorded_sha256": v.get("sha256")}
        if d.get("output"):
            recorded[d["output"]] = {
                "manifest": m, "seed": d.get("seed"),
                "recorded_sha256": d.get("output_sha256"),
                "parents": [{"path": s.get("path"), "sha256": s.get("sha256"),
                             "taken": s.get("taken_rows")} for s in d.get("sources", [])],
                "shuffle": d.get("shuffle"), "repeat_if_needed": d.get("repeat_if_needed")}
        for extra in ("synthetic_seed", "shuffle_seed"):
            if extra in d:
                for arm in (d.get("arms") or {}).values():
                    if arm.get("path"):
                        recorded[arm["path"]] = {
                            "manifest": m, "seed": d.get(extra),
                            "synthetic_seed": d.get("synthetic_seed"),
                            "shuffle_seed": d.get("shuffle_seed"),
                            "recorded_sha256": arm.get("sha256"),
                            "parents": [{"path": d.get("source"),
                                         "sha256": d.get("source_sha256")}],
                            "sub_p3_table_sha256_16": d.get("sub_p3_table_sha256_16")}

    files = sorted(glob.glob("data/**/*.jsonl", recursive=True))
    entries = {}
    for f in files:
        r = rows_of(f)
        ops = {}
        for x in r:
            ops[x["op"]] = ops.get(x["op"], 0) + 1
        actual = sha(f)
        rec = recorded.get(f, {})
        entries[f] = {
            "rows": len(r),
            "op_counts": ops,
            "unique_operand_pairs": len({(x["op"], x["a"], x["b"]) for x in r}),
            "unique_products": len({(x["op"], x["result"]) for x in r}),
            "digit_width": r[0].get("digit_width"),
            "reversed_digits": r[0].get("reversed_digits"),
            "sha256": actual,
            "generation_seed": rec.get("seed"),
            "synthetic_seed": rec.get("synthetic_seed"),
            "shuffle_seed": rec.get("shuffle_seed"),
            "declaring_manifest": rec.get("manifest"),
            "hash_matches_manifest": (None if not rec.get("recorded_sha256")
                                     else rec["recorded_sha256"] == actual),
            "parents": rec.get("parents"),
        }

    # leakage audit per split family
    groups = {}
    for f in files:
        m = re.search(r"_(train|val|test)\.jsonl$", f)
        if m:
            groups.setdefault(os.path.dirname(f), {})[m.group(1)] = f
    leak = {}
    for d, sp in sorted(groups.items()):
        sets = {k: (set(), set()) for k in sp}
        for k, f in sp.items():
            r = rows_of(f)
            sets[k] = ({(x["op"], x["a"], x["b"]) for x in r},
                       {(x["op"], x["result"]) for x in r})
        res = {}
        for a, b in itertools.combinations(sorted(sp), 2):
            (pa, qa), (pb, qb) = sets[a], sets[b]
            n = min(len(pa), len(pb)) or 1
            res[f"{a}/{b}"] = {
                "ordered": len(pa & pb), "ordered_pct": 100 * len(pa & pb) / n,
                "commuted": len({(o, y, x) for o, x, y in pa} & pb),
                "commuted_pct": 100 * len({(o, y, x) for o, x, y in pa} & pb) / n,
                "product": len(qa & qb), "product_pct": 100 * len(qa & qb) / n}
        leak[d] = res

    out = {"note": "Every dataset used or produced by the project. Keys are repo-relative "
                   "paths. Leakage is keyed on (op, a, b) and (op, result).",
           "datasets": entries, "leakage_audit": leak}
    old = f"{OUT}/paper_data_manifest.json"
    recorded = json.load(open(old)).get("datasets", {}) if os.path.exists(old) else {}
    dropped = sorted(set(recorded) - set(entries))
    if dropped and not FORCE:                 # e.g. a fresh clone before `reproduce.py data`
        print(f"  REFUSING to write {old}: {len(dropped)} recorded datasets are not on disk "
              f"(e.g. {dropped[:3]}); run `python reproduce.py data` first, or pass --force")
        sys.exit(1)
    bad = [k for k, v in entries.items() if v["hash_matches_manifest"] is False]
    if bad:                                   # never record a file that fails its own manifest
        print(f"  REFUSING to write {OUT}/paper_data_manifest.json: {len(bad)} datasets differ "
              f"from the hash their manifest declares: {bad[:5]}")
        sys.exit(1)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/paper_data_manifest.json", "w"), indent=1, sort_keys=True)
    print(f"  datasets: {len(entries)}   split families audited: {len(leak)}")
    print(f"  hash mismatches vs declaring manifest: {len(bad)}{bad[:3]}")
    return out


# --------------------------------------------------------- checkpoints

def checkpoint_inventory(skip_hash=False):
    import torch
    cks = sorted(glob.glob("runs/*/*.pt"))
    data_sha = {}

    def dsha(p):
        if not p:
            return None
        p = str(p)
        if p not in data_sha:
            data_sha[p] = sha(p) if os.path.exists(p) else None
        return data_sha[p]

    inv = {}
    for i, f in enumerate(cks):
        c = torch.load(f, map_location="cpu", weights_only=False)
        a = c.get("args", {}) or {}
        run = os.path.basename(os.path.dirname(f))
        kind = os.path.basename(f).replace(".pt", "")
        inv[f] = {
            "run": run,
            "checkpoint_kind": ("best" if kind == "best" else
                                "final" if kind == "final" else "periodic"),
            "step": c.get("step"),
            "seed": a.get("seed"),
            "val_loss": c.get("val_loss"),
            "best_val_loss": c.get("best_val_loss"),
            "model_config": c.get("model_config"),
            "optimizer_args": {k: a.get(k) for k in
                               ("learning_rate", "weight_decay", "grad_clip",
                                "batch_size", "max_steps", "eval_every", "num_workers")},
            "train_path": str(a.get("train_path")) if a.get("train_path") else None,
            "val_path": str(a.get("val_path")) if a.get("val_path") else None,
            "train_sha256": dsha(a.get("train_path")),
            "val_sha256": dsha(a.get("val_path")),
            "tokenizer_ok": c.get("token_to_id") is not None,
            "checkpoint_sha256": None if skip_hash else sha(f),
        }
        if (i + 1) % 60 == 0:
            print(f"    ...{i + 1}/{len(cks)}")
    old = f"{OUT}/checkpoint_inventory.json"
    recorded = json.load(open(old)).get("checkpoints", {}) if os.path.exists(old) else {}
    dropped = sorted(set(recorded) - set(inv))
    if dropped and not skip_hash and not FORCE:
        print(f"  REFUSING to write {old}: {len(dropped)} recorded checkpoints are not on disk "
              f"(e.g. {dropped[:3]}); place the archived checkpoints under runs/ first, or pass --force")
        sys.exit(1)
    # --skip-hash is a quick look; it must never replace the recorded hashes
    target = ("repro_logs/checkpoint_inventory_unhashed.json" if skip_hash
              else f"{OUT}/checkpoint_inventory.json")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    json.dump({"note": "Every checkpoint on disk with its provenance. checkpoint_sha256 "
                       "is null if generated with --skip-hash.",
               "checkpoints": inv},
              open(target, "w"), indent=1, sort_keys=True)
    if skip_hash:
        print(f"  --skip-hash: wrote {target}; {OUT}/checkpoint_inventory.json left unchanged")
    kinds = {}
    for v in inv.values():
        kinds[v["checkpoint_kind"]] = kinds.get(v["checkpoint_kind"], 0) + 1
    print(f"  checkpoints: {len(inv)}  {kinds}")
    print(f"  distinct training corpora referenced: "
          f"{len({v['train_sha256'] for v in inv.values() if v['train_sha256']})}")
    missing = [k for k, v in inv.items() if v["train_path"] and not v["train_sha256"]]
    print(f"  checkpoints whose training corpus is missing from disk: {len(missing)}")
    if missing:
        for m in missing[:5]:
            print(f"    {m} -> {inv[m]['train_path']}")
    return inv


def main():
    skip = "--skip-hash" in sys.argv
    print("data manifest")
    data_manifest()
    print("checkpoint inventory" + ("  (skipping content hashes)" if skip else ""))
    checkpoint_inventory(skip)


if __name__ == "__main__":
    main()
