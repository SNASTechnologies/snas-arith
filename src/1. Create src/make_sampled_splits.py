from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from src.data_gen import Operation, make_example, write_jsonl


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def sample_pair(
    *,
    op: Operation,
    max_operand: int,
    rng: random.Random,
) -> tuple[int, int]:
    while True:
        a = rng.randint(0, max_operand)
        b = rng.randint(0, max_operand)

        if op == "SUB" and a < b:
            continue

        return a, b


def sample_unique_pairs(
    *,
    op: Operation,
    digit_width: int,
    n_examples: int,
    seen: set[tuple[str, int, int]],
    rng: random.Random,
) -> list[tuple[int, int]]:
    max_operand = 10**digit_width - 1

    pairs: list[tuple[int, int]] = []

    attempts = 0
    max_attempts = n_examples * 1000

    while len(pairs) < n_examples:
        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not sample {n_examples} unique examples for "
                f"op={op}, digit_width={digit_width}. "
                f"Try a larger digit_width or fewer examples."
            )

        a, b = sample_pair(
            op=op,
            max_operand=max_operand,
            rng=rng,
        )

        key = (op, a, b)

        if key in seen:
            continue

        seen.add(key)
        pairs.append((a, b))

    return pairs


def make_examples(
    *,
    pairs: list[tuple[int, int]],
    op: Operation,
    split: str,
    digit_width: int,
    reversed_digits: bool,
) -> list:
    examples = []

    for idx, (a, b) in enumerate(pairs):
        examples.append(
            make_example(
                example_id=f"{split}_{op.lower()}_{idx:08d}",
                split=split,
                op=op,
                a=a,
                b=b,
                digit_width=digit_width,
                reversed_digits=reversed_digits,
            )
        )

    return examples


def write_manifest(
    *,
    manifest_path: Path,
    output_files: dict[str, Path],
    op: Operation,
    digit_width: int,
    train_examples: int,
    val_examples: int,
    test_examples: int,
    seed: int,
    reversed_digits: bool,
) -> None:
    manifest = {
        "op": op,
        "digit_width": digit_width,
        "train_examples": train_examples,
        "val_examples": val_examples,
        "test_examples": test_examples,
        "seed": seed,
        "reversed_digits": reversed_digits,
        "files": {},
    }

    for split, path in output_files.items():
        manifest["files"][split] = {
            "path": str(path),
            "sha256": sha256_file(path),
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample disjoint arithmetic train/val/test JSONL splits."
    )

    parser.add_argument("--op", choices=["ADD", "SUB", "MUL"], required=True)
    parser.add_argument("--digit-width", type=int, required=True)
    parser.add_argument("--train-examples", type=int, required=True)
    parser.add_argument("--val-examples", type=int, required=True)
    parser.add_argument("--test-examples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normal-digits", action="store_true")

    args = parser.parse_args()

    op: Operation = args.op
    reversed_digits = not args.normal_digits

    rng = random.Random(args.seed)
    seen: set[tuple[str, int, int]] = set()

    train_pairs = sample_unique_pairs(
        op=op,
        digit_width=args.digit_width,
        n_examples=args.train_examples,
        seen=seen,
        rng=rng,
    )

    val_pairs = sample_unique_pairs(
        op=op,
        digit_width=args.digit_width,
        n_examples=args.val_examples,
        seen=seen,
        rng=rng,
    )

    test_pairs = sample_unique_pairs(
        op=op,
        digit_width=args.digit_width,
        n_examples=args.test_examples,
        seen=seen,
        rng=rng,
    )

    train_examples = make_examples(
        pairs=train_pairs,
        op=op,
        split="train",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    val_examples = make_examples(
        pairs=val_pairs,
        op=op,
        split="val",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    test_examples = make_examples(
        pairs=test_pairs,
        op=op,
        split="test",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    op_lower = op.lower()

    train_path = args.output_dir / f"{op_lower}_train.jsonl"
    val_path = args.output_dir / f"{op_lower}_val.jsonl"
    test_path = args.output_dir / f"{op_lower}_test.jsonl"
    manifest_path = args.output_dir / f"{op_lower}_manifest.json"

    write_jsonl(train_examples, train_path)
    write_jsonl(val_examples, val_path)
    write_jsonl(test_examples, test_path)

    output_files = {
        "train": train_path,
        "val": val_path,
        "test": test_path,
    }

    write_manifest(
        manifest_path=manifest_path,
        output_files=output_files,
        op=op,
        digit_width=args.digit_width,
        train_examples=args.train_examples,
        val_examples=args.val_examples,
        test_examples=args.test_examples,
        seed=args.seed,
        reversed_digits=reversed_digits,
    )

    op_counts = Counter(ex.op for ex in train_examples + val_examples + test_examples)

    print(f"Wrote train: {len(train_examples)} examples to {train_path}")
    print(f"Wrote val:   {len(val_examples)} examples to {val_path}")
    print(f"Wrote test:  {len(test_examples)} examples to {test_path}")
    print(f"Wrote manifest to {manifest_path}")
    print(f"Operation counts: {dict(op_counts)}")
    print()
    print("First train example:")
    print(train_examples[0].rendered)


if __name__ == "__main__":
    main()
