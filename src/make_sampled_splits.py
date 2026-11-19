from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from src.data_gen import (
    ArithmeticExample,
    Operation,
    makeExamples,
    maxOperandFor,
    operations,
    writeJsonl,
)


idWidth = 8
maxAttemptsPerExample = 1000
hashChunkSize = 1024 * 1024
evalFirstOrder = ["val", "test", "train"]


def sha256File(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(hashChunkSize), b""):
            digest.update(chunk)

    return digest.hexdigest()


def samplePair(
    *,
    op: Operation,
    maxOperand: int,
    rng: random.Random,
) -> tuple[int, int]:
    while True:
        a = rng.randint(0, maxOperand)
        b = rng.randint(0, maxOperand)

        if op == "SUB" and a < b:
            continue

        return a, b


def sampleUniquePairs(
    *,
    op: Operation,
    digitWidth: int,
    nExamples: int,
    seen: set[tuple[str, int, int]],
    rng: random.Random,
) -> list[tuple[int, int]]:
    maxOperand = maxOperandFor(digitWidth)

    pairs: list[tuple[int, int]] = []

    attempts = 0
    maxAttempts = nExamples * maxAttemptsPerExample

    while len(pairs) < nExamples:
        attempts += 1

        if attempts > maxAttempts:
            raise RuntimeError(
                f"Could not sample {nExamples} unique examples for "
                f"op={op}, digit_width={digitWidth}. "
                f"Try a larger digit_width or fewer examples."
            )

        a, b = samplePair(op=op, maxOperand=maxOperand, rng=rng)
        key = (op, a, b)

        if key in seen:
            continue

        seen.add(key)
        pairs.append((a, b))

    return pairs


def writeManifest(
    *,
    manifestPath: Path,
    outputFiles: dict[str, Path],
    op: Operation,
    digitWidth: int,
    splitSizes: dict[str, int],
    seed: int,
    reversedDigits: bool,
    evalSplitsFirst: bool,
) -> None:
    manifest = {
        "op": op,
        "digit_width": digitWidth,
        "train_examples": splitSizes["train"],
        "val_examples": splitSizes["val"],
        "test_examples": splitSizes["test"],
        "seed": seed,
        "reversed_digits": reversedDigits,
        "files": {},
    }

    for split, path in outputFiles.items():
        manifest["files"][split] = {
            "path": str(path),
            "sha256": sha256File(path),
        }

    if evalSplitsFirst:
        manifest["eval_splits_first"] = True

    manifestPath.parent.mkdir(parents=True, exist_ok=True)

    with manifestPath.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample disjoint arithmetic train/val/test JSONL splits."
    )

    parser.add_argument("--op", choices=operations, required=True)
    parser.add_argument("--digit-width", type=int, required=True)
    parser.add_argument("--train-examples", type=int, required=True)
    parser.add_argument("--val-examples", type=int, required=True)
    parser.add_argument("--test-examples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normal-digits", action="store_true")

    parser.add_argument(
        "--eval-splits-first",
        action="store_true",
        help=(
            "Sample val and test before train, "
            "so they stay the same when --train-examples changes."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    op: Operation = args.op
    reversedDigits = not args.normal_digits

    splitSizes = {
        "train": args.train_examples,
        "val": args.val_examples,
        "test": args.test_examples,
    }

    if any(size < 0 for size in splitSizes.values()):
        raise ValueError("Split sizes must be nonnegative.")

    splitOrder = evalFirstOrder if args.eval_splits_first else list(splitSizes)

    rng = random.Random(args.seed)
    seen: set[tuple[str, int, int]] = set()

    examplesBySplit: dict[str, list[ArithmeticExample]] = {}

    for split in splitOrder:
        pairs = sampleUniquePairs(
            op=op,
            digitWidth=args.digit_width,
            nExamples=splitSizes[split],
            seen=seen,
            rng=rng,
        )

        examplesBySplit[split] = makeExamples(
            pairs=pairs,
            op=op,
            split=split,
            digitWidth=args.digit_width,
            reversedDigits=reversedDigits,
            width=idWidth,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    outputFiles: dict[str, Path] = {}

    for split in splitSizes:
        path = args.output_dir / f"{op.lower()}_{split}.jsonl"
        writeJsonl(examplesBySplit[split], path)
        outputFiles[split] = path

    manifestPath = args.output_dir / f"{op.lower()}_manifest.json"

    writeManifest(
        manifestPath=manifestPath,
        outputFiles=outputFiles,
        op=op,
        digitWidth=args.digit_width,
        splitSizes=splitSizes,
        seed=args.seed,
        reversedDigits=reversedDigits,
        evalSplitsFirst=args.eval_splits_first,
    )

    opCounts = Counter(
        example.op for examples in examplesBySplit.values() for example in examples
    )

    for split in splitSizes:
        label = f"{split}:"
        count = len(examplesBySplit[split])
        print(f"Wrote {label:<6} {count} examples to {outputFiles[split]}")

    print(f"Wrote manifest to {manifestPath}")
    print(f"Operation counts: {dict(opCounts)}")

    if examplesBySplit["train"]:
        print()
        print("First train example:")
        print(examplesBySplit["train"][0].rendered)


if __name__ == "__main__":
    main()
