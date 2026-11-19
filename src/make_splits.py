from __future__ import annotations

import argparse
import random
from pathlib import Path

from src.data_gen import (
    ArithmeticExample,
    Operation,
    makeExamples,
    maxOperandFor,
    operations,
    writeJsonl,
)


evalFirstOrder = ["val", "test", "train"]


def allOperandPairs(op: Operation, digitWidth: int) -> list[tuple[int, int]]:
    maxOperand = maxOperandFor(digitWidth)

    pairs: list[tuple[int, int]] = []

    for a in range(maxOperand + 1):
        for b in range(maxOperand + 1):
            if op == "SUB" and a < b:
                continue

            pairs.append((a, b))

    return pairs


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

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
            "Take val and test before train, "
            "so they stay the same when --train-examples changes."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    reversedDigits = not args.normal_digits
    pairs = allOperandPairs(args.op, args.digit_width)

    splitSizes = {
        "train": args.train_examples,
        "val": args.val_examples,
        "test": args.test_examples,
    }

    if any(size < 0 for size in splitSizes.values()):
        raise ValueError("Split sizes must be nonnegative.")

    totalRequested = sum(splitSizes.values())

    if totalRequested > len(pairs):
        raise ValueError(
            f"Requested {totalRequested} examples, but only {len(pairs)} "
            f"unique examples exist for op={args.op}, digit_width={args.digit_width}."
        )

    random.Random(args.seed).shuffle(pairs)

    splitOrder = evalFirstOrder if args.eval_splits_first else list(splitSizes)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    examplesBySplit: dict[str, list[ArithmeticExample]] = {}
    pathsBySplit: dict[str, Path] = {}

    start = 0
    for split in splitOrder:
        size = splitSizes[split]

        examples = makeExamples(
            pairs=pairs[start : start + size],
            op=args.op,
            split=split,
            digitWidth=args.digit_width,
            reversedDigits=reversedDigits,
        )

        path = args.output_dir / f"{args.op.lower()}_{split}.jsonl"
        writeJsonl(examples, path)

        examplesBySplit[split] = examples
        pathsBySplit[split] = path
        start += size

    print(f"Total possible examples: {len(pairs)}")

    for split in splitSizes:
        label = f"{split}:"
        count = len(examplesBySplit[split])
        print(f"Wrote {label:<6} {count} examples to {pathsBySplit[split]}")

    if examplesBySplit["train"]:
        print()
        print("First train example:")
        print(examplesBySplit["train"][0].rendered)


if __name__ == "__main__":
    main()
