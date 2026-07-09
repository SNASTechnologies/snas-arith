from __future__ import annotations

import argparse
import random
from pathlib import Path

from src.data_gen import Operation, make_example, write_jsonl


def all_operand_pairs(op: Operation, digit_width: int) -> list[tuple[int, int]]:
    max_operand = 10**digit_width - 1

    pairs: list[tuple[int, int]] = []

    for a in range(max_operand + 1):
        for b in range(max_operand + 1):
            if op == "SUB" and a < b:
                continue

            pairs.append((a, b))

    return pairs


def make_split_examples(
    *,
    pairs: list[tuple[int, int]],
    op: Operation,
    split: str,
    digit_width: int,
    reversed_digits: bool,
) -> list:
    examples = []

    for idx, (a, b) in enumerate(pairs):
        example = make_example(
            example_id=f"{split}_{op.lower()}_{idx:06d}",
            split=split,
            op=op,
            a=a,
            b=b,
            digit_width=digit_width,
            reversed_digits=reversed_digits,
        )

        examples.append(example)

    return examples


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--op", choices=["ADD", "SUB", "MUL"], required=True)
    parser.add_argument("--digit-width", type=int, required=True)
    parser.add_argument("--train-examples", type=int, required=True)
    parser.add_argument("--val-examples", type=int, required=True)
    parser.add_argument("--test-examples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normal-digits", action="store_true")

    args = parser.parse_args()

    reversed_digits = not args.normal_digits

    pairs = all_operand_pairs(args.op, args.digit_width)

    total_requested = (
        args.train_examples
        + args.val_examples
        + args.test_examples
    )

    if total_requested > len(pairs):
        raise ValueError(
            f"Requested {total_requested} examples, but only {len(pairs)} "
            f"unique examples exist for op={args.op}, digit_width={args.digit_width}."
        )

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    train_pairs = pairs[: args.train_examples]
    val_start = args.train_examples
    val_end = val_start + args.val_examples
    val_pairs = pairs[val_start:val_end]
    test_pairs = pairs[val_end: val_end + args.test_examples]

    train_examples = make_split_examples(
        pairs=train_pairs,
        op=args.op,
        split="train",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    val_examples = make_split_examples(
        pairs=val_pairs,
        op=args.op,
        split="val",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    test_examples = make_split_examples(
        pairs=test_pairs,
        op=args.op,
        split="test",
        digit_width=args.digit_width,
        reversed_digits=reversed_digits,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    op_lower = args.op.lower()

    train_path = args.output_dir / f"{op_lower}_train.jsonl"
    val_path = args.output_dir / f"{op_lower}_val.jsonl"
    test_path = args.output_dir / f"{op_lower}_test.jsonl"

    write_jsonl(train_examples, train_path)
    write_jsonl(val_examples, val_path)
    write_jsonl(test_examples, test_path)

    print(f"Total possible examples: {len(pairs)}")
    print(f"Wrote train: {len(train_examples)} examples to {train_path}")
    print(f"Wrote val:   {len(val_examples)} examples to {val_path}")
    print(f"Wrote test:  {len(test_examples)} examples to {test_path}")

    print()
    print("First train example:")
    print(train_examples[0].rendered)


if __name__ == "__main__":
    main()
