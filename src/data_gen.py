from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


Operation = Literal["ADD", "SUB", "MUL"]


@dataclass(frozen=True)
class ArithmeticExample:
    id: str
    split: str
    op: Operation
    a: int
    b: int
    result: int
    digit_width: int
    result_width: int
    reversed_digits: bool
    rendered: str


def reverse_zero_pad(n: int, width: int) -> str:
    """
    Convert an integer to a zero-padded string, then reverse the digits.

    Example:
        reverse_zero_pad(37, 4) -> "7300"
    """
    if n < 0:
        raise ValueError("reverse_zero_pad only supports nonnegative integers.")

    s = str(n).zfill(width)

    if len(s) > width:
        raise ValueError(f"Number {n} does not fit in width {width}.")

    return s[::-1]


def normal_zero_pad(n: int, width: int) -> str:
    if n < 0:
        raise ValueError("normal_zero_pad only supports nonnegative integers.")

    s = str(n).zfill(width)

    if len(s) > width:
        raise ValueError(f"Number {n} does not fit in width {width}.")

    return s


def render_number(n: int, width: int, reversed_digits: bool) -> str:
    if reversed_digits:
        return reverse_zero_pad(n, width)
    return normal_zero_pad(n, width)


def result_width_for(op: Operation, digit_width: int) -> int:
    if op == "ADD":
        return digit_width + 1
    if op == "SUB":
        return digit_width
    if op == "MUL":
        return digit_width * 2
    raise ValueError(f"Unknown operation: {op}")


def compute_result(op: Operation, a: int, b: int) -> int:
    if op == "ADD":
        return a + b
    if op == "SUB":
        return a - b
    if op == "MUL":
        return a * b
    raise ValueError(f"Unknown operation: {op}")


def make_example(
    *,
    example_id: str,
    split: str,
    op: Operation,
    a: int,
    b: int,
    digit_width: int,
    reversed_digits: bool = True,
) -> ArithmeticExample:
    if op == "SUB" and a < b:
        raise ValueError("For now, subtraction examples require a >= b.")

    max_operand = 10**digit_width - 1

    if not (0 <= a <= max_operand):
        raise ValueError(f"a={a} is outside range 0..{max_operand}")

    if not (0 <= b <= max_operand):
        raise ValueError(f"b={b} is outside range 0..{max_operand}")

    result = compute_result(op, a, b)
    result_width = result_width_for(op, digit_width)

    a_str = render_number(a, digit_width, reversed_digits)
    b_str = render_number(b, digit_width, reversed_digits)
    result_str = render_number(result, result_width, reversed_digits)

    rendered = f"{op} {a_str} {b_str} = {result_str}<EOS>"

    return ArithmeticExample(
        id=example_id,
        split=split,
        op=op,
        a=a,
        b=b,
        result=result,
        digit_width=digit_width,
        result_width=result_width,
        reversed_digits=reversed_digits,
        rendered=rendered,
    )


def generate_examples(
    *,
    op: Operation,
    n_examples: int,
    digit_width: int,
    split: str,
    seed: int,
    reversed_digits: bool = True,
) -> list[ArithmeticExample]:
    rng = random.Random(seed)
    max_operand = 10**digit_width - 1

    examples: list[ArithmeticExample] = []
    seen: set[tuple[Operation, int, int]] = set()

    attempts = 0
    max_attempts = n_examples * 100

    while len(examples) < n_examples:
        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not generate {n_examples} unique examples. "
                f"Try using a larger digit_width."
            )

        a = rng.randint(0, max_operand)
        b = rng.randint(0, max_operand)

        if op == "SUB" and a < b:
            a, b = b, a

        key = (op, a, b)
        if key in seen:
            continue

        seen.add(key)

        example = make_example(
            example_id=f"{split}_{op.lower()}_{len(examples):06d}",
            split=split,
            op=op,
            a=a,
            b=b,
            digit_width=digit_width,
            reversed_digits=reversed_digits,
        )

        examples.append(example)

    return examples


def write_jsonl(examples: list[ArithmeticExample], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", choices=["ADD", "SUB", "MUL"], required=True)
    parser.add_argument("--n-examples", type=int, required=True)
    parser.add_argument("--digit-width", type=int, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normal-digits", action="store_true")

    args = parser.parse_args()

    examples = generate_examples(
        op=args.op,
        n_examples=args.n_examples,
        digit_width=args.digit_width,
        split=args.split,
        seed=args.seed,
        reversed_digits=not args.normal_digits,
    )

    write_jsonl(examples, args.output)

    print(f"Wrote {len(examples)} examples to {args.output}")
    print("First 5 examples:")
    for ex in examples[:5]:
        print(ex.rendered)


if __name__ == "__main__":
    main()
