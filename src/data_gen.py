from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.tokenizer import eosToken


Operation = Literal["ADD", "SUB", "MUL"]

operations = ["ADD", "SUB", "MUL"]

idWidth = 6
maxAttemptsPerExample = 100
previewCount = 5


@dataclass(frozen=True)
class ArithmeticExample:
    id: str
    split: str
    op: Operation
    a: int
    b: int
    result: int
    digitWidth: int
    resultWidth: int
    reversedDigits: bool
    rendered: str

    def toRow(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "op": self.op,
            "a": self.a,
            "b": self.b,
            "result": self.result,
            "digit_width": self.digitWidth,
            "result_width": self.resultWidth,
            "reversed_digits": self.reversedDigits,
            "rendered": self.rendered,
        }


def maxOperandFor(digitWidth: int) -> int:
    return 10**digitWidth - 1


def makeExampleId(split: str, op: Operation, index: int, width: int = idWidth) -> str:
    return f"{split}_{op.lower()}_{index:0{width}d}"


def normalZeroPad(n: int, width: int) -> str:
    if n < 0:
        raise ValueError("normalZeroPad only supports nonnegative integers.")

    text = str(n).zfill(width)

    if len(text) > width:
        raise ValueError(f"Number {n} does not fit in width {width}.")

    return text


def reverseZeroPad(n: int, width: int) -> str:
    if n < 0:
        raise ValueError("reverseZeroPad only supports nonnegative integers.")

    return normalZeroPad(n, width)[::-1]


def renderNumber(n: int, width: int, reversedDigits: bool) -> str:
    if reversedDigits:
        return reverseZeroPad(n, width)

    return normalZeroPad(n, width)


def resultWidthFor(op: Operation, digitWidth: int) -> int:
    if op == "ADD":
        return digitWidth + 1
    if op == "SUB":
        return digitWidth
    if op == "MUL":
        return digitWidth * 2

    raise ValueError(f"Unknown operation: {op}")


def computeResult(op: Operation, a: int, b: int) -> int:
    if op == "ADD":
        return a + b
    if op == "SUB":
        return a - b
    if op == "MUL":
        return a * b

    raise ValueError(f"Unknown operation: {op}")


def makeExample(
    *,
    exampleId: str,
    split: str,
    op: Operation,
    a: int,
    b: int,
    digitWidth: int,
    reversedDigits: bool = True,
) -> ArithmeticExample:
    if op == "SUB" and a < b:
        raise ValueError("For now, subtraction examples require a >= b.")

    maxOperand = maxOperandFor(digitWidth)

    if not (0 <= a <= maxOperand):
        raise ValueError(f"a={a} is outside range 0..{maxOperand}")

    if not (0 <= b <= maxOperand):
        raise ValueError(f"b={b} is outside range 0..{maxOperand}")

    result = computeResult(op, a, b)
    resultWidth = resultWidthFor(op, digitWidth)

    aText = renderNumber(a, digitWidth, reversedDigits)
    bText = renderNumber(b, digitWidth, reversedDigits)
    resultText = renderNumber(result, resultWidth, reversedDigits)

    return ArithmeticExample(
        id=exampleId,
        split=split,
        op=op,
        a=a,
        b=b,
        result=result,
        digitWidth=digitWidth,
        resultWidth=resultWidth,
        reversedDigits=reversedDigits,
        rendered=f"{op} {aText} {bText} = {resultText}{eosToken}",
    )


def makeExamples(
    *,
    pairs: list[tuple[int, int]],
    op: Operation,
    split: str,
    digitWidth: int,
    reversedDigits: bool,
    width: int = idWidth,
) -> list[ArithmeticExample]:
    examples: list[ArithmeticExample] = []

    for index, (a, b) in enumerate(pairs):
        example = makeExample(
            exampleId=makeExampleId(split, op, index, width),
            split=split,
            op=op,
            a=a,
            b=b,
            digitWidth=digitWidth,
            reversedDigits=reversedDigits,
        )

        examples.append(example)

    return examples


def generateExamples(
    *,
    op: Operation,
    nExamples: int,
    digitWidth: int,
    split: str,
    seed: int,
    reversedDigits: bool = True,
    uniformSub: bool = False,
) -> list[ArithmeticExample]:
    rng = random.Random(seed)
    maxOperand = maxOperandFor(digitWidth)

    examples: list[ArithmeticExample] = []
    seen: set[tuple[Operation, int, int]] = set()

    attempts = 0
    maxAttempts = nExamples * maxAttemptsPerExample

    while len(examples) < nExamples:
        attempts += 1

        if attempts > maxAttempts:
            raise RuntimeError(
                f"Could not generate {nExamples} unique examples. "
                f"Try using a larger digit_width."
            )

        a = rng.randint(0, maxOperand)
        b = rng.randint(0, maxOperand)

        if op == "SUB" and a < b:
            if uniformSub:
                continue

            a, b = b, a

        key = (op, a, b)
        if key in seen:
            continue

        seen.add(key)

        example = makeExample(
            exampleId=makeExampleId(split, op, len(examples)),
            split=split,
            op=op,
            a=a,
            b=b,
            digitWidth=digitWidth,
            reversedDigits=reversedDigits,
        )

        examples.append(example)

    return examples


def writeJsonl(examples: list[ArithmeticExample], outputPath: Path) -> None:
    outputPath.parent.mkdir(parents=True, exist_ok=True)

    with outputPath.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example.toRow()) + "\n")


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--op", choices=operations, required=True)
    parser.add_argument("--n-examples", type=int, required=True)
    parser.add_argument("--digit-width", type=int, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normal-digits", action="store_true")

    parser.add_argument(
        "--uniform-sub",
        action="store_true",
        help="Redraw SUB pairs with a < b instead of swapping them.",
    )

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    examples = generateExamples(
        op=args.op,
        nExamples=args.n_examples,
        digitWidth=args.digit_width,
        split=args.split,
        seed=args.seed,
        reversedDigits=not args.normal_digits,
        uniformSub=args.uniform_sub,
    )

    writeJsonl(examples, args.output)

    print(f"Wrote {len(examples)} examples to {args.output}")
    print(f"First {previewCount} examples:")

    for example in examples[:previewCount]:
        print(example.rendered)


if __name__ == "__main__":
    main()
