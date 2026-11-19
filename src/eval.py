from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer, digitTokens


answerMarker = "= "
unknownOperation = "UNKNOWN"
defaultMaxNewTokens = 16


def newOperationStats() -> dict[str, int]:
    return {
        "examples": 0,
        "exact_correct": 0,
        "eos_count": 0,
        "digit_correct": 0,
        "digit_total": 0,
        "digit_only_count": 0,
        "correct_length_count": 0,
    }


def growTo(values: list[int], length: int) -> None:
    while len(values) < length:
        values.append(0)


def tokenAt(ids: list[int], position: int) -> int | None:
    if position < len(ids):
        return ids[position]

    return None


@dataclass
class Tally:
    exactCorrect: int = 0
    eosCount: int = 0
    digitOnlyCount: int = 0
    correctLengthCount: int = 0
    numericParseCount: int = 0

    correctDigits: int = 0
    expectedDigits: int = 0

    tokenErrors: list[float] = field(default_factory=list)
    normalizedTokenErrors: list[float] = field(default_factory=list)
    absoluteNumericErrors: list[float] = field(default_factory=list)
    logNumericErrors: list[float] = field(default_factory=list)

    positionCorrect: list[int] = field(default_factory=list)
    positionTotal: list[int] = field(default_factory=list)

    prefixCorrect: list[int] = field(default_factory=list)
    prefixTotal: list[int] = field(default_factory=list)

    operations: dict[str, dict[str, int]] = field(
        default_factory=lambda: defaultdict(newOperationStats)
    )

    def addOutcome(
        self,
        operation: str,
        isExact: bool,
        hasEos: bool,
        isDigitOnly: bool,
        hasCorrectLength: bool,
    ) -> None:
        self.exactCorrect += int(isExact)
        self.eosCount += int(hasEos)
        self.digitOnlyCount += int(isDigitOnly)
        self.correctLengthCount += int(hasCorrectLength)

        stats = self.operations[operation]
        stats["examples"] += 1
        stats["exact_correct"] += int(isExact)
        stats["eos_count"] += int(hasEos)
        stats["digit_only_count"] += int(isDigitOnly)
        stats["correct_length_count"] += int(hasCorrectLength)

    def addDigitPositions(
        self,
        operation: str,
        expectedIds: list[int],
        predictedIds: list[int],
    ) -> int:
        growTo(self.positionCorrect, len(expectedIds))
        growTo(self.positionTotal, len(expectedIds))

        stats = self.operations[operation]
        correct = 0

        for position, expectedId in enumerate(expectedIds):
            self.positionTotal[position] += 1
            self.expectedDigits += 1
            stats["digit_total"] += 1

            if tokenAt(predictedIds, position) == expectedId:
                self.positionCorrect[position] += 1
                self.correctDigits += 1
                stats["digit_correct"] += 1
                correct += 1

        return correct

    def addPrefixes(self, expectedIds: list[int], predictedIds: list[int]) -> None:
        growTo(self.prefixCorrect, len(expectedIds))
        growTo(self.prefixTotal, len(expectedIds))

        for length in range(1, len(expectedIds) + 1):
            self.prefixTotal[length - 1] += 1

            if (
                len(predictedIds) >= length
                and predictedIds[:length] == expectedIds[:length]
            ):
                self.prefixCorrect[length - 1] += 1

    def addTokenErrors(self, expectedIds: list[int], predictedIds: list[int]) -> None:
        errors = tokenErrorCount(expectedIds, predictedIds)
        length = max(len(expectedIds), len(predictedIds), 1)

        self.tokenErrors.append(float(errors))
        self.normalizedTokenErrors.append(errors / length)

    def addNumericError(self, expectedValue: int, predictedValue: int) -> None:
        absoluteError = abs(predictedValue - expectedValue)

        self.numericParseCount += 1
        self.absoluteNumericErrors.append(float(absoluteError))
        self.logNumericErrors.append(math.log10(1.0 + absoluteError))


def loadJsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for lineNumber, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {lineNumber}"
                ) from error

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def splitPromptAndAnswer(rendered: str) -> tuple[str, str]:
    if answerMarker not in rendered:
        raise ValueError(
            f"Could not find {answerMarker!r} in rendered text: {rendered}"
        )

    left, answer = rendered.split(answerMarker, maxsplit=1)

    return left + answerMarker, answer


@torch.no_grad()
def generateAnswer(
    *,
    model: TinyDecoderOnlyTransformer,
    tokenizer: ArithmeticTokenizer,
    prompt: str,
    device: torch.device,
    maxNewTokens: int,
) -> tuple[str, list[int]]:
    model.eval()

    promptIds = tokenizer.encode(prompt, addBos=True)
    inputIds = torch.tensor([promptIds], dtype=torch.long, device=device)

    generatedIds: list[int] = []

    for _ in range(maxNewTokens):
        if inputIds.shape[1] > model.config.maxSeqLen:
            break

        attentionMask = torch.ones_like(inputIds, dtype=torch.bool)
        logits = model(inputIds, attentionMask=attentionMask)

        nextId = int(torch.argmax(logits[0, -1]).item())
        generatedIds.append(nextId)

        nextToken = torch.tensor([[nextId]], dtype=torch.long, device=device)
        inputIds = torch.cat([inputIds, nextToken], dim=1)

        if nextId == tokenizer.eosId:
            break

    return tokenizer.decode(generatedIds), generatedIds


def loadCheckpoint(checkpointPath: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(checkpointPath, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpointPath, map_location=device)


def removeEosToken(tokenIds: list[int], eosId: int) -> tuple[list[int], bool]:
    if eosId not in tokenIds:
        return list(tokenIds), False

    return tokenIds[: tokenIds.index(eosId)], True


def tokenErrorCount(expectedIds: list[int], predictedIds: list[int]) -> int:
    errors = 0

    for position in range(max(len(expectedIds), len(predictedIds))):
        if tokenAt(expectedIds, position) != tokenAt(predictedIds, position):
            errors += 1

    return errors


def digitTokensToString(tokenIds: list[int], tokenizer: ArithmeticTokenizer) -> str:
    return "".join(tokenizer.idToToken[tokenId] for tokenId in tokenIds)


def arithmeticDigitsToInt(digitString: str, *, reversedDigits: bool) -> int:
    if not digitString:
        raise ValueError("Cannot parse an empty digit string.")

    if not digitString.isdigit():
        raise ValueError(f"Not a digit-only string: {digitString!r}")

    if reversedDigits:
        digitString = digitString[::-1]

    return int(digitString)


def safeMean(values: list[float]) -> float | None:
    if not values:
        return None

    return float(statistics.fmean(values))


def safeMedian(values: list[float]) -> float | None:
    if not values:
        return None

    return float(statistics.median(values))


def formatOptionalNumber(value: float | None, *, decimals: int = 4) -> str:
    if value is None:
        return "N/A"

    return f"{value:.{decimals}f}"


def formatRate(count: int, total: int) -> str:
    return f"{count}/{total} = {count / total:.4%}"


def loadModel(
    checkpoint: dict[str, Any],
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
) -> TinyDecoderOnlyTransformer:
    if checkpoint.get("token_to_id") != tokenizer.tokenToId:
        raise ValueError("Tokenizer in checkpoint does not match current tokenizer.")

    config = TransformerConfig.fromDict(checkpoint["model_config"])

    model = TinyDecoderOnlyTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def expectedAnswerIds(
    expectedAnswer: str,
    tokenizer: ArithmeticTokenizer,
    digitIds: set[int],
) -> list[int]:
    fullIds = tokenizer.encode(expectedAnswer, addBos=False)
    expectedIds, hasEos = removeEosToken(fullIds, tokenizer.eosId)

    if not hasEos:
        raise ValueError(f"Expected answer does not contain <EOS>: {expectedAnswer}")

    if not expectedIds:
        raise ValueError(f"Expected answer has no digit tokens: {expectedAnswer}")

    if not all(tokenId in digitIds for tokenId in expectedIds):
        raise ValueError(f"Expected answer is not digit-only: {expectedAnswer}")

    return expectedIds


def longestAnswerLength(
    rows: list[dict[str, Any]],
    tokenizer: ArithmeticTokenizer,
) -> int:
    longest = 0

    for row in rows:
        _, answer = splitPromptAndAnswer(row["rendered"])
        longest = max(longest, len(tokenizer.encode(answer, addBos=False)))

    return longest


def numericValues(
    row: dict[str, Any],
    expectedIds: list[int],
    predictedIds: list[int],
    tokenizer: ArithmeticTokenizer,
) -> tuple[int, int]:
    reversedDigits = bool(row.get("reversed_digits", True))

    expectedText = digitTokensToString(expectedIds, tokenizer)
    predictedText = digitTokensToString(predictedIds, tokenizer)

    if "result" in row:
        expectedValue = int(row["result"])
    else:
        expectedValue = arithmeticDigitsToInt(
            expectedText,
            reversedDigits=reversedDigits,
        )

    predictedValue = arithmeticDigitsToInt(predictedText, reversedDigits=reversedDigits)

    return expectedValue, predictedValue


def evaluateRows(
    *,
    rows: list[dict[str, Any]],
    model: TinyDecoderOnlyTransformer,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    args: argparse.Namespace,
) -> Tally:
    digitIds = {tokenizer.tokenToId[digit] for digit in digitTokens}

    tally = Tally()
    failuresPrinted = 0

    for index, row in enumerate(rows):
        operation = str(row.get("op", unknownOperation))

        prompt, expectedAnswer = splitPromptAndAnswer(row["rendered"])
        expectedIds = expectedAnswerIds(expectedAnswer, tokenizer, digitIds)

        predictedAnswer, generatedIds = generateAnswer(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            maxNewTokens=args.max_new_tokens,
        )

        predictedIds, predictedHasEos = removeEosToken(generatedIds, tokenizer.eosId)

        isExact = predictedHasEos and predictedIds == expectedIds
        isDigitOnly = bool(predictedIds) and all(
            tokenId in digitIds for tokenId in predictedIds
        )
        hasCorrectLength = len(predictedIds) == len(expectedIds)

        tally.addOutcome(
            operation,
            isExact=isExact,
            hasEos=predictedHasEos,
            isDigitOnly=isDigitOnly,
            hasCorrectLength=hasCorrectLength,
        )

        correctDigits = tally.addDigitPositions(operation, expectedIds, predictedIds)
        tally.addPrefixes(expectedIds, predictedIds)
        tally.addTokenErrors(expectedIds, predictedIds)

        if isDigitOnly:
            expectedValue, predictedValue = numericValues(
                row,
                expectedIds,
                predictedIds,
                tokenizer,
            )

            tally.addNumericError(expectedValue, predictedValue)

        showExample = index < args.print_examples
        showFailure = (
            not isExact
            and failuresPrinted < args.print_failures
            and not showExample
        )

        if showExample or showFailure:
            print(f"Example {index}")
            print(f"Operation: {operation}")
            print(f"Prompt:    {prompt}")
            print(f"Expected:  {expectedAnswer}")
            print(f"Predicted: {predictedAnswer}")
            print(f"Exact:     {isExact}")
            print(f"Digits:    {correctDigits}/{len(expectedIds)} correct")
            print(f"EOS:       {predictedHasEos}")
            print(f"Format:    {'digits' if isDigitOnly else 'invalid'}")
            print()

        if showFailure:
            failuresPrinted += 1

    return tally


def summaryMetrics(tally: Tally, exampleCount: int) -> dict[str, Any]:
    return {
        "exact_correct": tally.exactCorrect,
        "exact_accuracy": tally.exactCorrect / exampleCount,
        "eos_count": tally.eosCount,
        "eos_rate": tally.eosCount / exampleCount,
        "digit_only_count": tally.digitOnlyCount,
        "digit_only_rate": tally.digitOnlyCount / exampleCount,
        "correct_length_count": tally.correctLengthCount,
        "correct_length_rate": tally.correctLengthCount / exampleCount,
        "numeric_parse_count": tally.numericParseCount,
        "numeric_parse_rate": tally.numericParseCount / exampleCount,
        "total_correct_digits": tally.correctDigits,
        "total_expected_digits": tally.expectedDigits,
        "digit_accuracy": tally.correctDigits / tally.expectedDigits,
        "mean_token_errors_per_answer": safeMean(tally.tokenErrors),
        "median_token_errors_per_answer": safeMedian(tally.tokenErrors),
        "mean_normalized_token_error": safeMean(tally.normalizedTokenErrors),
        "mean_absolute_numeric_error": safeMean(tally.absoluteNumericErrors),
        "median_absolute_numeric_error": safeMedian(tally.absoluteNumericErrors),
        "mean_log10_one_plus_absolute_error": safeMean(tally.logNumericErrors),
    }


def positionMetrics(tally: Tally) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []

    for position, (correct, total) in enumerate(
        zip(tally.positionCorrect, tally.positionTotal)
    ):
        metrics.append(
            {
                "position": position,
                "correct": correct,
                "total": total,
                "accuracy": correct / total if total else 0.0,
            }
        )

    return metrics


def prefixMetrics(tally: Tally) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []

    for length, (correct, total) in enumerate(
        zip(tally.prefixCorrect, tally.prefixTotal),
        start=1,
    ):
        metrics.append(
            {
                "prefix_length": length,
                "correct": correct,
                "total": total,
                "accuracy": correct / total if total else 0.0,
            }
        )

    return metrics


def operationMetrics(tally: Tally) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}

    for operation, stats in sorted(tally.operations.items()):
        examples = stats["examples"]

        if stats["digit_total"]:
            digitAccuracy = stats["digit_correct"] / stats["digit_total"]
        else:
            digitAccuracy = None

        metrics[operation] = {
            **stats,
            "exact_accuracy": stats["exact_correct"] / examples,
            "eos_rate": stats["eos_count"] / examples,
            "digit_only_rate": stats["digit_only_count"] / examples,
            "correct_length_rate": stats["correct_length_count"] / examples,
            "digit_accuracy": digitAccuracy,
        }

    return metrics


def printTotals(tally: Tally, metrics: dict[str, Any], exampleCount: int) -> None:
    meanErrors = formatOptionalNumber(metrics["mean_token_errors_per_answer"])
    medianErrors = formatOptionalNumber(metrics["median_token_errors_per_answer"])
    normalizedError = formatOptionalNumber(metrics["mean_normalized_token_error"])
    meanLogError = formatOptionalNumber(metrics["mean_log10_one_plus_absolute_error"])

    meanAbsoluteError = formatOptionalNumber(
        metrics["mean_absolute_numeric_error"],
        decimals=2,
    )

    medianAbsoluteError = formatOptionalNumber(
        metrics["median_absolute_numeric_error"],
        decimals=2,
    )

    digitRate = formatRate(tally.correctDigits, tally.expectedDigits)

    print("Final results")
    print(f"Exact accuracy:       {formatRate(tally.exactCorrect, exampleCount)}")
    print(f"Digit accuracy:       {digitRate}")
    print(f"EOS rate:             {formatRate(tally.eosCount, exampleCount)}")
    print(f"Digit-only rate:      {formatRate(tally.digitOnlyCount, exampleCount)}")
    print(f"Correct-length rate:  {formatRate(tally.correctLengthCount, exampleCount)}")
    print(f"Numeric parse rate:   {formatRate(tally.numericParseCount, exampleCount)}")
    print(f"Mean token errors:    {meanErrors}")
    print(f"Median token errors:  {medianErrors}")
    print(f"Mean normalized error: {normalizedError}")
    print(f"Mean absolute numeric error:   {meanAbsoluteError}")
    print(f"Median absolute numeric error: {medianAbsoluteError}")
    print(f"Mean log10(1 + abs error):     {meanLogError}")


def printPositions(positions: list[dict[str, Any]], allReversed: bool) -> None:
    print()
    print("Per-position digit accuracy")

    for metric in positions:
        position = metric["position"]

        if allReversed:
            label = f"reversed position {position} (10^{position} place)"
        else:
            label = f"output position {position}"

        print(
            f"  {label}: "
            f"{metric['correct']}/{metric['total']} = {metric['accuracy']:.4%}"
        )


def printPrefixes(prefixes: list[dict[str, Any]], allReversed: bool) -> None:
    print()
    print("Prefix accuracy")

    if allReversed:
        print("  Prefixes are low-order digits because outputs are reversed.")

    for metric in prefixes:
        print(
            f"  First {metric['prefix_length']} digit(s): "
            f"{metric['correct']}/{metric['total']} = {metric['accuracy']:.4%}"
        )


def printOperations(operations: dict[str, dict[str, Any]]) -> None:
    print()
    print("Results by operation")

    for operation, metrics in operations.items():
        print(
            f"  {operation}: "
            f"exact={metrics['exact_accuracy']:.4%}, "
            f"digits={metrics['digit_accuracy']:.4%}, "
            f"EOS={metrics['eos_rate']:.4%}, "
            f"n={metrics['examples']}"
        )


def writeResults(path: Path, results: dict[str, Any]) -> None:
    text = json.dumps(results, indent=2, allow_nan=False, default=str)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    print()
    print(f"Saved results to {path}")


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=None)

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help=f"Defaults to {defaultMaxNewTokens}, or the longest answer if longer.",
    )

    parser.add_argument("--print-examples", type=int, default=10)
    parser.add_argument("--print-failures", type=int, default=10)

    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional path for saving all evaluation metrics as JSON.",
    )

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    if args.max_examples is not None and args.max_examples <= 0:
        raise ValueError("--max-examples must be positive.")

    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = ArithmeticTokenizer.create()
    checkpoint = loadCheckpoint(args.checkpoint, device=device)
    model = loadModel(checkpoint, tokenizer, device)

    rows = loadJsonl(args.data_path)

    if args.max_examples is not None:
        rows = rows[: args.max_examples]

    if not rows:
        raise ValueError("No examples remain after applying --max-examples.")

    if args.max_new_tokens is None:
        longest = longestAnswerLength(rows, tokenizer)
        args.max_new_tokens = max(defaultMaxNewTokens, longest)

    print()
    print(f"Checkpoint:      {args.checkpoint}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Checkpoint val:  {checkpoint.get('val_loss', 'unknown')}")
    print(f"Evaluating {len(rows)} examples from {args.data_path}")
    print()

    tally = evaluateRows(
        rows=rows,
        model=model,
        tokenizer=tokenizer,
        device=device,
        args=args,
    )

    exampleCount = len(rows)
    allReversed = all(bool(row.get("reversed_digits", True)) for row in rows)

    metrics = summaryMetrics(tally, exampleCount)
    positions = positionMetrics(tally)
    prefixes = prefixMetrics(tally)
    operations = operationMetrics(tally)

    printTotals(tally, metrics, exampleCount)
    printPositions(positions, allReversed)
    printPrefixes(prefixes, allReversed)
    printOperations(operations)

    results = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
        "data_path": str(args.data_path),
        "evaluated_examples": exampleCount,
        "max_new_tokens": args.max_new_tokens,
        "model_config": checkpoint.get("model_config"),
        "training_args": checkpoint.get("args"),
        "metrics": metrics,
        "position_metrics": positions,
        "prefix_metrics": prefixes,
        "operation_metrics": operations,
    }

    if args.results_json is not None:
        writeResults(args.results_json, results)


if __name__ == "__main__":
    main()
