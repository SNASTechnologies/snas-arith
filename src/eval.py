from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from exc

            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def split_prompt_and_answer(rendered: str) -> tuple[str, str]:
    """
    Example:
        rendered = "ADD 60 43 = 040<EOS>"

    Returns:
        prompt = "ADD 60 43 = "
        answer = "040<EOS>"
    """
    marker = "= "

    if marker not in rendered:
        raise ValueError(f"Could not find '= ' in rendered text: {rendered}")

    left, answer = rendered.split(marker, maxsplit=1)
    prompt = left + marker

    return prompt, answer


@torch.no_grad()
def generate_answer(
    *,
    model: TinyDecoderOnlyTransformer,
    tokenizer: ArithmeticTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[str, list[int]]:
    """
    Generate an answer autoregressively.

    Returns:
        decoded_answer:
            Generated text, including <EOS> if emitted.

        generated_ids:
            Generated token IDs, including the EOS token if emitted.
    """
    model.eval()

    prompt_ids = tokenizer.encode(prompt, add_bos=True)

    input_ids = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device,
    )

    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        if input_ids.shape[1] >= model.config.max_seq_len:
            break

        attention_mask = torch.ones_like(
            input_ids,
            dtype=torch.bool,
        )

        logits = model(
            input_ids,
            attention_mask=attention_mask,
        )

        next_token_logits = logits[0, -1]
        next_token_id = int(torch.argmax(next_token_logits).item())

        generated_ids.append(next_token_id)

        next_token_tensor = torch.tensor(
            [[next_token_id]],
            dtype=torch.long,
            device=device,
        )

        input_ids = torch.cat(
            [input_ids, next_token_tensor],
            dim=1,
        )

        if next_token_id == tokenizer.eos_id:
            break

    decoded_answer = tokenizer.decode(generated_ids)

    return decoded_answer, generated_ids


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """
    weights_only=False is needed for newer PyTorch versions when loading
    checkpoints that contain configuration dictionaries and metadata.
    """
    try:
        return torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            checkpoint_path,
            map_location=device,
        )


def remove_eos_token(
    token_ids: list[int],
    eos_id: int,
) -> tuple[list[int], bool]:
    """
    Return the tokens before the first EOS token and whether EOS was found.
    """
    if eos_id not in token_ids:
        return list(token_ids), False

    eos_position = token_ids.index(eos_id)

    return token_ids[:eos_position], True


def token_error_count(
    expected_ids: list[int],
    predicted_ids: list[int],
) -> int:
    """
    Token-level Hamming-like distance.

    Positional mismatches count as one error. Missing or extra tokens also
    count as errors.
    """
    comparison_length = max(
        len(expected_ids),
        len(predicted_ids),
    )

    errors = 0

    for position in range(comparison_length):
        expected = (
            expected_ids[position]
            if position < len(expected_ids)
            else None
        )

        predicted = (
            predicted_ids[position]
            if position < len(predicted_ids)
            else None
        )

        if expected != predicted:
            errors += 1

    return errors


def digit_tokens_to_string(
    token_ids: list[int],
    tokenizer: ArithmeticTokenizer,
) -> str:
    return "".join(tokenizer.id_to_token[token_id] for token_id in token_ids)


def arithmetic_digits_to_int(
    digit_string: str,
    *,
    reversed_digits: bool,
) -> int:
    """
    Convert the dataset's digit representation into an integer.

    Reversed example:
        "040" -> reverse -> "040" -> 40
        "55103727" -> reverse -> "72730155"
    """
    if not digit_string:
        raise ValueError("Cannot parse an empty digit string.")

    if not digit_string.isdigit():
        raise ValueError(f"Not a digit-only string: {digit_string!r}")

    if reversed_digits:
        digit_string = digit_string[::-1]

    return int(digit_string)


def safe_mean(values: list[float]) -> float | None:
    if not values:
        return None

    return float(statistics.fmean(values))


def safe_median(values: list[float]) -> float | None:
    if not values:
        return None

    return float(statistics.median(values))


def format_optional_number(
    value: float | None,
    *,
    decimals: int = 4,
) -> str:
    if value is None:
        return "N/A"

    return f"{value:.{decimals}f}"


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--data-path",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--print-examples",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--print-failures",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional path for saving all evaluation metrics as JSON.",
    )

    args = parser.parse_args()

    if args.max_examples is not None and args.max_examples <= 0:
        raise ValueError("--max-examples must be positive.")

    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    tokenizer = ArithmeticTokenizer.create()

    checkpoint = load_checkpoint(
        args.checkpoint,
        device=device,
    )

    if checkpoint.get("token_to_id") != tokenizer.token_to_id:
        raise ValueError(
            "Tokenizer in checkpoint does not match current tokenizer."
        )

    config = TransformerConfig(**checkpoint["model_config"])

    model = TinyDecoderOnlyTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = load_jsonl(args.data_path)

    if args.max_examples is not None:
        rows = rows[: args.max_examples]

    if not rows:
        raise ValueError("No examples remain after applying --max-examples.")

    digit_ids = {
        tokenizer.token_to_id[str(digit)]
        for digit in range(10)
    }

    exact_correct = 0
    eos_count = 0
    digit_only_count = 0
    correct_length_count = 0
    numeric_parse_count = 0
    failures_printed = 0

    total_correct_digits = 0
    total_expected_digits = 0

    token_errors_per_answer: list[float] = []
    normalized_token_errors: list[float] = []
    absolute_numeric_errors: list[float] = []
    log_numeric_errors: list[float] = []

    position_correct: list[int] = []
    position_total: list[int] = []

    prefix_correct: list[int] = []
    prefix_total: list[int] = []

    operation_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "examples": 0,
            "exact_correct": 0,
            "eos_count": 0,
            "digit_correct": 0,
            "digit_total": 0,
            "digit_only_count": 0,
            "correct_length_count": 0,
        }
    )

    print()
    print(f"Checkpoint:      {args.checkpoint}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(f"Checkpoint val:  {checkpoint.get('val_loss', 'unknown')}")
    print(f"Evaluating {len(rows)} examples from {args.data_path}")
    print()

    for idx, row in enumerate(rows):
        rendered = row["rendered"]
        operation = str(row.get("op", "UNKNOWN"))

        prompt, expected_answer = split_prompt_and_answer(rendered)

        expected_full_ids = tokenizer.encode(
            expected_answer,
            add_bos=False,
        )

        expected_ids, expected_has_eos = remove_eos_token(
            expected_full_ids,
            tokenizer.eos_id,
        )

        if not expected_has_eos:
            raise ValueError(
                f"Expected answer does not contain <EOS>: {expected_answer}"
            )

        if not expected_ids:
            raise ValueError(
                f"Expected answer has no digit tokens: {expected_answer}"
            )

        if not all(token_id in digit_ids for token_id in expected_ids):
            raise ValueError(
                f"Expected answer is not digit-only: {expected_answer}"
            )

        predicted_answer, generated_ids = generate_answer(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )

        predicted_ids, predicted_has_eos = remove_eos_token(
            generated_ids,
            tokenizer.eos_id,
        )

        is_exact = predicted_answer == expected_answer
        is_digit_only = bool(predicted_ids) and all(
            token_id in digit_ids
            for token_id in predicted_ids
        )
        has_correct_length = len(predicted_ids) == len(expected_ids)

        if is_exact:
            exact_correct += 1

        if predicted_has_eos:
            eos_count += 1

        if is_digit_only:
            digit_only_count += 1

        if has_correct_length:
            correct_length_count += 1

        operation_stats[operation]["examples"] += 1
        operation_stats[operation]["exact_correct"] += int(is_exact)
        operation_stats[operation]["eos_count"] += int(predicted_has_eos)
        operation_stats[operation]["digit_only_count"] += int(is_digit_only)
        operation_stats[operation]["correct_length_count"] += int(
            has_correct_length
        )

        # Per-position digit accuracy.
        while len(position_correct) < len(expected_ids):
            position_correct.append(0)
            position_total.append(0)

        example_correct_digits = 0

        for position, expected_token_id in enumerate(expected_ids):
            position_total[position] += 1
            total_expected_digits += 1
            operation_stats[operation]["digit_total"] += 1

            predicted_token_id = (
                predicted_ids[position]
                if position < len(predicted_ids)
                else None
            )

            if predicted_token_id == expected_token_id:
                position_correct[position] += 1
                total_correct_digits += 1
                example_correct_digits += 1
                operation_stats[operation]["digit_correct"] += 1

        # Prefix accuracy.
        while len(prefix_correct) < len(expected_ids):
            prefix_correct.append(0)
            prefix_total.append(0)

        for prefix_length in range(1, len(expected_ids) + 1):
            prefix_total[prefix_length - 1] += 1

            if (
                len(predicted_ids) >= prefix_length
                and predicted_ids[:prefix_length]
                == expected_ids[:prefix_length]
            ):
                prefix_correct[prefix_length - 1] += 1

        # Token-level error distance.
        token_errors = token_error_count(
            expected_ids,
            predicted_ids,
        )

        comparison_length = max(
            len(expected_ids),
            len(predicted_ids),
            1,
        )

        token_errors_per_answer.append(float(token_errors))
        normalized_token_errors.append(
            token_errors / comparison_length
        )

        # Numeric error. Only valid for digit-only predictions.
        if is_digit_only:
            expected_digit_string = digit_tokens_to_string(
                expected_ids,
                tokenizer,
            )

            predicted_digit_string = digit_tokens_to_string(
                predicted_ids,
                tokenizer,
            )

            reversed_digits = bool(
                row.get("reversed_digits", True)
            )

            expected_value = (
                int(row["result"])
                if "result" in row
                else arithmetic_digits_to_int(
                    expected_digit_string,
                    reversed_digits=reversed_digits,
                )
            )

            predicted_value = arithmetic_digits_to_int(
                predicted_digit_string,
                reversed_digits=reversed_digits,
            )

            absolute_error = abs(predicted_value - expected_value)

            numeric_parse_count += 1
            absolute_numeric_errors.append(float(absolute_error))
            log_numeric_errors.append(
                math.log10(1.0 + absolute_error)
            )

        should_print_example = idx < args.print_examples
        should_print_failure = (
            not is_exact
            and failures_printed < args.print_failures
            and not should_print_example
        )

        if should_print_example or should_print_failure:
            print(f"Example {idx}")
            print(f"Operation: {operation}")
            print(f"Prompt:    {prompt}")
            print(f"Expected:  {expected_answer}")
            print(f"Predicted: {predicted_answer}")
            print(f"Exact:     {is_exact}")
            print(
                f"Digits:    {example_correct_digits}/"
                f"{len(expected_ids)} correct"
            )
            print(f"EOS:       {predicted_has_eos}")
            print(f"Format:    {'digits' if is_digit_only else 'invalid'}")
            print()

            if should_print_failure:
                failures_printed += 1

    n_examples = len(rows)

    exact_accuracy = exact_correct / n_examples
    eos_rate = eos_count / n_examples
    digit_only_rate = digit_only_count / n_examples
    correct_length_rate = correct_length_count / n_examples
    digit_accuracy = total_correct_digits / total_expected_digits
    numeric_parse_rate = numeric_parse_count / n_examples

    mean_token_errors = safe_mean(token_errors_per_answer)
    median_token_errors = safe_median(token_errors_per_answer)
    mean_normalized_token_error = safe_mean(normalized_token_errors)

    mean_absolute_numeric_error = safe_mean(
        absolute_numeric_errors
    )
    median_absolute_numeric_error = safe_median(
        absolute_numeric_errors
    )
    mean_log_numeric_error = safe_mean(log_numeric_errors)

    position_metrics: list[dict[str, Any]] = []

    for position, (correct, total) in enumerate(
        zip(position_correct, position_total)
    ):
        accuracy = correct / total if total else 0.0

        position_metrics.append(
            {
                "position": position,
                "correct": correct,
                "total": total,
                "accuracy": accuracy,
            }
        )

    prefix_metrics: list[dict[str, Any]] = []

    for prefix_index, (correct, total) in enumerate(
        zip(prefix_correct, prefix_total),
        start=1,
    ):
        accuracy = correct / total if total else 0.0

        prefix_metrics.append(
            {
                "prefix_length": prefix_index,
                "correct": correct,
                "total": total,
                "accuracy": accuracy,
            }
        )

    operation_metrics: dict[str, dict[str, Any]] = {}

    for operation, stats in sorted(operation_stats.items()):
        operation_examples = stats["examples"]

        operation_metrics[operation] = {
            **stats,
            "exact_accuracy": (
                stats["exact_correct"] / operation_examples
            ),
            "eos_rate": (
                stats["eos_count"] / operation_examples
            ),
            "digit_only_rate": (
                stats["digit_only_count"] / operation_examples
            ),
            "correct_length_rate": (
                stats["correct_length_count"] / operation_examples
            ),
            "digit_accuracy": (
                stats["digit_correct"] / stats["digit_total"]
                if stats["digit_total"]
                else None
            ),
        }

    print("Final results")
    print(
        f"Exact accuracy:       "
        f"{exact_correct}/{n_examples} = {exact_accuracy:.4%}"
    )
    print(
        f"Digit accuracy:       "
        f"{total_correct_digits}/{total_expected_digits} "
        f"= {digit_accuracy:.4%}"
    )
    print(
        f"EOS rate:             "
        f"{eos_count}/{n_examples} = {eos_rate:.4%}"
    )
    print(
        f"Digit-only rate:      "
        f"{digit_only_count}/{n_examples} = {digit_only_rate:.4%}"
    )
    print(
        f"Correct-length rate:  "
        f"{correct_length_count}/{n_examples} "
        f"= {correct_length_rate:.4%}"
    )
    print(
        f"Numeric parse rate:   "
        f"{numeric_parse_count}/{n_examples} "
        f"= {numeric_parse_rate:.4%}"
    )
    print(
        f"Mean token errors:    "
        f"{format_optional_number(mean_token_errors)}"
    )
    print(
        f"Median token errors:  "
        f"{format_optional_number(median_token_errors)}"
    )
    print(
        f"Mean normalized error:"
        f" {format_optional_number(mean_normalized_token_error)}"
    )
    print(
        f"Mean absolute numeric error:   "
        f"{format_optional_number(mean_absolute_numeric_error, decimals=2)}"
    )
    print(
        f"Median absolute numeric error: "
        f"{format_optional_number(median_absolute_numeric_error, decimals=2)}"
    )
    print(
        f"Mean log10(1 + abs error):     "
        f"{format_optional_number(mean_log_numeric_error)}"
    )

    print()
    print("Per-position digit accuracy")

    all_reversed = all(
        bool(row.get("reversed_digits", True))
        for row in rows
    )

    for metric in position_metrics:
        position = metric["position"]
        correct = metric["correct"]
        total = metric["total"]
        accuracy = metric["accuracy"]

        if all_reversed:
            label = f"reversed position {position} (10^{position} place)"
        else:
            label = f"output position {position}"

        print(
            f"  {label}: "
            f"{correct}/{total} = {accuracy:.4%}"
        )

    print()
    print("Prefix accuracy")

    if all_reversed:
        print(
            "  Prefixes are low-order digits because outputs are reversed."
        )

    for metric in prefix_metrics:
        prefix_length = metric["prefix_length"]
        correct = metric["correct"]
        total = metric["total"]
        accuracy = metric["accuracy"]

        print(
            f"  First {prefix_length} digit(s): "
            f"{correct}/{total} = {accuracy:.4%}"
        )

    print()
    print("Results by operation")

    for operation, metrics in operation_metrics.items():
        print(
            f"  {operation}: "
            f"exact={metrics['exact_accuracy']:.4%}, "
            f"digits={metrics['digit_accuracy']:.4%}, "
            f"EOS={metrics['eos_rate']:.4%}, "
            f"n={metrics['examples']}"
        )

    results = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": checkpoint.get("step"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_best_val_loss": checkpoint.get("best_val_loss"),
        "data_path": str(args.data_path),
        "evaluated_examples": n_examples,
        "max_new_tokens": args.max_new_tokens,
        "model_config": checkpoint.get("model_config"),
        "training_args": checkpoint.get("args"),
        "metrics": {
            "exact_correct": exact_correct,
            "exact_accuracy": exact_accuracy,
            "eos_count": eos_count,
            "eos_rate": eos_rate,
            "digit_only_count": digit_only_count,
            "digit_only_rate": digit_only_rate,
            "correct_length_count": correct_length_count,
            "correct_length_rate": correct_length_rate,
            "numeric_parse_count": numeric_parse_count,
            "numeric_parse_rate": numeric_parse_rate,
            "total_correct_digits": total_correct_digits,
            "total_expected_digits": total_expected_digits,
            "digit_accuracy": digit_accuracy,
            "mean_token_errors_per_answer": mean_token_errors,
            "median_token_errors_per_answer": median_token_errors,
            "mean_normalized_token_error": mean_normalized_token_error,
            "mean_absolute_numeric_error": mean_absolute_numeric_error,
            "median_absolute_numeric_error": median_absolute_numeric_error,
            "mean_log10_one_plus_absolute_error": mean_log_numeric_error,
        },
        "position_metrics": position_metrics,
        "prefix_metrics": prefix_metrics,
        "operation_metrics": operation_metrics,
    }

    if args.results_json is not None:
        args.results_json.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with args.results_json.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                results,
                f,
                indent=2,
                allow_nan=False,
            )

        print()
        print(f"Saved results to {args.results_json}")


if __name__ == "__main__":
    main()
