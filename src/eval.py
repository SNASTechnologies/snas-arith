from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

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
) -> str:
    model.eval()

    ids = tokenizer.encode(prompt, add_bos=True)

    input_ids = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device,
    )

    generated_ids: list[int] = []

    for _ in range(max_new_tokens):
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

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

        input_ids = torch.cat([input_ids, next_token_tensor], dim=1)

        if next_token_id == tokenizer.eos_id:
            break

    return tokenizer.decode(generated_ids)


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """
    weights_only=False is needed for newer PyTorch versions when loading
    checkpoints that contain config dictionaries and metadata.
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


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--print-examples", type=int, default=10)
    parser.add_argument("--print-failures", type=int, default=10)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    tokenizer = ArithmeticTokenizer.create()

    checkpoint = load_checkpoint(args.checkpoint, device=device)

    if checkpoint.get("token_to_id") != tokenizer.token_to_id:
        raise ValueError("Tokenizer in checkpoint does not match current tokenizer.")

    config = TransformerConfig(**checkpoint["model_config"])

    model = TinyDecoderOnlyTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows = load_jsonl(args.data_path)

    if args.max_examples is not None:
        rows = rows[: args.max_examples]

    correct = 0
    valid_eos = 0
    failures_printed = 0

    print()
    print(f"Evaluating {len(rows)} examples from {args.data_path}")
    print()

    for idx, row in enumerate(rows):
        rendered = row["rendered"]

        prompt, expected_answer = split_prompt_and_answer(rendered)

        predicted_answer = generate_answer(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )

        is_correct = predicted_answer == expected_answer

        if predicted_answer.endswith("<EOS>"):
            valid_eos += 1

        if is_correct:
            correct += 1

        should_print_example = idx < args.print_examples
        should_print_failure = (not is_correct) and failures_printed < args.print_failures

        if should_print_example or should_print_failure:
            print(f"Example {idx}")
            print(f"Prompt:   {prompt}")
            print(f"Expected: {expected_answer}")
            print(f"Predicted:{predicted_answer}")
            print(f"Correct:  {is_correct}")
            print()

            if should_print_failure and not should_print_example:
                failures_printed += 1

    exact_accuracy = correct / len(rows)
    eos_rate = valid_eos / len(rows)

    print("Final results")
    print(f"Exact accuracy: {correct}/{len(rows)} = {exact_accuracy:.4%}")
    print(f"EOS rate:       {valid_eos}/{len(rows)} = {eos_rate:.4%}")


if __name__ == "__main__":
    main()
