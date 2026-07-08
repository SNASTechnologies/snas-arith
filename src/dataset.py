from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.tokenizer import ArithmeticTokenizer


def make_answer_loss_mask(
    input_ids: list[int],
    tokenizer: ArithmeticTokenizer,
) -> list[int]:
    """
    Create a mask where only answer tokens and <EOS> receive loss.

    Example text:
        ADD 60 43 = 040<EOS>

    We want loss on:
        0 4 0 <EOS>

    Not on:
        ADD 60 43 =
    """
    eq_id = tokenizer.token_to_id["="]
    space_id = tokenizer.token_to_id[" "]

    if eq_id not in input_ids:
        raise ValueError("Could not find '=' token in input_ids.")

    eq_pos = input_ids.index(eq_id)

    if eq_pos + 1 >= len(input_ids):
        raise ValueError("Malformed example: '=' appears at end of sequence.")

    if input_ids[eq_pos + 1] != space_id:
        raise ValueError("Expected a space after '='.")

    answer_start = eq_pos + 2

    if answer_start >= len(input_ids):
        raise ValueError("Malformed example: no answer tokens after '= '.")

    mask = [0] * len(input_ids)

    for i in range(answer_start, len(input_ids)):
        mask[i] = 1

    return mask


class ArithmeticJSONLDataset(Dataset):
    def __init__(
        self,
        path: str | Path,
        tokenizer: ArithmeticTokenizer | None = None,
    ) -> None:
        self.path = Path(path)
        self.tokenizer = tokenizer or ArithmeticTokenizer.create()

        if not self.path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.path}")

        self.rows: list[dict[str, Any]] = []

        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                self.rows.append(json.loads(line))

        if not self.rows:
            raise ValueError(f"No examples found in {self.path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        text = row["rendered"]

        input_ids = self.tokenizer.encode(text, add_bos=True)
        loss_mask = make_answer_loss_mask(input_ids, self.tokenizer)

        return {
            "id": row["id"],
            "text": text,
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "op": row["op"],
            "a": row["a"],
            "b": row["b"],
            "result": row["result"],
        }


def collate_arithmetic_batch(
    examples: list[dict[str, Any]],
    pad_id: int,
) -> dict[str, Any]:
    """
    Pads a list of tokenized examples into a batch.

    Returns:
        input_ids: LongTensor [batch, seq]
        loss_mask: FloatTensor [batch, seq]
        attention_mask: BoolTensor [batch, seq]
    """
    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    max_len = max(len(ex["input_ids"]) for ex in examples)
    batch_size = len(examples)

    input_ids = torch.full(
        size=(batch_size, max_len),
        fill_value=pad_id,
        dtype=torch.long,
    )

    loss_mask = torch.zeros(
        size=(batch_size, max_len),
        dtype=torch.float32,
    )

    attention_mask = torch.zeros(
        size=(batch_size, max_len),
        dtype=torch.bool,
    )

    for i, ex in enumerate(examples):
        ids = torch.tensor(ex["input_ids"], dtype=torch.long)
        mask = torch.tensor(ex["loss_mask"], dtype=torch.float32)

        seq_len = len(ids)

        input_ids[i, :seq_len] = ids
        loss_mask[i, :seq_len] = mask
        attention_mask[i, :seq_len] = True

    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
        "metadata": [
            {
                "id": ex["id"],
                "text": ex["text"],
                "op": ex["op"],
                "a": ex["a"],
                "b": ex["b"],
                "result": ex["result"],
            }
            for ex in examples
        ],
    }
