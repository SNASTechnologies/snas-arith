from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.tokenizer import ArithmeticTokenizer


metadataKeys = ["id", "text", "op", "a", "b", "result"]


def makeAnswerLossMask(
    inputIds: list[int],
    tokenizer: ArithmeticTokenizer,
) -> list[int]:
    equalsId = tokenizer.tokenToId["="]
    spaceId = tokenizer.tokenToId[" "]

    if equalsId not in inputIds:
        raise ValueError("Could not find '=' token in inputIds.")

    equalsPosition = inputIds.index(equalsId)

    if equalsPosition + 1 >= len(inputIds):
        raise ValueError("Malformed example: '=' appears at end of sequence.")

    if inputIds[equalsPosition + 1] != spaceId:
        raise ValueError("Expected a space after '='.")

    answerStart = equalsPosition + 2

    if answerStart >= len(inputIds):
        raise ValueError("Malformed example: no answer tokens after '= '.")

    return [0] * answerStart + [1] * (len(inputIds) - answerStart)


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

        with self.path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                self.rows.append(json.loads(line))

        if not self.rows:
            raise ValueError(f"No examples found in {self.path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        text = row["rendered"]

        inputIds = self.tokenizer.encode(text, addBos=True)
        lossMask = makeAnswerLossMask(inputIds, self.tokenizer)

        return {
            "id": row["id"],
            "text": text,
            "inputIds": inputIds,
            "lossMask": lossMask,
            "op": row["op"],
            "a": row["a"],
            "b": row["b"],
            "result": row["result"],
        }


def collateArithmeticBatch(
    examples: list[dict[str, Any]],
    padId: int,
) -> dict[str, Any]:
    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    batchSize = len(examples)
    maxLength = max(len(example["inputIds"]) for example in examples)

    inputIds = torch.full((batchSize, maxLength), padId, dtype=torch.long)
    lossMask = torch.zeros((batchSize, maxLength), dtype=torch.float32)
    attentionMask = torch.zeros((batchSize, maxLength), dtype=torch.bool)

    for row, example in enumerate(examples):
        length = len(example["inputIds"])

        inputIds[row, :length] = torch.tensor(example["inputIds"], dtype=torch.long)
        lossMask[row, :length] = torch.tensor(example["lossMask"], dtype=torch.float32)
        attentionMask[row, :length] = True

    metadata = [{key: example[key] for key in metadataKeys} for example in examples]

    return {
        "inputIds": inputIds,
        "lossMask": lossMask,
        "attentionMask": attentionMask,
        "metadata": metadata,
    }
