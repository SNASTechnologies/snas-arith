from pathlib import Path

from src.data_gen import generateExamples, writeJsonl
from src.dataset import (
    ArithmeticJSONLDataset,
    collateArithmeticBatch,
    makeAnswerLossMask,
)
from src.tokenizer import ArithmeticTokenizer


def test_make_answer_loss_mask():
    tokenizer = ArithmeticTokenizer.create()

    text = "ADD 60 43 = 040<EOS>"
    input_ids = tokenizer.encode(text, addBos=True)
    loss_mask = makeAnswerLossMask(input_ids, tokenizer)

    masked_tokens = [
        tokenizer.idToToken[token_id]
        for token_id, mask_value in zip(input_ids, loss_mask)
        if mask_value == 1
    ]

    assert masked_tokens == ["0", "4", "0", "<EOS>"]


def test_jsonl_dataset_loads_examples(tmp_path: Path):
    output_path = tmp_path / "debug_add.jsonl"

    examples = generateExamples(
        op="ADD",
        nExamples=10,
        digitWidth=2,
        split="train",
        seed=123,
        reversedDigits=True,
    )

    writeJsonl(examples, output_path)

    dataset = ArithmeticJSONLDataset(output_path)

    assert len(dataset) == 10

    item = dataset[0]

    assert "inputIds" in item
    assert "lossMask" in item
    assert item["op"] == "ADD"
    assert item["text"].endswith("<EOS>")


def test_collate_arithmetic_batch(tmp_path: Path):
    output_path = tmp_path / "debug_add.jsonl"

    examples = generateExamples(
        op="ADD",
        nExamples=4,
        digitWidth=2,
        split="train",
        seed=123,
        reversedDigits=True,
    )

    writeJsonl(examples, output_path)

    tokenizer = ArithmeticTokenizer.create()
    dataset = ArithmeticJSONLDataset(output_path, tokenizer=tokenizer)

    batch_examples = [dataset[0], dataset[1], dataset[2], dataset[3]]

    batch = collateArithmeticBatch(
        batch_examples,
        padId=tokenizer.padId,
    )

    assert batch["inputIds"].shape[0] == 4
    assert batch["lossMask"].shape[0] == 4
    assert batch["attentionMask"].shape[0] == 4

    assert str(batch["inputIds"].dtype) == "torch.int64"
    assert batch["lossMask"].sum().item() > 0
    assert len(batch["metadata"]) == 4
