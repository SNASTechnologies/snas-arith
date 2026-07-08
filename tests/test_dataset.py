from pathlib import Path

from src.data_gen import generate_examples, write_jsonl
from src.dataset import (
    ArithmeticJSONLDataset,
    collate_arithmetic_batch,
    make_answer_loss_mask,
)
from src.tokenizer import ArithmeticTokenizer


def test_make_answer_loss_mask():
    tokenizer = ArithmeticTokenizer.create()

    text = "ADD 60 43 = 040<EOS>"
    input_ids = tokenizer.encode(text, add_bos=True)
    loss_mask = make_answer_loss_mask(input_ids, tokenizer)

    masked_tokens = [
        tokenizer.id_to_token[token_id]
        for token_id, mask_value in zip(input_ids, loss_mask)
        if mask_value == 1
    ]

    assert masked_tokens == ["0", "4", "0", "<EOS>"]


def test_jsonl_dataset_loads_examples(tmp_path: Path):
    output_path = tmp_path / "debug_add.jsonl"

    examples = generate_examples(
        op="ADD",
        n_examples=10,
        digit_width=2,
        split="train",
        seed=123,
        reversed_digits=True,
    )

    write_jsonl(examples, output_path)

    dataset = ArithmeticJSONLDataset(output_path)

    assert len(dataset) == 10

    item = dataset[0]

    assert "input_ids" in item
    assert "loss_mask" in item
    assert item["op"] == "ADD"
    assert item["text"].endswith("<EOS>")


def test_collate_arithmetic_batch(tmp_path: Path):
    output_path = tmp_path / "debug_add.jsonl"

    examples = generate_examples(
        op="ADD",
        n_examples=4,
        digit_width=2,
        split="train",
        seed=123,
        reversed_digits=True,
    )

    write_jsonl(examples, output_path)

    tokenizer = ArithmeticTokenizer.create()
    dataset = ArithmeticJSONLDataset(output_path, tokenizer=tokenizer)

    batch_examples = [dataset[0], dataset[1], dataset[2], dataset[3]]

    batch = collate_arithmetic_batch(
        batch_examples,
        pad_id=tokenizer.pad_id,
    )

    assert batch["input_ids"].shape[0] == 4
    assert batch["loss_mask"].shape[0] == 4
    assert batch["attention_mask"].shape[0] == 4

    assert batch["input_ids"].dtype.name == "int64" or str(batch["input_ids"].dtype) == "torch.int64"
    assert batch["loss_mask"].sum().item() > 0
    assert len(batch["metadata"]) == 4
