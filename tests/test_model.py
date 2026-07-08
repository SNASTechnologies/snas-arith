import torch
import torch.nn.functional as F

from src.dataset import collate_arithmetic_batch
from src.data_gen import generate_examples, write_jsonl
from src.dataset import ArithmeticJSONLDataset
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer


def test_model_forward_shape():
    tokenizer = ArithmeticTokenizer.create()

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_mlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)

    input_ids = torch.tensor(
        [
            tokenizer.encode("ADD 60 43 = 040<EOS>", add_bos=True),
        ],
        dtype=torch.long,
    )

    logits = model(input_ids)

    assert logits.shape == (
        1,
        input_ids.shape[1],
        tokenizer.vocab_size,
    )


def test_model_causal_mask_blocks_future_tokens():
    tokenizer = ArithmeticTokenizer.create()

    torch.manual_seed(123)

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_mlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)
    model.eval()

    ids_1 = tokenizer.encode("ADD 60 43 = 040<EOS>", add_bos=True)
    ids_2 = tokenizer.encode("ADD 60 43 = 999<EOS>", add_bos=True)

    x1 = torch.tensor([ids_1], dtype=torch.long)
    x2 = torch.tensor([ids_2], dtype=torch.long)

    with torch.no_grad():
        logits_1 = model(x1)
        logits_2 = model(x2)

    # Tokens before the answer suffix should not be affected by changing future tokens.
    prefix_len = tokenizer.decode(ids_1).index("=") + 2

    assert torch.allclose(
        logits_1[:, :prefix_len, :],
        logits_2[:, :prefix_len, :],
        atol=1e-5,
    )


def test_model_training_loss_backward(tmp_path):
    tokenizer = ArithmeticTokenizer.create()

    examples = generate_examples(
        op="ADD",
        n_examples=8,
        digit_width=2,
        split="train",
        seed=123,
        reversed_digits=True,
    )

    path = tmp_path / "debug_add.jsonl"
    write_jsonl(examples, path)

    dataset = ArithmeticJSONLDataset(path, tokenizer=tokenizer)
    batch_examples = [dataset[i] for i in range(4)]

    batch = collate_arithmetic_batch(
        batch_examples,
        pad_id=tokenizer.pad_id,
    )

    config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        n_layers=2,
        d_model=64,
        n_heads=4,
        d_mlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)

    input_ids = batch["input_ids"]
    loss_mask = batch["loss_mask"]

    logits = model(input_ids[:, :-1], attention_mask=batch["attention_mask"][:, :-1])
    targets = input_ids[:, 1:]
    shifted_loss_mask = loss_mask[:, 1:]

    token_loss = F.cross_entropy(
        logits.reshape(-1, tokenizer.vocab_size),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)

    loss = (token_loss * shifted_loss_mask).sum() / shifted_loss_mask.sum()

    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() > 0

    grad_norm = 0.0
    for param in model.parameters():
        if param.grad is not None:
            grad_norm += param.grad.detach().abs().sum().item()

    assert grad_norm > 0
