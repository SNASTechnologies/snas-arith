import torch
import torch.nn.functional as F

from src.dataset import collateArithmeticBatch
from src.data_gen import generateExamples, writeJsonl
from src.dataset import ArithmeticJSONLDataset
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer


def test_model_forward_shape():
    tokenizer = ArithmeticTokenizer.create()

    config = TransformerConfig(
        vocabSize=tokenizer.vocabSize,
        maxSeqLen=32,
        nLayers=2,
        dModel=64,
        nHeads=4,
        dMlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)

    input_ids = torch.tensor(
        [
            tokenizer.encode("ADD 60 43 = 040<EOS>", addBos=True),
        ],
        dtype=torch.long,
    )

    logits = model(input_ids)

    assert logits.shape == (
        1,
        input_ids.shape[1],
        tokenizer.vocabSize,
    )


def test_model_causal_mask_blocks_future_tokens():
    tokenizer = ArithmeticTokenizer.create()

    torch.manual_seed(123)

    config = TransformerConfig(
        vocabSize=tokenizer.vocabSize,
        maxSeqLen=32,
        nLayers=2,
        dModel=64,
        nHeads=4,
        dMlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)
    model.eval()

    ids_1 = tokenizer.encode("ADD 60 43 = 040<EOS>", addBos=True)
    ids_2 = tokenizer.encode("ADD 60 43 = 999<EOS>", addBos=True)

    x1 = torch.tensor([ids_1], dtype=torch.long)
    x2 = torch.tensor([ids_2], dtype=torch.long)

    with torch.no_grad():
        logits_1 = model(x1)
        logits_2 = model(x2)

    # Tokens before the answer suffix should not be affected by changing future tokens.
    prefix_len = ids_1.index(tokenizer.tokenToId["="]) + 2

    assert torch.allclose(
        logits_1[:, :prefix_len, :],
        logits_2[:, :prefix_len, :],
        atol=1e-5,
    )


def test_model_training_loss_backward(tmp_path):
    tokenizer = ArithmeticTokenizer.create()

    examples = generateExamples(
        op="ADD",
        nExamples=8,
        digitWidth=2,
        split="train",
        seed=123,
        reversedDigits=True,
    )

    path = tmp_path / "debug_add.jsonl"
    writeJsonl(examples, path)

    dataset = ArithmeticJSONLDataset(path, tokenizer=tokenizer)
    batch_examples = [dataset[i] for i in range(4)]

    batch = collateArithmeticBatch(
        batch_examples,
        padId=tokenizer.padId,
    )

    config = TransformerConfig(
        vocabSize=tokenizer.vocabSize,
        maxSeqLen=32,
        nLayers=2,
        dModel=64,
        nHeads=4,
        dMlp=128,
        dropout=0.0,
    )

    model = TinyDecoderOnlyTransformer(config)

    input_ids = batch["inputIds"]
    loss_mask = batch["lossMask"]

    logits = model(input_ids[:, :-1], attentionMask=batch["attentionMask"][:, :-1])
    targets = input_ids[:, 1:]
    shifted_loss_mask = loss_mask[:, 1:]

    token_loss = F.cross_entropy(
        logits.reshape(-1, tokenizer.vocabSize),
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
