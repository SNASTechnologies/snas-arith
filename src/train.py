from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import ArithmeticJSONLDataset, collateArithmeticBatch
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer


bestCheckpointName = "best.pt"
finalCheckpointName = "final.pt"
useTf32 = True


def seedEverything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def moveBatchToDevice(batch: dict, device: torch.device) -> dict:
    return {
        **batch,
        "inputIds": batch["inputIds"].to(device),
        "lossMask": batch["lossMask"].to(device),
        "attentionMask": batch["attentionMask"].to(device),
    }


def computeAnswerOnlyLoss(
    model: TinyDecoderOnlyTransformer,
    batch: dict,
    vocabSize: int,
) -> torch.Tensor:
    inputIds = batch["inputIds"]
    lossMask = batch["lossMask"]
    attentionMask = batch["attentionMask"]

    logits = model(inputIds[:, :-1], attentionMask=attentionMask[:, :-1])

    targets = inputIds[:, 1:]
    targetMask = lossMask[:, 1:]

    tokenLoss = F.cross_entropy(
        logits.reshape(-1, vocabSize),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)

    return (tokenLoss * targetMask).sum() / targetMask.sum().clamp_min(1.0)


@torch.no_grad()
def evaluateLoss(
    model: TinyDecoderOnlyTransformer,
    valLoader: DataLoader,
    tokenizer: ArithmeticTokenizer,
    device: torch.device,
    maxBatches: int | None = None,
    tokenWeighted: bool = False,
) -> float:
    model.eval()

    totalLoss = 0.0
    totalWeight = 0.0
    totalBatches = 0

    for batchIndex, batch in enumerate(valLoader):
        if maxBatches is not None and batchIndex >= maxBatches:
            break

        batch = moveBatchToDevice(batch, device)
        loss = computeAnswerOnlyLoss(model, batch, tokenizer.vocabSize)

        weight = batch["lossMask"][:, 1:].sum().item() if tokenWeighted else 1.0

        totalLoss += loss.item() * weight
        totalWeight += weight
        totalBatches += 1

    model.train()

    if totalBatches == 0:
        raise ValueError("Validation loader produced zero batches.")

    return totalLoss / totalWeight


def infiniteLoader(loader: DataLoader) -> Iterator[dict]:
    while True:
        yield from loader


def plainArgs(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def saveCheckpoint(
    *,
    outputDir: Path,
    filename: str,
    model: TinyDecoderOnlyTransformer,
    config: TransformerConfig,
    tokenizer: ArithmeticTokenizer,
    args: argparse.Namespace,
    step: int,
    valLoss: float | None,
    bestValLoss: float | None = None,
) -> None:
    outputDir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "model_config": config.toDict(),
        "token_to_id": tokenizer.tokenToId,
        "args": plainArgs(args),
        "val_loss": valLoss,
        "best_val_loss": bestValLoss,
    }

    checkpointPath = outputDir / filename
    torch.save(checkpoint, checkpointPath)

    print(f"Saved checkpoint to {checkpointPath}")


def parseArgs() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--train-path", type=Path, required=True)
    parser.add_argument("--val-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)

    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-mlp", type=int, default=512)
    parser.add_argument("--max-seq-len", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)

    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)

    parser.add_argument(
        "--token-weighted-val-loss",
        action="store_true",
        help="Average validation loss over answer tokens instead of over batches.",
    )

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    if args.log_every <= 0:
        raise ValueError("--log-every must be positive.")

    if args.eval_every <= 0:
        raise ValueError("--eval-every must be positive.")

    seedEverything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = useTf32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = ArithmeticTokenizer.create()

    trainDataset = ArithmeticJSONLDataset(args.train_path, tokenizer=tokenizer)
    valDataset = ArithmeticJSONLDataset(args.val_path, tokenizer=tokenizer)

    collate = partial(collateArithmeticBatch, padId=tokenizer.padId)

    trainLoader = DataLoader(
        trainDataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        drop_last=False,
    )

    valLoader = DataLoader(
        valDataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        drop_last=False,
    )

    config = TransformerConfig(
        vocabSize=tokenizer.vocabSize,
        maxSeqLen=args.max_seq_len,
        nLayers=args.n_layers,
        dModel=args.d_model,
        nHeads=args.n_heads,
        dMlp=args.d_mlp,
        dropout=args.dropout,
    )

    model = TinyDecoderOnlyTransformer(config).to(device)
    paramCount = sum(param.numel() for param in model.parameters())

    print(f"Train examples: {len(trainDataset)}")
    print(f"Val examples:   {len(valDataset)}")
    print(f"Vocab size:     {tokenizer.vocabSize}")
    print(f"Parameters:     {paramCount:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    save = partial(
        saveCheckpoint,
        outputDir=args.output_dir,
        model=model,
        config=config,
        tokenizer=tokenizer,
        args=args,
    )

    validate = partial(
        evaluateLoss,
        model=model,
        valLoader=valLoader,
        tokenizer=tokenizer,
        device=device,
        tokenWeighted=args.token_weighted_val_loss,
    )

    trainBatches = infiniteLoader(trainLoader)
    model.train()

    runningLoss = 0.0
    windowSteps = 0
    lastValLoss: float | None = None
    bestValLoss = float("inf")
    bestStep: int | None = None

    for step in range(1, args.max_steps + 1):
        batch = moveBatchToDevice(next(trainBatches), device)
        loss = computeAnswerOnlyLoss(model, batch, tokenizer.vocabSize)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()

        runningLoss += loss.item()
        windowSteps += 1

        if step == 1 or step % args.log_every == 0:
            averageLoss = runningLoss / windowSteps
            runningLoss = 0.0
            windowSteps = 0

            print(f"step={step:05d} train_loss={averageLoss:.4f}")

        if step % args.eval_every == 0:
            lastValLoss = validate()
            print(f"step={step:05d} val_loss={lastValLoss:.4f}")

            if lastValLoss < bestValLoss:
                bestValLoss = lastValLoss
                bestStep = step

                save(
                    filename=bestCheckpointName,
                    step=step,
                    valLoss=lastValLoss,
                    bestValLoss=bestValLoss,
                )

                print(f"New best validation loss: {bestValLoss:.4f} at step {bestStep}")

    lastValLoss = validate()
    print(f"final_val_loss={lastValLoss:.4f}")

    if lastValLoss < bestValLoss:
        bestValLoss = lastValLoss
        bestStep = args.max_steps

        save(
            filename=bestCheckpointName,
            step=args.max_steps,
            valLoss=lastValLoss,
            bestValLoss=bestValLoss,
        )

        print(
            f"New best validation loss: "
            f"{bestValLoss:.4f} at final step {bestStep}"
        )

    save(
        filename=finalCheckpointName,
        step=args.max_steps,
        valLoss=lastValLoss,
        bestValLoss=bestValLoss,
    )

    print(f"Best validation loss: {bestValLoss:.4f} at step {bestStep}")


if __name__ == "__main__":
    main()
