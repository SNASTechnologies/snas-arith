"""Variant of src/train.py adding periodic checkpointing.

src/train.py writes only best.pt and final.pt, so a training trajectory
cannot be reconstructed from its checkpoints. This variant adds --ckpt-steps,
which additionally saves step_<n>.pt at the listed steps. Everything else --
the model, the loss, the optimiser, the data path, the seeding, the
best/final logic -- is byte-identical to src/train.py so the new runs stay
comparable to the existing ones.

Usage: same as src.train, plus --ckpt-steps 250,500,1000,...
"""
from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset import ArithmeticJSONLDataset, collateArithmeticBatch
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer
from src.train import plainArgs, useTf32
from src.train import (seedEverything, moveBatchToDevice, computeAnswerOnlyLoss,
                       evaluateLoss, infiniteLoader, saveCheckpoint)














def main() -> None:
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
        "--ckpt-steps",
        type=str,
        default="",
        help="Comma-separated steps at which to also save step_<n>.pt.",
    )

    args = parser.parse_args()

    ckpt_steps = {
        int(x) for x in args.ckpt_steps.split(",") if x.strip()
    }

    seedEverything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = useTf32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    tokenizer = ArithmeticTokenizer.create()

    train_dataset = ArithmeticJSONLDataset(args.train_path, tokenizer=tokenizer)
    val_dataset = ArithmeticJSONLDataset(args.val_path, tokenizer=tokenizer)

    collate_fn = lambda examples: collateArithmeticBatch(
        examples,
        padId=tokenizer.padId,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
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

    n_params = sum(p.numel() for p in model.parameters())

    print(f"Train examples: {len(train_dataset)}")
    print(f"Val examples:   {len(val_dataset)}")
    print(f"Vocab size:     {tokenizer.vocabSize}")
    print(f"Parameters:     {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    train_iter = infiniteLoader(train_loader)

    model.train()

    running_loss = 0.0
    last_val_loss: float | None = None
    best_val_loss = float("inf")
    best_step: int | None = None

    for step in range(1, args.max_steps + 1):
        batch = next(train_iter)
        batch = moveBatchToDevice(batch, device)

        loss = computeAnswerOnlyLoss(
            model=model,
            batch=batch,
            vocabSize=tokenizer.vocabSize,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=args.grad_clip,
        )

        optimizer.step()

        running_loss += loss.item()

        if step in ckpt_steps:
            saveCheckpoint(
                outputDir=args.output_dir,
                filename=f"step_{step:06d}.pt",
                model=model,
                config=config,
                tokenizer=tokenizer,
                args=args,
                step=step,
                valLoss=last_val_loss,
                bestValLoss=(
                    None if best_val_loss == float("inf") else best_val_loss
                ),
            )

        if step == 1 or step % args.log_every == 0:
            if step == 1:
                avg_train_loss = running_loss
            else:
                avg_train_loss = running_loss / args.log_every

            running_loss = 0.0

            print(
                f"step={step:05d} "
                f"train_loss={avg_train_loss:.4f}"
            )

        if step % args.eval_every == 0:
            last_val_loss = evaluateLoss(
                model=model,
                valLoader=val_loader,
                tokenizer=tokenizer,
                device=device,
            )

            print(
                f"step={step:05d} "
                f"val_loss={last_val_loss:.4f}"
            )

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                best_step = step

                saveCheckpoint(
                    outputDir=args.output_dir,
                    filename="best.pt",
                    model=model,
                    config=config,
                    tokenizer=tokenizer,
                    args=args,
                    step=step,
                    valLoss=last_val_loss,
                    bestValLoss=best_val_loss,
                )

                print(
                    f"New best validation loss: "
                    f"{best_val_loss:.4f} at step {best_step}"
                )

    last_val_loss = evaluateLoss(
        model=model,
        valLoader=val_loader,
        tokenizer=tokenizer,
        device=device,
    )

    print(f"final_val_loss={last_val_loss:.4f}")

    if last_val_loss < best_val_loss:
        best_val_loss = last_val_loss
        best_step = args.max_steps

        saveCheckpoint(
            outputDir=args.output_dir,
            filename="best.pt",
            model=model,
            config=config,
            tokenizer=tokenizer,
            args=args,
            step=args.max_steps,
            valLoss=last_val_loss,
            bestValLoss=best_val_loss,
        )

        print(
            f"New best validation loss: "
            f"{best_val_loss:.4f} at final step {best_step}"
        )

    saveCheckpoint(
        outputDir=args.output_dir,
        filename="final.pt",
        model=model,
        config=config,
        tokenizer=tokenizer,
        args=args,
        step=args.max_steps,
        valLoss=last_val_loss,
        bestValLoss=best_val_loss,
    )

    print(f"Best validation loss: {best_val_loss:.4f} at step {best_step}")


if __name__ == "__main__":
    main()
