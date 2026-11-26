"""Trainer with --init-from, for curriculum (sequential) experiments.

v2: supersedes train_curriculum_v1, which called src.train.evaluateLoss with the
wrong keyword names (loader=/vocabSize= instead of valLoader=/tokenizer=). v1
created no run directories before failing.

src/train.py always starts from random init, so sequential ADD/SUB -> MUL training is
not expressible with it. This module reuses src.train's loss, loaders,
checkpointing and seeding, and adds weight initialisation from an existing
checkpoint.

Usage mirrors src.train plus:  --init-from <checkpoint.pt>
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.dataset import ArithmeticJSONLDataset, collateArithmeticBatch
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer
from src.train import (useTf32, seedEverything, moveBatchToDevice, computeAnswerOnlyLoss,
                       evaluateLoss, infiniteLoader, saveCheckpoint)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-path", type=Path, required=True)
    p.add_argument("--val-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--d-mlp", type=int, default=512)
    p.add_argument("--max-seq-len", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--num-workers", type=int, default=0)
    args = p.parse_args()

    if args.output_dir.exists():
        raise SystemExit(f"REFUSING: {args.output_dir} exists")

    seedEverything(args.seed)

    torch.backends.cuda.matmul.allow_tf32 = useTf32   # as src.train does; seeding no longer sets it
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ArithmeticTokenizer.create()
    coll = lambda ex: collateArithmeticBatch(ex, padId=tok.padId)
    tr = DataLoader(ArithmeticJSONLDataset(args.train_path, tokenizer=tok),
                    batch_size=args.batch_size, shuffle=True, collate_fn=coll,
                    num_workers=args.num_workers)
    va = DataLoader(ArithmeticJSONLDataset(args.val_path, tokenizer=tok),
                    batch_size=args.batch_size, shuffle=False, collate_fn=coll,
                    num_workers=args.num_workers)

    cfg = TransformerConfig(vocabSize=tok.vocabSize, maxSeqLen=args.max_seq_len,
                            nLayers=args.n_layers, dModel=args.d_model,
                            nHeads=args.n_heads, dMlp=args.d_mlp, dropout=args.dropout)
    model = TinyDecoderOnlyTransformer(cfg).to(dev)

    if args.init_from is not None:
        ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        src_cfg = ck["model_config"]
        for k in ("n_layers", "d_model", "n_heads", "d_mlp", "max_seq_len", "vocab_size"):
            if src_cfg[k] != cfg.toDict()[k]:
                raise SystemExit(f"init-from config mismatch on {k}: "
                                 f"{src_cfg[k]} vs {cfg.toDict()[k]}")
        model.load_state_dict(ck["model_state_dict"])
        print(f"initialised from {args.init_from} (step {ck['step']}, "
              f"val {ck.get('val_loss')})")
    else:
        print("initialised from random")

    print(f"Train examples: {len(tr.dataset)}  Val examples: {len(va.dataset)}  "
          f"Params: {sum(p_.numel() for p_ in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                            weight_decay=args.weight_decay)
    it = infiniteLoader(tr); model.train()
    run, last, best, best_step = 0.0, None, float("inf"), None

    for step in range(1, args.max_steps + 1):
        b = moveBatchToDevice(next(it), dev)
        loss = computeAnswerOnlyLoss(model=model, batch=b, vocabSize=tok.vocabSize)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        opt.step(); run += loss.item()

        if step == 1 or step % args.log_every == 0:
            print(f"step={step:05d} train_loss={run/(1 if step==1 else args.log_every):.4f}")
            run = 0.0
        if step % args.eval_every == 0:
            last = evaluateLoss(model=model, valLoader=va, tokenizer=tok, device=dev)
            model.train()
            print(f"step={step:05d} val_loss={last:.4f}")
            if last < best:
                best, best_step = last, step
                saveCheckpoint(outputDir=args.output_dir, filename="best.pt", model=model,
                                config=cfg, tokenizer=tok, args=args, step=step,
                                valLoss=last, bestValLoss=best)
    saveCheckpoint(outputDir=args.output_dir, filename="final.pt", model=model, config=cfg,
                    tokenizer=tok, args=args, step=args.max_steps, valLoss=last,
                    bestValLoss=best)
    print(f"final_val_loss={last}  Best validation loss: {best:.4f} at step {best_step}")

if __name__ == "__main__":
    main()
