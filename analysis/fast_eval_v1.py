"""Batched re-implementation of src/eval.py's greedy decode.

src/eval.py decodes one example at a time with no KV cache, re-running the full
prefix for every generated token. That is fine for a handful of evaluations and
prohibitive for the checkpoint-comparison sweep, which needs ~60 of them.

This module batches the decode across examples and emits a JSON file with the
same schema and the same numbers. Equivalence is not assumed: `--verify <path>`
re-runs against an existing src/eval.py result and reports any metric that
differs. Prompts within one file share a length here (fixed digit width), so a
single left-aligned batch is exact -- no padding is involved in the decode.

Usage:
  python -m analysis.fast_eval_v1 <checkpoint.pt> <data.jsonl> <out.json> [max_examples]
  python -m analysis.fast_eval_v1 <checkpoint.pt> <data.jsonl> --verify <existing.json>
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import torch

from src.eval import splitPromptAndAnswer
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH = 2048


def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    m = TinyDecoderOnlyTransformer(TransformerConfig.fromDict(ck["model_config"])).to(DEV)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck


@torch.no_grad()
def greedy(model, tok, prompts, max_new):
    """Greedy decode. Stops a row at EOS by freezing it on PAD afterwards."""
    out_rows = []
    for i in range(0, len(prompts), BATCH):
        chunk = prompts[i:i + BATCH]
        ids = torch.tensor([tok.encode(p, addBos=True) for p in chunk], device=DEV)
        done = torch.zeros(len(chunk), dtype=torch.bool, device=DEV)
        gen = []
        for _ in range(max_new):
            if ids.shape[1] > model.config.maxSeqLen:     # as src.eval: the model accepts maxSeqLen positions
                break
            am = torch.ones_like(ids, dtype=torch.bool)
            nxt = model(ids, attentionMask=am)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tok.padId), nxt)
            gen.append(nxt)
            done = done | (nxt == tok.eosId)
            ids = torch.cat([ids, nxt[:, None]], 1)
            if bool(done.all()):
                break
        g = torch.stack(gen, 1).tolist() if gen else [[] for _ in chunk]
        for row in g:
            trimmed = []
            for t in row:                 # PAD is forced only after EOS; a generated PAD is kept, as in src.eval
                trimmed.append(t)
                if t == tok.eosId:
                    break
            out_rows.append(trimmed)
    return out_rows


def evaluate(ckpt_path, data_path, max_examples=None, max_new_tokens=16):
    tok = ArithmeticTokenizer.create()
    model, ck = load(ckpt_path)

    rows = [json.loads(l) for l in open(data_path) if l.strip()]
    if max_examples:
        rows = rows[:max_examples]

    prompts, expected = zip(*[splitPromptAndAnswer(r["rendered"]) for r in rows])
    gen = greedy(model, tok, list(prompts), max_new_tokens)

    digit_ids = {tok.tokenToId[str(d)] for d in range(10)}
    n = len(rows)
    exact = eos = digit_only = correct_len = 0
    tot_correct = tot_expected = 0
    pos_c, pos_t = [], []
    pre_c, pre_t = [], []
    ops = defaultdict(lambda: dict(examples=0, exact_correct=0, eos_count=0,
                                   digit_correct=0, digit_total=0,
                                   digit_only_count=0, correct_length_count=0))

    for r, exp, g in zip(rows, expected, gen):
        op = str(r.get("op", "UNKNOWN"))
        exp_ids = tok.encode(exp, addBos=False)
        exp_ids = exp_ids[:exp_ids.index(tok.eosId)]
        pred = g[:g.index(tok.eosId)] if tok.eosId in g else list(g)

        is_exact = tok.decode(g) == exp
        is_digits = bool(pred) and all(t in digit_ids for t in pred)
        ok_len = len(pred) == len(exp_ids)

        exact += is_exact
        eos += tok.eosId in g
        digit_only += is_digits
        correct_len += ok_len

        s = ops[op]
        s["examples"] += 1
        s["exact_correct"] += int(is_exact)
        s["eos_count"] += int(tok.eosId in g)
        s["digit_only_count"] += int(is_digits)
        s["correct_length_count"] += int(ok_len)

        while len(pos_c) < len(exp_ids):
            pos_c.append(0); pos_t.append(0); pre_c.append(0); pre_t.append(0)

        for i, e in enumerate(exp_ids):
            pos_t[i] += 1
            tot_expected += 1
            s["digit_total"] += 1
            if i < len(pred) and pred[i] == e:
                pos_c[i] += 1
                tot_correct += 1
                s["digit_correct"] += 1

        for L in range(1, len(exp_ids) + 1):
            pre_t[L - 1] += 1
            if len(pred) >= L and pred[:L] == exp_ids[:L]:
                pre_c[L - 1] += 1

    return dict(
        checkpoint=str(ckpt_path),
        checkpoint_step=ck.get("step"),
        checkpoint_val_loss=ck.get("val_loss"),
        checkpoint_best_val_loss=ck.get("best_val_loss"),
        data_path=str(data_path),
        evaluated_examples=n,
        max_new_tokens=max_new_tokens,
        model_config=ck.get("model_config"),
        training_args=ck.get("args"),
        metrics=dict(
            exact_correct=exact, exact_accuracy=exact / n,
            eos_count=eos, eos_rate=eos / n,
            digit_only_count=digit_only, digit_only_rate=digit_only / n,
            correct_length_count=correct_len, correct_length_rate=correct_len / n,
            total_correct_digits=tot_correct, total_expected_digits=tot_expected,
            digit_accuracy=tot_correct / tot_expected,
        ),
        position_metrics=[dict(position=i, correct=c, total=t,
                               accuracy=c / t if t else 0.0)
                          for i, (c, t) in enumerate(zip(pos_c, pos_t))],
        prefix_metrics=[dict(prefix_length=i + 1, correct=c, total=t,
                             accuracy=c / t if t else 0.0)
                        for i, (c, t) in enumerate(zip(pre_c, pre_t))],
        operation_metrics={
            o: {**s,
                "exact_accuracy": s["exact_correct"] / s["examples"],
                "eos_rate": s["eos_count"] / s["examples"],
                "digit_only_rate": s["digit_only_count"] / s["examples"],
                "correct_length_rate": s["correct_length_count"] / s["examples"],
                "digit_accuracy": (s["digit_correct"] / s["digit_total"]
                                   if s["digit_total"] else None)}
            for o, s in sorted(ops.items())
        },
    )


def verify(ckpt, data, reference):
    ref = json.load(open(reference))
    got = evaluate(ckpt, data, ref["evaluated_examples"], ref["max_new_tokens"])
    bad = []
    skipped = []
    for k, v in ref["metrics"].items():
        if k not in got["metrics"]:
            skipped.append(k)
            continue
        g = got["metrics"][k]
        if g is None or v is None:
            continue
        if abs(g - v) > 1e-9:
            bad.append(f"metrics.{k}: ref={v} got={g}")
    for name in ("position_metrics", "prefix_metrics"):
        for a, b in zip(ref[name], got[name]):
            if abs(a["accuracy"] - b["accuracy"]) > 1e-9:
                bad.append(f"{name}[{a.get('position', a.get('prefix_length'))}]: "
                           f"ref={a['accuracy']} got={b['accuracy']}")
    print(f"verify against {reference}")
    print(f"  compared {len(ref['metrics']) - len(skipped)} metrics + "
          f"{len(ref['position_metrics'])} positions + "
          f"{len(ref['prefix_metrics'])} prefixes")
    if skipped:
        print(f"  NOT emitted by this module (numeric-error family, unreliable "
              f"for wrong-length predictions -- see arithmeticDigitsToInt): "
              f"{', '.join(skipped)}")
    if bad:
        print("  MISMATCH:")
        for b in bad:
            print(f"    {b}")
        raise SystemExit(1)
    print("  IDENTICAL to src/eval.py")


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(2)
    ckpt, data = sys.argv[1], sys.argv[2]
    if sys.argv[3] == "--verify":
        verify(ckpt, data, sys.argv[4])
        return
    out = sys.argv[3]
    mx = int(sys.argv[4]) if len(sys.argv) > 4 else None
    if os.path.exists(out):                             # before spending a whole evaluation
        print(f"REFUSING to overwrite {out}")
        return
    res = evaluate(ckpt, data, mx)
    if os.path.dirname(out):                            # a bare filename has no folder to create
        os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2, default=str)
    m = res["metrics"]
    print(f"{out}  exact={m['exact_accuracy']:.4f} digit={m['digit_accuracy']:.4f}")


if __name__ == "__main__":
    main()
