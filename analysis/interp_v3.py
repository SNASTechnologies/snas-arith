"""Mechanistic analysis with a corrected carry probe. Variant of interp_v1.

Why this variant exists
-----------------------
interp_v1 labelled its "carry into column k" probe with ``min(carry, 9)`` (line
73) and clamped again at the call site (line 134). True carries in 4-digit
schoolbook multiplication reach 35 (at 9999 x 9999), so the 10-way label
collapsed every carry above 9 into a single class. The collapse is not uniform:
measured over 4,000 test items it hits 0.0% of column 0/1/7 labels but 4.8% /
18.2% / 37.8% / 22.2% / 7.1% of columns 2-6. That is worst precisely in the
interior columns where interp_v1 concluded carry information was absent, so the
old result cannot support that conclusion.

What changed
------------
  * primary   : 36-way classification on the TRUE carry, classes 0..35
  * secondary : linear regression on the true carry (MAE, R^2, correlation)
  * tertiary  : 10-way on carry % 10, explicitly labelled as a digit, not a carry
  * columns 0 and 7 are excluded from probe reporting (see SKIP_COLUMNS)
  * balanced accuracy alongside raw accuracy and the majority baseline, because
    per-column majority baselines range from 9.0% to 42.1% and raw accuracy is
    therefore not comparable across columns
  * stratified train/test split by carry class where class counts permit

READ THIS BEFORE INTERPRETING THE PROBE OUTPUT
----------------------------------------------
The remaining columns are NOT clean either. carry_in[k] lies on the causal path to
output digit k, and the probe reads the residual at the position that predicts
digit k. So probe success is entangled with output accuracy by construction:
measured over 10 models, probe R^2 correlates with that model's own teacher-forced
accuracy at the same column at r = +0.917 (column 6) and r = +0.990 (column 7).
Probing an earlier position does not fix it -- there the representation is shaped
by what the model needs for its NEXT token, and a trained model reads below a
random-init one even for a digit sitting literally in the prompt (a_3: 0.417 vs
0.755).

Consequence: this module can show that a quantity is decodable. It CANNOT establish
that a model represents a carry as opposed to predicting the digit that carry
produces. A published claim resting on columns 6/7 of this probe was withdrawn for
exactly this reason. Answering the representation question needs a target that is
not on the causal path to the token being predicted.

The ablation half is unchanged from interp_v1.

Token layout for width-4 MUL (24 tokens):
  0 BOS | 1 MUL | 2 sp | 3-6 a | 7 sp | 8-11 b | 12 sp | 13 '=' | 14 sp | 15-22 digits | 23 EOS
so the residual position that PREDICTS output digit k is index 14+k.

Usage: python -m analysis.interp_v3 <checkpoint.pt> <data.jsonl> <tag> [n]
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W = 4
NPOS = 2 * W
PRED = [14 + k for k in range(NPOS)]
TGT = [15 + k for k in range(NPOS)]

MAX_CARRY = 35          # theoretical maximum for w=4, attained at 9999 x 9999
N_CARRY_CLASS = MAX_CARRY + 1

# Columns excluded from probe reporting, with the reason each is uninformative.
#   0 -- carry into the units column is 0 by definition: one class, 100% majority.
#   7 -- for w=4 no (i,j) has i+j=7, so col[7] is identically 0 and
#        carry_in[7] == answer digit 7 (verified 4000/4000). The probe reads the
#        residual at the position that PREDICTS digit 7, so it would be asked to
#        recover the token the model is about to emit.
SKIP_COLUMNS = (0, 7)
SKIP_REASON = {0: "carry-in is 0 by definition",
               7: "carry_in[7] IS answer digit 7 for w=4 -- circular"}
OUT_DIR = "results/pass5_interp"


# ------------------------------------------------------------------ plumbing

def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    m = TinyDecoderOnlyTransformer(TransformerConfig.fromDict(ck["model_config"])).to(DEV)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck


def batch(rows, tok):
    return torch.tensor([tok.encode(r["rendered"]) for r in rows], device=DEV)


def per_pos_acc(model, ids, hooks=()):
    handles = [h() for h in hooks]
    try:
        with torch.no_grad():
            logits = model(ids)
        pred = logits.argmax(-1)
        return [(pred[:, p] == ids[:, t]).float().mean().item()
                for p, t in zip(PRED, TGT)]
    finally:
        for h in handles:
            h.remove()


def head_hook(model, layer, head):
    blk = model.blocks[layer]
    hd = blk.attn.headDim

    def make():
        def pre(mod, args):
            x = args[0].clone()
            x[:, :, head * hd:(head + 1) * hd] = 0
            return (x,)
        return blk.attn.out_proj.register_forward_pre_hook(pre)
    return make


def mlp_hook(model, layer):
    blk = model.blocks[layer]

    def make():
        return blk.mlp.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    return make


def residuals(model, ids):
    caps = []
    hs = [b.register_forward_hook(lambda m, i, o, c=caps: c.append(o.detach()))
          for b in model.blocks]
    with torch.no_grad():
        model(ids)
    for h in hs:
        h.remove()
    return caps


# ------------------------------------------------------------ carry targets

def carry_targets(rows):
    """TRUE carry into each output column of schoolbook a*b -- never clipped."""
    out = []
    for r in rows:
        da = [int(c) for c in str(r["a"]).zfill(W)][::-1]
        db = [int(c) for c in str(r["b"]).zfill(W)][::-1]
        cols = [0] * (2 * W)
        for i, x in enumerate(da):
            for j, y in enumerate(db):
                cols[i + j] += x * y
        carry, seq = 0, []
        for c in cols:
            seq.append(carry)
            carry = (c + carry) // 10
        out.append(seq)
    t = torch.tensor(out, device=DEV)
    if int(t.max()) > MAX_CARRY:
        raise ValueError(f"carry {int(t.max())} exceeds MAX_CARRY={MAX_CARRY}")
    return t


def stratified_split(y, frac=0.8, seed=0):
    """Per-class 80/20 split. Classes with a single member go to train."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    tr, te = [], []
    for c in y.unique():
        idx = (y == c).nonzero(as_tuple=True)[0].cpu()
        idx = idx[torch.randperm(len(idx), generator=g)]
        k = int(round(frac * len(idx)))
        if len(idx) == 1:
            tr.append(idx)
            continue
        k = max(1, min(k, len(idx) - 1))
        tr.append(idx[:k])
        te.append(idx[k:])
    return torch.cat(tr).to(y.device), torch.cat(te).to(y.device)


def balanced_accuracy(pred, true):
    """Mean per-class recall over the classes present in `true`."""
    recalls = []
    for c in true.unique():
        m = true == c
        recalls.append((pred[m] == c).float().mean().item())
    return sum(recalls) / len(recalls)


# ----------------------------------------------------------------- probes

def probe_classify(X, y, n_class, epochs=400, seed=0):
    tr, te = stratified_split(y, seed=seed)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    lin = torch.nn.Linear(X.shape[1], n_class).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(lin(Xtr), ytr).backward()
        opt.step()

    with torch.no_grad():
        logits = lin(Xte)
        pred = logits.argmax(-1)
        acc = (pred == yte).float().mean().item()
        nll = F.cross_entropy(logits, yte).item()

    counts = torch.bincount(ytr, minlength=n_class)
    maj_class = int(counts.argmax())
    maj = (yte == maj_class).float().mean().item()

    return dict(
        acc=acc,
        balanced_acc=balanced_accuracy(pred, yte),
        majority=maj,
        nll=nll,
        n_classes_train=int((counts > 0).sum()),
        n_classes_test=int(yte.unique().numel()),
        n_test=int(yte.numel()),
    )


def probe_regress(X, y, seed=0, ridge=1e-2):
    """Closed-form ridge regression on the true carry. Reports MAE, R^2, r."""
    yf = y.float()
    tr, te = stratified_split(y, seed=seed)
    Xtr, Xte, ytr, yte = X[tr], X[te], yf[tr], yf[te]
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    ones = torch.ones(Xtr.shape[0], 1, device=X.device)
    A = torch.cat([Xtr, ones], 1)
    reg = ridge * torch.eye(A.shape[1], device=X.device)
    w = torch.linalg.solve(A.T @ A + reg, A.T @ ytr)

    pred = torch.cat([Xte, torch.ones(Xte.shape[0], 1, device=X.device)], 1) @ w
    resid = pred - yte
    ss_res = (resid ** 2).sum()
    ss_tot = ((yte - yte.mean()) ** 2).sum()
    r2 = 1.0 - (ss_res / ss_tot).item() if ss_tot > 0 else float("nan")

    pc, yc = pred - pred.mean(), yte - yte.mean()
    denom = pc.norm() * yc.norm()
    r = (pc @ yc / denom).item() if denom > 0 else float("nan")

    return dict(mae=resid.abs().mean().item(), r2=r2, pearson=r,
                sd_target=yte.std().item(), n_test=int(yte.numel()))


# -------------------------------------------------------------------- main

def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(2)

    ckpt, data, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2000

    tok = ArithmeticTokenizer.create()
    rows = [json.loads(l) for l in open(data)][:n]
    model, ck = load(ckpt)
    nl, nh = ck["model_config"]["n_layers"], ck["model_config"]["n_heads"]
    ids = batch(rows, tok)

    base = per_pos_acc(model, ids)
    print(f"\n=== {tag} :: {ckpt}")
    print(f"baseline teacher-forced per-position acc: {[round(a, 3) for a in base]}")

    print("\n--- ablation attribution (drop in per-position acc, x100) ---")
    print(f"{'component':12s} " + " ".join(f"{'p' + str(i):>6s}" for i in range(NPOS))
          + f" {'mean':>7s}")
    res = {}
    for l in range(nl):
        for h in range(nh):
            a = per_pos_acc(model, ids, [head_hook(model, l, h)])
            d = [100 * (b - x) for b, x in zip(base, a)]
            res[f"L{l}H{h}"] = d
            print(f"L{l}H{h:<9d} " + " ".join(f"{v:6.1f}" for v in d)
                  + f" {sum(d) / len(d):7.2f}")
        a = per_pos_acc(model, ids, [mlp_hook(model, l)])
        d = [100 * (b - x) for b, x in zip(base, a)]
        res[f"L{l}MLP"] = d
        print(f"L{l}MLP{'':<7s} " + " ".join(f"{v:6.1f}" for v in d)
              + f" {sum(d) / len(d):7.2f}")

    caps = residuals(model, ids)
    ct = carry_targets(rows)

    support = {}
    for k in range(NPOS):
        u = ct[:, k].unique()
        support[k] = dict(min=int(u.min()), max=int(u.max()), n_classes=int(u.numel()))
    print("\n--- true carry support per column (n = %d rows) ---" % len(rows))
    for k in range(NPOS):
        s = support[k]
        note = f"  EXCLUDED -- {SKIP_REASON[k]}" if k in SKIP_COLUMNS else ""
        print(f"  column {k} (10^{k}): range {s['min']}..{s['max']}, "
              f"{s['n_classes']} classes{note}")

    probes = {"classify_true": {}, "regress_true": {}, "classify_mod10": {}}
    for li, cap in enumerate(caps):
        print(f"\n--- block{li}: carry INTO column k from the predicting position ---")
        print(f"{'col':>4s} {'acc':>7s} {'bal_acc':>8s} {'major':>7s} {'nll':>7s} "
              f"| {'MAE':>7s} {'R2':>7s} {'r':>7s} | {'mod10 acc':>9s} {'mod10 maj':>9s}")
        for k in range(NPOS):
            if k in SKIP_COLUMNS:
                print(f"{k:>4d} {'--':>7s} {'--':>8s} {'--':>7s} {'--':>7s} "
                      f"| {'--':>7s} {'--':>7s} {'--':>7s} | {'--':>9s} {'--':>9s}"
                      f"   {SKIP_REASON[k]}")
                continue

            X = cap[:, PRED[k], :].float()
            y = ct[:, k].long()

            c = probe_classify(X, y, N_CARRY_CLASS)
            g = probe_regress(X, y)
            m = probe_classify(X, (y % 10), 10)

            probes["classify_true"].setdefault(f"block{li}", {})[k] = c
            probes["regress_true"].setdefault(f"block{li}", {})[k] = g
            probes["classify_mod10"].setdefault(f"block{li}", {})[k] = m

            print(f"{k:>4d} {c['acc']:7.3f} {c['balanced_acc']:8.3f} "
                  f"{c['majority']:7.3f} {c['nll']:7.3f} | {g['mae']:7.3f} "
                  f"{g['r2']:7.3f} {g['pearson']:7.3f} | {m['acc']:9.3f} "
                  f"{m['majority']:9.3f}")

    print("\n  primary = 36-way on TRUE carry (0..35). mod10 is a digit, not a carry.")
    print("  compare balanced_acc against majority; raw acc is not comparable "
          "across columns.")
    print("\n  WARNING -- carry_in[k] is on the causal path to output digit k, and this")
    print("  probe reads the position that PREDICTS digit k. Probe success is entangled")
    print("  with output accuracy (r = +0.92 to +0.99 across models). These numbers do")
    print("  NOT separate 'represents the carry' from 'predicts the digit'. See the")
    print("  module docstring before drawing a representational conclusion.")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"{tag}.json")
    if os.path.exists(out):
        print(f"\nREFUSING to overwrite {out}")
        return
    json.dump(dict(checkpoint=ckpt, data=data, n=len(rows), baseline=base,
                   ablation=res, carry_support=support,
                   excluded_columns=list(SKIP_COLUMNS),
                   excluded_reasons={str(k): v for k, v in SKIP_REASON.items()},
                   circularity_warning=(
                       "carry_in[k] is on the causal path to output digit k and the probe "
                       "reads the position predicting digit k; probe R^2 correlates with "
                       "that model's own accuracy at r = +0.92 to +0.99. Not evidence of "
                       "representation independent of prediction."),
                   max_carry_class=MAX_CARRY,
                   probes=probes), open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
