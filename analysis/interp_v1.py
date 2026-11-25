"""Mechanistic analysis of trained arithmetic transformers.

Teacher-forced per-position accuracy + component ablation attribution + linear
probes for carry state. Rebuilds the model from the checkpoint's own model_config
using src.model.

Token layout for width-4 MUL (24 tokens):
  0 BOS | 1 MUL | 2 sp | 3-6 a | 7 sp | 8-11 b | 12 sp | 13 '=' | 14 sp | 15-22 digits | 23 EOS
so the residual stream position that PREDICTS output digit k is index 14+k.

Usage: python -m analysis.interp_v1 <checkpoint.pt> <data.jsonl> <tag> [n]
"""
from __future__ import annotations
import json, sys, torch, torch.nn.functional as F
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W = 4; NPOS = 2 * W                      # 8 output digits
PRED = [14 + k for k in range(NPOS)]     # residual index predicting digit k
TGT  = [15 + k for k in range(NPOS)]     # index of digit k itself

def load(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    m = TinyDecoderOnlyTransformer(TransformerConfig.fromDict(ck["model_config"])).to(DEV)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, ck

def batch(rows, tok):
    ids = torch.tensor([tok.encode(r["rendered"]) for r in rows], device=DEV)
    return ids

def per_pos_acc(model, ids, hooks=()):
    handles = [h() for h in hooks]
    try:
        with torch.no_grad():
            logits = model(ids)
        pred = logits.argmax(-1)
        acc = []
        for p, t in zip(PRED, TGT):
            acc.append((pred[:, p] == ids[:, t]).float().mean().item())
        return acc
    finally:
        for h in handles: h.remove()

def head_hook(model, layer, head):
    blk = model.blocks[layer]; hd = blk.attn.headDim
    def make():
        def pre(mod, args):
            x = args[0].clone()
            x[:, :, head*hd:(head+1)*hd] = 0
            return (x,)
        return blk.attn.out_proj.register_forward_pre_hook(pre)
    return make

def mlp_hook(model, layer):
    blk = model.blocks[layer]
    def make():
        return blk.mlp.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    return make

def carry_targets(rows):
    """Carry INTO each output column of schoolbook a*b."""
    out = []
    for r in rows:
        da = [int(c) for c in str(r["a"]).zfill(W)][::-1]
        db = [int(c) for c in str(r["b"]).zfill(W)][::-1]
        cols = [0]*(2*W)
        for i,x in enumerate(da):
            for j,y in enumerate(db): cols[i+j] += x*y
        carry, seq = 0, []
        for c in cols:
            seq.append(min(carry, 9)); carry = (c + carry)//10
        out.append(seq)
    return torch.tensor(out, device=DEV)

def residuals(model, ids):
    """Residual stream after each block, at the predicting positions."""
    caps = []
    hs = [b.register_forward_hook(lambda m,i,o,c=caps: c.append(o.detach())) for b in model.blocks]
    with torch.no_grad(): model(ids)
    for h in hs: h.remove()
    return caps

def probe(X, y, n_class, epochs=300):
    """Train a linear probe; return held-out accuracy and majority baseline."""
    n = X.shape[0]; ntr = int(0.8*n)
    Xtr, Xte, ytr, yte = X[:ntr], X[ntr:], y[:ntr], y[ntr:]
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True)+1e-6
    Xtr, Xte = (Xtr-mu)/sd, (Xte-mu)/sd
    lin = torch.nn.Linear(X.shape[1], n_class).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(lin(Xtr), ytr).backward(); opt.step()
    with torch.no_grad():
        acc = (lin(Xte).argmax(-1) == yte).float().mean().item()
    maj = torch.bincount(ytr, minlength=n_class).max().item()/ntr
    return acc, maj

def main():
    ckpt, data, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    tok = ArithmeticTokenizer.create()
    rows = [json.loads(l) for l in open(data)][:n]
    model, ck = load(ckpt)
    nl = ck["model_config"]["n_layers"]; nh = ck["model_config"]["n_heads"]
    ids = batch(rows, tok)

    base = per_pos_acc(model, ids)
    print(f"\n=== {tag} :: {ckpt}")
    print(f"baseline teacher-forced per-position acc: {[round(a,3) for a in base]}")

    print(f"\n--- ablation attribution (drop in per-position acc, x100) ---")
    print(f"{'component':12s} " + " ".join(f"{'p'+str(i):>6s}" for i in range(NPOS)) + f" {'mean':>7s}")
    res = {}
    for l in range(nl):
        for h in range(nh):
            a = per_pos_acc(model, ids, [head_hook(model, l, h)])
            d = [100*(b-x) for b,x in zip(base,a)]; res[f"L{l}H{h}"]=d
            print(f"L{l}H{h:<9d} " + " ".join(f"{v:6.1f}" for v in d) + f" {sum(d)/len(d):7.2f}")
        a = per_pos_acc(model, ids, [mlp_hook(model, l)])
        d = [100*(b-x) for b,x in zip(base,a)]; res[f"L{l}MLP"]=d
        print(f"L{l}MLP{'':<7s} " + " ".join(f"{v:6.1f}" for v in d) + f" {sum(d)/len(d):7.2f}")

    print(f"\n--- linear probe: carry INTO column k, from residual at predicting position ---")
    caps = residuals(model, ids)
    ct = carry_targets(rows)
    print(f"{'layer':8s} " + " ".join(f"{'p'+str(i):>13s}" for i in range(NPOS)))
    probes={}
    for li, cap in enumerate(caps):
        cells=[]
        for k in range(NPOS):
            X = cap[:, PRED[k], :].float()
            y = ct[:, k].clamp(0, 9).long()
            acc, maj = probe(X, y, 10)
            cells.append(f"{acc:.2f}/{maj:.2f}")
        probes[f"block{li}"]=cells
        print(f"block{li:<3d} " + " ".join(f"{c:>13s}" for c in cells))
    print("  (probe acc / majority-class baseline)")

    out=f"results/pass1_step7/{tag}.json"
    import os; os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): print(f"REFUSING to overwrite {out}")
    else:
        json.dump(dict(checkpoint=ckpt, data=data, n=len(rows), baseline=base,
                       ablation=res, carry_probe=probes), open(out,"w"), indent=2)
        print(f"wrote {out}")

main()
