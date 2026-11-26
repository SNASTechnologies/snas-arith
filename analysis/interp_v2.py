"""Within-model causal attribution at arbitrary digit width and operation.

v2 generalises interp_v1 (which hard-coded the width-4 MUL token layout) so the same
ablation attribution can be computed for ADD, SUB and MUL at any width. It supports the
within-model analysis: identify components causally responsible for ADD/SUB
place-value / magnitude, then ablate those SAME components during MUL leading-digit
prediction, within one model. No cross-model activation patching.

Token layout for width w, result width rw:
  0 BOS | 1 OP | 2 sp | 3..2+w a | 3+w sp | 4+w..3+2w b | 4+2w sp | 5+2w '=' | 6+2w sp
  | 7+2w..6+2w+rw result | EOS
so result digit k sits at 7+2w+k and is PREDICTED from index 6+2w+k.

Usage: python -m analysis.interp_v2 <ckpt> <data.jsonl> <tag> <width> <result_width> [n]
"""
from __future__ import annotations
import json, os, sys, torch
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load(p):
    ck = torch.load(p, map_location=DEV, weights_only=False)
    m = TinyDecoderOnlyTransformer(TransformerConfig.fromDict(ck["model_config"])).to(DEV)
    m.load_state_dict(ck["model_state_dict"]); m.eval()
    return m, ck

def per_pos(model, ids, pred_idx, tgt_idx, hooks=()):
    hs = [h() for h in hooks]
    try:
        with torch.no_grad(): lg = model(ids)
        pr = lg.argmax(-1)
        return [(pr[:, p] == ids[:, t]).float().mean().item() for p, t in zip(pred_idx, tgt_idx)]
    finally:
        for h in hs: h.remove()

def head_hook(model, l, h):
    blk = model.blocks[l]; hd = blk.attn.headDim
    def mk():
        def pre(mod, args):
            x = args[0].clone(); x[:, :, h*hd:(h+1)*hd] = 0; return (x,)
        return blk.attn.out_proj.register_forward_pre_hook(pre)
    return mk

def mlp_hook(model, l):
    blk = model.blocks[l]
    def mk(): return blk.mlp.register_forward_hook(lambda m,i,o: torch.zeros_like(o))
    return mk

def main():
    ckpt, data, tag, w, rw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
    tok = ArithmeticTokenizer.create()
    rows = [json.loads(l) for l in open(data)][:n]
    ids = torch.tensor([tok.encode(r["rendered"]) for r in rows], device=DEV)
    pred = [6 + 2*w + k for k in range(rw)]
    tgt  = [7 + 2*w + k for k in range(rw)]
    model, ck = load(ckpt)
    nl, nh = ck["model_config"]["n_layers"], ck["model_config"]["n_heads"]

    base = per_pos(model, ids, pred, tgt)
    print(f"\n=== {tag} :: {os.path.basename(os.path.dirname(ckpt))} on {os.path.basename(data)} "
          f"(w={w}, rw={rw}, n={len(rows)})")
    print(f"baseline per-position: {[round(a,3) for a in base]}   LEADING (p{rw-1}) = {base[-1]:.3f}")

    comps, attrib = [], {}
    for l in range(nl):
        for h in range(nh): comps.append((f"L{l}H{h}", head_hook(model, l, h)))
        comps.append((f"L{l}MLP", mlp_hook(model, l)))
    print(f"{'component':10s} " + " ".join(f"{'p'+str(i):>7s}" for i in range(rw)))
    for name, hk in comps:
        a = per_pos(model, ids, pred, tgt, [hk])
        d = [100*(b-x) for b, x in zip(base, a)]
        attrib[name] = d
        print(f"{name:10s} " + " ".join(f"{v:7.1f}" for v in d))

    out = f"results/pass3_interp/{tag}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out): print(f"REFUSING to overwrite {out}")
    else:
        json.dump(dict(checkpoint=ckpt, data=data, width=w, result_width=rw,
                       n=len(rows), baseline=base, attribution=attrib), open(out,"w"), indent=2)
        print(f"wrote {out}")

main()
