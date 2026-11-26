"""Generate every canonical Paper-1 table from result files. Idempotent.

No number in a paper table should be typed by hand. Each table is emitted twice:
  <id>_<name>.tsv  full precision, machine-readable, one row per record
  <id>_<name>.md   rounded for reading

Every table carries a provenance header naming the files it was built from.
Re-running regenerates everything; each table is independent, so an interrupted
run resumes by simply running again.

Usage: python -m analysis.paper.make_tables [table_id ...]
"""
from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import re
import statistics as st
import sys

from analysis.stats_v1 import holm, mean_ci, paired_t

OUT = "tables"
REG: dict[str, tuple] = {}


def table(tid, name):
    def deco(fn):
        REG[tid] = (name, fn)
        return fn
    return deco


def emit(tid, name, header, rows, provenance, note=""):
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f"{tid}_{name}")
    with open(base + ".tsv", "w") as f:
        f.write(f"# table {tid}: {name}\n")
        for p in provenance:
            f.write(f"# source: {p}\n")
        if note:
            f.write(f"# note: {note}\n")
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join("" if c is None else str(c) for c in r) + "\n")

    def fmt(c):
        if c is None:
            return ""
        if isinstance(c, float):
            return f"{c:.4g}"
        return str(c)

    with open(base + ".md", "w") as f:
        f.write(f"**Table {tid} — {name}**\n\n")
        if note:
            f.write(f"{note}\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(c) for c in r) + " |\n")
        f.write("\n*sources: " + "; ".join(provenance) + "*\n")
    print(f"  {tid:5s} {name:34s} {len(rows):3d} rows -> {base}.tsv/.md")
    return base


# ------------------------------------------------------------------ helpers

def jload(p):
    return json.load(open(p))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows_of(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def seed_of(fn):
    m = re.search(r"_s(\d+)", os.path.basename(fn))
    return int(m.group(1)) if m else None


def collect(pattern, extract):
    """seed -> value, over eval JSONs matching a glob."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        s = seed_of(f)
        if s is None:
            continue
        out[s] = extract(jload(f))
    return out


P7 = lambda d: 100 * d["position_metrics"][-1]["accuracy"]
EX = lambda d: 100 * d["metrics"]["exact_accuracy"]
DG = lambda d: 100 * d["operation_metrics"]["MUL"]["digit_accuracy"]
POS = lambda d: [100 * p["accuracy"] for p in d["position_metrics"]]
MID = lambda d: st.mean([100 * d["position_metrics"][i]["accuracy"] for i in (2, 3, 4, 5)])


def paired_row(label, A, B, endpoint_name):
    seeds = sorted(set(A) & set(B))
    d = [A[s] - B[s] for s in seeds]
    m, sd, h = mean_ci(d)
    t, p, df = paired_t(d)
    return [label, endpoint_name, len(seeds), st.mean([A[s] for s in seeds]),
            st.mean([B[s] for s in seeds]), m, m - h, m + h, sd, p,
            ";".join(f"{x:.4f}" for x in d)]


PAIRED_HDR = ["condition", "endpoint", "n", "arm_mean", "control_mean", "delta",
              "ci_lo", "ci_hi", "sd_of_diffs", "p_uncorrected", "per_seed_diffs"]


# ------------------------------------------------------------------- tables

@table("T01", "architecture")
def t01():
    import torch
    from src.model import TinyDecoderOnlyTransformer, TransformerConfig
    from src.tokenizer import ArithmeticTokenizer
    tok = ArithmeticTokenizer.create()
    rows = []
    for lab, (L, d, H, M) in [("baseline", (2, 128, 4, 512)), ("L4 d128", (4, 128, 4, 512)),
                              ("L2 d256", (2, 256, 4, 1024)), ("L8 d128", (8, 128, 4, 512)),
                              ("L4 d256", (4, 256, 4, 1024))]:
        m = TinyDecoderOnlyTransformer(TransformerConfig(
            vocabSize=tok.vocabSize, maxSeqLen=32, nLayers=L, dModel=d,
            nHeads=H, dMlp=M, dropout=0.0))
        rows.append([lab, L, d, H, M, 32, tok.vocabSize,
                     sum(p.numel() for p in m.parameters())])
    return emit("T01", "architecture",
                ["variant", "n_layers", "d_model", "n_heads", "d_mlp", "max_seq_len",
                 "vocab_size", "parameters"], rows,
                ["src/model.py", "src/tokenizer.py"],
                "Parameter counts recomputed from source. Decoder-only, pre-LN, learned "
                "absolute positions, GELU MLP, no dropout, no weight tying.")


@table("T02", "datasets")
def t02():
    rows = []
    for f in sorted(glob.glob("data/**/*.jsonl", recursive=True)):
        r = rows_of(f)
        ops = {}
        for x in r:
            ops[x["op"]] = ops.get(x["op"], 0) + 1
        pairs = {(x["a"], x["b"]) for x in r}
        rows.append([f, len(r), len(pairs), len({x["result"] for x in r}),
                     ";".join(f"{k}={v}" for k, v in sorted(ops.items())),
                     r[0].get("digit_width"), sha(f)[:16]])
    return emit("T02", "datasets",
                ["path", "rows", "unique_pairs", "unique_products", "op_counts",
                 "digit_width", "sha256_16"], rows,
                ["data/"],
                "Every JSONL corpus in the project with row counts and content hash.")


@table("T03", "leakage_audit")
def t03():
    groups = {}
    for f in glob.glob("data/*/*.jsonl"):
        groups.setdefault(os.path.dirname(f), []).append(f)
    rows = []
    for d, fs in sorted(groups.items()):
        sets = {}
        for f in fs:
            m = re.search(r"_(train|val|test)\.jsonl$", f)
            if m:
                r = rows_of(f)
                # key on (op, a, b): the same operand pair legitimately appears
                # under two operations, and conflating them invents overlap.
                sets[m.group(1)] = ({(x["op"], x["a"], x["b"]) for x in r},
                                    {(x["op"], x["result"]) for x in r})
        for a, b in itertools.combinations(sorted(sets), 2):
            (pa, qa), (pb, qb) = sets[a], sets[b]
            n = min(len(pa), len(pb))
            if not n:
                continue
            ordered = len(pa & pb)
            commuted = len({(o, y, x) for o, x, y in pa} & pb)
            product = len(qa & qb)
            rows.append([d, f"{a}/{b}", len(pa), len(pb), ordered,
                         100 * ordered / n, commuted, 100 * commuted / n,
                         product, 100 * product / n])
    return emit("T03", "leakage_audit",
                ["dataset", "pair", "n_a", "n_b", "ordered_overlap", "ordered_pct",
                 "commuted_overlap", "commuted_pct", "product_overlap", "product_pct"],
                rows, ["data/"],
                "Ordered-pair, commuted-twin and product-value overlap between every "
                "split pair. Percentages are of the smaller split.")


@table("T06", "source_task_accuracy")
def t06():
    rows = []
    for lab, pat in [("A_exp (100k add/sub)", "runs/p4r2_A_exp_mul100_s{}/final.pt"),
                     ("structured control", "runs/p5_structured_mul100_s{}/final.pt"),
                     ("shuffled control", "runs/p5_shuffled_mul100_s{}/final.pt")]:
        for s in [101, 123, 202, 456, 789]:
            ck = pat.format(s)
            if not os.path.exists(ck):
                continue
            from analysis.fast_eval_v1 import evaluate
            add = ("data/pass5/structured_add_test.jsonl"
                   if "structured" in lab else "data/add4_sampled/add_test.jsonl")
            sub = ("data/pass5/structured_sub_test.jsonl"
                   if "structured" in lab else "data/sub4_sampled/sub_test.jsonl")
            a = evaluate(ck, add, 2000)
            b = evaluate(ck, sub, 2000)
            rows.append([lab, s, EX(a), 100 * a["metrics"]["digit_accuracy"],
                         EX(b), 100 * b["metrics"]["digit_accuracy"]])
    return emit("T06", "source_task_accuracy",
                ["arm", "seed", "ADD_exact", "ADD_digit", "SUB_exact", "SUB_digit"],
                rows, ["runs/", "data/add4_sampled/", "data/pass5/"],
                "Each arm on its OWN auxiliary task. The structured arm is scored on its "
                "synthetic targets; shuffled is scored on real ADD/SUB, where it must fail.")


@table("T10", "transfer_2d_mul100")
def t10():
    A = {**collect("results/pass3/p3p3_addsub_mul100_s*_final.json", P7),
         **collect("results/pass4/p4r3_addsub_mul100_s*_MUL.json", P7)}
    B = {**collect("results/pass3/p3p3_mul100only_s*_final.json", P7),
         **collect("results/pass4/p4r3_mul100only_s*_MUL.json", P7)}
    Ae = {**collect("results/pass3/p3p3_addsub_mul100_s*_final.json", EX),
          **collect("results/pass4/p4r3_addsub_mul100_s*_MUL.json", EX)}
    Be = {**collect("results/pass3/p3p3_mul100only_s*_final.json", EX),
          **collect("results/pass4/p4r3_mul100only_s*_MUL.json", EX)}
    rows = [paired_row("2d MUL100 (final)", A, B, "p3 MSP"),
            paired_row("2d MUL100 (final)", Ae, Be, "exact")]
    return emit("T10", "transfer_2d_mul100", PAIRED_HDR, rows,
                ["results/pass3/", "results/pass4/"],
                "Clean product-disjoint split. Mixed vs MUL-only, step-matched at 5,000 "
                "steps; the control receives ~121x more MUL presentations.")


@table("T11", "transfer_2d_mul1000")
def t11():
    g = "results/pass3/p3p4_{}_s*_final.json"
    rows = []
    for lab, ex in [("p3 MSP", P7), ("p2", lambda d: POS(d)[2]), ("exact", EX)]:
        rows.append(paired_row("2d MUL1000 (final)",
                               collect(g.format("addsub_mul1000"), ex),
                               collect(g.format("mul1000only"), ex), lab))
    return emit("T11", "transfer_2d_mul1000", PAIRED_HDR, rows,
                ["results/pass3/"], "Clean product-disjoint split, 5 seeds.")


@table("T12", "transfer_4d_mul100")
def t12():
    g = "results/pass5_checkpoint_comparison/{}_s*_final.json"
    rows = []
    for lab, ex in [("p7 MSP", P7), ("p6", lambda d: POS(d)[6]),
                    ("interior MID(2-5)", MID), ("digit", DG), ("exact", EX)]:
        rows.append(paired_row("4d MUL100 (final)",
                               collect(g.format("p4r2_A_exp_mul100"), ex),
                               collect(g.format("p4r2_mulonly_mul100"), ex), lab))
    return emit("T12", "transfer_4d_mul100", PAIRED_HDR, rows,
                ["results/pass5_checkpoint_comparison/"],
                "NOT step-matched: mixed 20,000 steps vs control 1,818. See T14.")


@table("T14", "three_arm_control")
def t14():
    g = "results/pass5_checkpoint_comparison/{}_s*_{}.json"
    arms = {"real": "p4r2_A_exp_mul100", "structured": "p5_structured_mul100",
            "shuffled": "p5_shuffled_mul100", "control": "p4r2_mulonly_mul100"}
    rows = []
    for ck in ("final", "best"):
        for a, b in [("real", "structured"), ("real", "shuffled"),
                     ("structured", "shuffled"), ("real", "control"),
                     ("structured", "control"), ("shuffled", "control")]:
            matched = "yes" if "control" not in (a, b) else "NO (20000 vs 1818 steps)"
            for lab, ex in [("p7 MSP", P7), ("interior MID(2-5)", MID), ("exact", EX)]:
                r = paired_row(f"{a} - {b} [{ck}]",
                               collect(g.format(arms[a], ck), ex),
                               collect(g.format(arms[b], ck), ex), lab)
                rows.append(r + [matched])
    return emit("T14", "three_arm_control", PAIRED_HDR + ["steps_matched"], rows,
                ["results/pass5_checkpoint_comparison/"],
                "Arms matched on steps, MUL presentations, unique MUL, prompts, widths, "
                "row order and seed; only auxiliary answer content differs. Contrasts "
                "against 'control' are step-confounded and excluded from the decomposition.")


@table("T15", "best_vs_final")
def t15():
    pairs = [("2d MUL100", "results/pass5_checkpoint_comparison/p4r3_addsub_mul100_s*_{}.json",
              "results/pass5_checkpoint_comparison/p4r3_mul100only_s*_{}.json"),
             ("4d MUL100", "results/pass5_checkpoint_comparison/p4r2_A_exp_mul100_s*_{}.json",
              "results/pass5_checkpoint_comparison/p4r2_mulonly_mul100_s*_{}.json"),
             ("4d real-structured", "results/pass5_checkpoint_comparison/p4r2_A_exp_mul100_s*_{}.json",
              "results/pass5_checkpoint_comparison/p5_structured_mul100_s*_{}.json")]
    rows = []
    for lab, pa, pb in pairs:
        for endp, ex in [("MSP", P7), ("digit", DG), ("exact", EX)]:
            got = {}
            for ck in ("best", "final"):
                A, B = collect(pa.format(ck), ex), collect(pb.format(ck), ex)
                if not (A and B):
                    continue
                seeds = sorted(set(A) & set(B))
                d = [A[s] - B[s] for s in seeds]
                m, _, h = mean_ci(d)
                _, p, _ = paired_t(d)
                got[ck] = (m, m - h, m + h, p, len(seeds))
            if len(got) == 2:
                bm, bl, bh, bp, n = got["best"]
                fm, fl, fh, fp, _ = got["final"]
                rows.append([lab, endp, n, bm, bl, bh, bp, fm, fl, fh, fp,
                             fm - bm, "same" if bm * fm > 0 else "SIGN FLIP"])
    return emit("T15", "best_vs_final",
                ["condition", "endpoint", "n", "best_delta", "best_lo", "best_hi",
                 "best_p", "final_delta", "final_lo", "final_hi", "final_p",
                 "final_minus_best", "direction"], rows,
                ["results/pass5_checkpoint_comparison/"],
                "Checkpoint sensitivity of every headline contrast.")


@table("T19", "null_models")
def t19():
    import subprocess
    out = subprocess.run([sys.executable, "-m", "analysis.nullmodels_v1",
                          "data/mul4_pool/mul_test.jsonl"],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.split("\n"):
        m = re.match(r"^(.+?)\s+digit=\s*([\d.]+)\s+MID=\s*([\d.]+)\s+exact=\s*([\d.]+)", line)
        if m:
            pos = re.search(r"per-pos=\[(.*?)\]", line)
            rows.append([m.group(1).strip(), float(m.group(2)), float(m.group(3)),
                         float(m.group(4)), pos.group(1) if pos else ""])
    return emit("T19", "null_models",
                ["predictor", "digit_pct", "interior_MID_pct", "exact_pct", "per_position"],
                rows, ["analysis/nullmodels_v1.py", "data/mul4_pool/mul_test.jsonl"],
                "Non-computing floors, fitted on an independent 200,000-example sample "
                "(random.Random(0)) and scored on the held-out test set.")


@table("T22", "defect_log")
def t22():
    D = [
        ("2-digit product/commuted leakage", "804/1000 commuted, 91.5% product",
         "WITHDRAWN", "clean product-disjoint split rebuilt; all three overlaps = 0"),
        ("dense 2d MUL 99.10% headline", "largely retrieval",
         "CORRECTED", "95.41% on the 196 genuinely novel pairs"),
        ("carry probe labelled min(carry,9)", "true carries reach 35",
         "WITHDRAWN", "collapse maximal (37.8%) exactly at the concluding columns"),
        ("carry probe target circular", "carry_in[7] IS answer digit 7 (4000/4000)",
         "WITHDRAWN", "no carry claim made in either direction"),
        ("total causal mass 6.7x", "sum of ablation drops is not a decomposition",
         "WITHDRAWN", "replaced by mediation; then mediation itself found headroom-confounded"),
        ("circuit sharing cosine +0.860", "seed-averaged; permutation floor +0.331",
         "WITHDRAWN", "per-seed +0.610, p=0.129; within-task control exceeds it"),
        ("TF32 documented as disabled", "enabled at src/train.py:26",
         "CORRECTED", "methods corrected; identical across arms so no comparison affected"),
        ("sequence length 8+4w blanket", "MUL-specific",
         "CORRECTED", "8+2w+rw with per-operation forms"),
        ("T95 lookup truncation", "silent fallback t=2.0 above a cut",
         "CORRECTED", "stats_v1 exact t; 2 report intervals regenerated"),
        ("paired_t p=0 on zero-variance", "zero effect reported as maximally significant",
         "CORRECTED", "returns p=1; 4 regression tests; 6 comparisons regenerated"),
        ("legacy 15-seed CI irreproducible", "[+18.33,+25.06] matched no current code path",
         "TRACED", "t clamped to the table's largest key (df=9, t=2.262) on the df=14 se; reproduces both bounds exactly. Superseded by [+18.51,+24.88]"),
        ("'converged ceiling' at 200k", "no training log survives",
         "CORRECTED", "'best observed under the tested recipe'"),
        ("'independent variable did not move'", "it moved; the endpoint saturated",
         "CORRECTED", "rephrased as source-task endpoint saturation"),
        ("scaling table checkpoint mix", "best-only, best steps 1,000-154,000",
         "CORRECTED", "both best and final columns; labelled an envelope"),
        ("GPU training non-deterministic", "2.5e-3 weight divergence at one seed",
         "DOCUMENTED", "no determinism flags set; pairing is by run index"),
        ("project not under version control", ".gitignore was '*', no git repo",
         "CORRECTED", "git initialised, tagged paper1-experiments-frozen"),
        ("num_workers>0 lambda collate", "pickling failure",
         "DOCUMENTED", "num_workers=0 used throughout"),
        ("probe generator v1 / curriculum v1", "crashed, superseded",
         "DOCUMENTED", "superseded by v2"),
        ("missing 200k training log", "trajectory uninspectable",
         "DOCUMENTED", "convergence language removed"),
    ]
    return emit("T22", "defect_log",
                ["defect", "detail", "status", "resolution"],
                [list(x) for x in D], ["audit trail", "notes/"],
                "Every identified defect with its final resolution status.")



@table("T04", "original_ab_naive")
def t04():
    from analysis.fast_eval_v1 import evaluate
    rows = []
    for arm, run in [("A naive (50k+50k, 0.99% MUL)", "paper4_modelA_small_20k"),
                     ("B naive (500k+500k, 0.10% MUL)", "paper4_modelB_small_20k")]:
        for ck in ("best", "final"):
            f = f"runs/{run}/{ck}.pt"
            if not os.path.exists(f):
                continue
            d = evaluate(f, "data/mul4_fixed1000/mul_test.jsonl")
            tr = evaluate(f, "data/mul4_fixed1000/mul_train.jsonl")
            a = evaluate(f, "data/add4_sampled/add_test.jsonl", 2000)
            b = evaluate(f, "data/sub4_sampled/sub_test.jsonl", 2000)
            rows.append([arm, ck, d["checkpoint_step"], EX(d), DG(d), MID(d), P7(d),
                         EX(tr), EX(a), EX(b)])
    return emit("T04", "original_ab_naive",
                ["arm", "checkpoint", "step", "MUL_exact", "MUL_digit", "MUL_MID",
                 "MUL_p7", "MUL_train_exact", "ADD_exact", "SUB_exact"], rows,
                ["runs/paper4_model{A,B}_small_20k/"],
                "The naive A/B, reported as motivation for exposure control rather than as "
                "a causal test: MUL is 0.99% of A and 0.10% of B, so the arms differ in MUL "
                "exposure as well as ADD/SUB diversity.")


@table("T05", "exposure_controlled_ab")
def t05():
    from analysis.fast_eval_v1 import evaluate
    rows = []
    for arm, run in [("A exposure-matched", "paper4_exposure_modelA_small_20k"),
                     ("B exposure-matched", "paper4_exposure_modelB_small_20k")]:
        for ck in ("best", "final"):
            f = f"runs/{run}/{ck}.pt"
            if not os.path.exists(f):
                continue
            d = evaluate(f, "data/mul4_fixed1000/mul_test.jsonl")
            tr = evaluate(f, "data/mul4_fixed1000/mul_train.jsonl")
            a = evaluate(f, "data/add4_sampled/add_test.jsonl", 2000)
            b = evaluate(f, "data/sub4_sampled/sub_test.jsonl", 2000)
            rows.append([arm, ck, d["checkpoint_step"], EX(d), DG(d), MID(d), P7(d),
                         EX(tr), EX(a), EX(b)])
    return emit("T05", "exposure_controlled_ab",
                ["arm", "checkpoint", "step", "MUL_exact", "MUL_digit", "MUL_MID",
                 "MUL_p7", "MUL_train_exact", "ADD_exact", "SUB_exact"], rows,
                ["runs/paper4_exposure_model{A,B}_small_20k/"],
                "Both arms at 9.09% MUL and 465,455 presentations. The source-task endpoint "
                "saturates at 100% in both, so the MUL null is uninformative about transfer.")


@table("T07", "mul_only_controls")
def t07():
    rows = []
    for lab, pat, ck in [
            ("2d MUL100 control", "results/pass3/p3p3_mul100only_s*_{}.json", "best"),
            ("2d MUL100 control", "results/pass3/p3p3_mul100only_s*_{}.json", "final"),
            ("2d MUL1000 control", "results/pass3/p3p4_mul1000only_s*_{}.json", "best"),
            ("2d MUL1000 control", "results/pass3/p3p4_mul1000only_s*_{}.json", "final"),
            ("4d MUL100 control", "results/pass5_checkpoint_comparison/p4r2_mulonly_mul100_s*_{}.json", "best"),
            ("4d MUL100 control", "results/pass5_checkpoint_comparison/p4r2_mulonly_mul100_s*_{}.json", "final")]:
        g = pat.format(ck)
        msp, ex, steps = collect(g, P7), collect(g, EX), collect(g, lambda d: d["checkpoint_step"])
        if not msp:
            continue
        rows.append([lab, ck, len(msp), sorted(set(steps.values())),
                     st.mean(msp.values()) if hasattr(msp.values(), "mean") else st.mean(list(msp.values())),
                     st.mean(list(ex.values()))])
    return emit("T07", "mul_only_controls",
                ["condition", "checkpoint", "n", "checkpoint_steps", "MSP_mean", "exact_mean"],
                rows, ["results/pass3/", "results/pass5_checkpoint_comparison/"],
                "The MUL-only controls. At 2 digits MSP saturates by step 250 and does not "
                "degrade under ~121x repetition, so the exposure mismatch does not favour "
                "the mixed arm.")


@table("T13", "operation_separation")
def t13():
    ctlP7 = collect("results/pass3/p3p3_mul100only_s*_final.json", P7)
    ctlEX = collect("results/pass3/p3p3_mul100only_s*_final.json", EX)
    rows = []
    for lab, pre in [("ADD only (4k)", "p4r1_add4k_mul100"),
                     ("ADD+SUB (2k+2k)", "p4r1_addsub4k_mul100"),
                     ("SUB only (4k)", "p4r1_sub4k_mul100")]:
        g = f"results/pass4/{pre}_s*_MUL.json"
        rows.append(paired_row(lab, collect(g, P7), ctlP7, "p3 MSP"))
        rows.append(paired_row(lab, collect(g, EX), ctlEX, "exact"))
    return emit("T13", "operation_separation", PAIRED_HDR, rows,
                ["results/pass4/p4r1_*", "results/pass3/p3p3_mul100only_*"],
                "Matched auxiliary rows (4,100 total, 2.44% MUL), 5 seeds. Both operations "
                "supply the MSP effect with overlapping intervals, so it is not explained "
                "by multiplication-as-repeated-addition.")


@table("T20", "carry_probe_status")
def t20():
    rows = [
        ["column 0", "carry-in is 0 by definition", "EXCLUDED", "1 class, 100% majority; any probe scores 100%"],
        ["column 7", "carry_in[7] IS answer digit 7 for w=4", "EXCLUDED", "col[7] has no i+j=7 term; verified 4000/4000"],
        ["columns 1-6", "target is on the causal path to the emitted digit", "UNUSABLE", "probe R2 tracks that model's own accuracy at r=+0.917 (c6) to +0.990 (c7)"],
        ["earlier position", "representation shaped by the next token", "UNUSABLE", "trained below random-init even for a_3, a digit literally in the prompt (0.417 vs 0.755)"],
        ["label range", "true carry reaches 35 at 9999x9999", "CORRECTED", "was min(carry,9); collapse 0/0/4.8/18.2/37.8/22.2/7.1/0% by column"],
        ["conclusion", "no claim in either direction", "WITHDRAWN", "neither that interior carry is absent nor that high-order carry is learned"],
    ]
    return emit("T20", "carry_probe_status",
                ["scope", "finding", "status", "evidence"], rows,
                ["analysis/interp_v3.py", "audit"],
                "The corrected probe still cannot separate representing a carry from "
                "predicting the digit that carry produces. Reported as a methodological "
                "result rather than a mechanistic one.")


@table("T21", "ablation_mediation")
def t21():
    M = {seed_of(f): jload(f) for f in glob.glob("results/pass3_interp/w4mixed_s*.json")}
    C = {seed_of(f): jload(f) for f in glob.glob("results/pass3_interp/w4only_s*.json")}
    seeds = sorted(set(M) & set(C))
    if not seeds:
        return
    comps = list(M[seeds[0]]["attribution"])
    FLOOR = 31.05
    bm = [100 * M[s]["baseline"][-1] for s in seeds]
    bc = [100 * C[s]["baseline"][-1] for s in seeds]
    rows, pv = [], []
    for c in comps:
        dm = [M[s]["attribution"][c][-1] for s in seeds]
        dc = [C[s]["attribution"][c][-1] for s in seeds]
        med = [x - y for x, y in zip(dm, dc)]
        nm = [x / (b - FLOOR) for x, b in zip(dm, bm)]
        nc = [x / (b - FLOOR) for x, b in zip(dc, bc)]
        nd = [x - y for x, y in zip(nm, nc)]
        m, _, h = mean_ci(med)
        nmn, _, nh = mean_ci(nd)
        pv.append(paired_t(med)[1])
        rows.append([c, st.mean(dm), st.mean(dc), m, m - h, m + h,
                     st.mean(nm), st.mean(nc), nmn, paired_t(nd)[1]])
    adj = {i: a for i, _, a, _ in holm(pv)}
    for i, r in enumerate(rows):
        r.insert(6, adj[i])
    return emit("T21", "ablation_mediation",
                ["component", "drop_mixed", "drop_control", "mediated_pp", "ci_lo",
                 "ci_hi", "p_holm_raw", "norm_mixed", "norm_control",
                 "mediated_normalised", "p_normalised"], rows,
                ["results/pass3_interp/"],
                f"Headroom above the p7 no-information floor ({FLOOR}%): mixed "
                f"{st.mean(bm) - FLOOR:+.2f} pp, control {st.mean(bc) - FLOOR:+.2f} pp. "
                "The raw mediated share is bounded positive by that asymmetry; normalising "
                "by each arm's own headroom removes it. Nothing is significant either way, "
                "so NO component-level claim is made.")


@table("T08", "mul_data_scaling")
def t08():
    from analysis.fast_eval_v1 import evaluate
    runs = [("100", "runs/p1s3_mulonly_uniq100_20k", 20000),
            ("1,000", "runs/p1s3_mulonly_uniq1000_20k", 20000),
            ("10,000", "runs/p1s3_mulonly_uniq10000_20k", 20000),
            ("100,000", "runs/p1s3_mulonly_uniq100000_20k", 20000),
            ("500,000", "runs/p1s3_mulonly_uniq500000_20k", 20000),
            ("1,000,000", "runs/p1s3_mulonly_uniq1000000_20k", 20000),
            ("1,000,000", "runs/p1s3_mulonly_uniq1000000_60k", 60000),
            ("1,000,000", "runs/p3p1_mul1M_200k", 200000)]
    rows = []
    for lab, run, steps in runs:
        for ck in ("best", "final"):
            f = f"{run}/{ck}.pt"
            if not os.path.exists(f):
                continue
            d = evaluate(f, "data/mul4_pool/mul_test.jsonl")
            rows.append([lab, steps, ck, d["checkpoint_step"], EX(d), DG(d), MID(d), P7(d)])
    return emit("T08", "mul_data_scaling",
                ["unique_MUL", "steps_run", "checkpoint", "checkpoint_step",
                 "exact", "digit", "interior_MID", "p7_MSP"], rows,
                ["runs/p1s3_*", "runs/p3p1_mul1M_200k"],
                "Positive control. Both checkpoints are given because best-validation "
                "steps range from 1,000 to 154,000 across rows -- a best-only column is a "
                "best-over-training envelope, not a fixed-budget scaling curve.")


@table("T17", "capacity")
def t17():
    from analysis.fast_eval_v1 import evaluate
    rows = []
    for lab, run in [("L2 d128 (405k)", "runs/p1s3_mulonly_uniq100000_20k"),
                     ("L2 d256 (1.60M)", "runs/p1s6_mul100k_L2_d256"),
                     ("L4 d128 (802k)", "runs/p1s6_mul100k_L4_d128"),
                     ("L8 d128 (1.60M)", "runs/p1s6_mul100k_L8_d128"),
                     ("L4 d256 (3.18M)", "runs/p1s6_mul100k_L4_d256")]:
        for ck in ("best", "final"):
            f = f"{run}/{ck}.pt"
            if not os.path.exists(f):
                continue
            import torch
            c = torch.load(f, map_location="cpu", weights_only=False)
            d = evaluate(f, "data/mul4_pool/mul_test.jsonl")
            rows.append([lab, ck, c["model_config"]["n_layers"], c["model_config"]["d_model"],
                         c.get("val_loss"), EX(d), DG(d), MID(d)])
    return emit("T17", "capacity",
                ["config", "checkpoint", "n_layers", "d_model", "val_loss",
                 "exact", "digit", "interior_MID"], rows,
                ["runs/p1s6_*"],
                "CONFOUNDED and must not be read as a capacity result: every config shares "
                "one learning rate, one step budget and no warmup, so the deeper runs are "
                "plausibly optimisation failures. The supportable claim is only that at a "
                "recipe tuned for the 2-layer model, scaling up does not help.")


@table("T18", "algorithmic_probes")
def t18():
    rows = []
    for f in sorted(glob.glob("results/**/*.json", recursive=True)):
        try:
            d = jload(f)
        except Exception:
            continue
        if not isinstance(d, dict) or "data_path" not in d or "probe_v1" not in str(d["data_path"]):
            continue
        rows.append([os.path.basename(str(d["data_path"])).replace(".jsonl", ""),
                     os.path.basename(os.path.dirname(str(d["checkpoint"]))),
                     os.path.basename(str(d["checkpoint"])).replace(".pt", ""),
                     d["evaluated_examples"], EX(d), DG(d), MID(d), P7(d)])
    rows.sort()
    return emit("T18", "algorithmic_probes",
                ["probe_set", "run", "checkpoint", "n", "exact", "digit",
                 "interior_MID", "p7_MSP"], rows,
                ["data/probe_v1/", "results/"],
                "Stratified behavioural probes. Carry-graded degradation is behavioural "
                "structure consistent with increasing computational difficulty; it is NOT "
                "evidence of an algorithm. Length probes (w=3,5,6) test positions the model "
                "never trained on.")


@table("T23", "discovery_confirmation")
def t23():
    """Discovery vs confirmation split, resolved from the run record.

    analysis/transfer_stats_v1.py (the per-position transfer analysis) was written
    at 2026-08-21T10:45. The p3p3 batch finished at 10:42 -- before that tool existed.
    The p4r3 batch was launched at 13:04 and notes/pass4_gap_closing.md titles
    it "Run 3 - Resolving the marginal exact-accuracy effect (15 seeds)", stating that
    its purpose was to resolve EXACT, which was marginal at n=5.
    """
    D = {"addsub": "results/pass3/p3p3_addsub_mul100_s*_final.json",
         "ctl": "results/pass3/p3p3_mul100only_s*_final.json"}
    C = {"addsub": "results/pass4/p4r3_addsub_mul100_s*_MUL.json",
         "ctl": "results/pass4/p4r3_mul100only_s*_MUL.json"}
    rows = []
    for phase, g in [("discovery (p3p3)", D), ("confirmation (p4r3)", C)]:
        for lab, ex in [("p3 MSP", P7), ("exact", EX)]:
            r = paired_row(phase, collect(g["addsub"], ex), collect(g["ctl"], ex), lab)
            rows.append(r + [("pre-specified for EXACT" if phase.startswith("confirm")
                              else "endpoint promoted after this batch")])
    for lab, ex in [("p3 MSP", P7), ("exact", EX)]:
        A = {**collect(D["addsub"], ex), **collect(C["addsub"], ex)}
        B = {**collect(D["ctl"], ex), **collect(C["ctl"], ex)}
        rows.append(paired_row("pooled (secondary)", A, B, lab)
                    + ["descriptive precision only"])
    return emit("T23", "discovery_confirmation", PAIRED_HDR + ["role"], rows,
                ["results/pass3/", "results/pass4/",
                 "notes/pass4_gap_closing.md"],
                "Split resolved from timestamps and the run record, not assumed. p3p3 "
                "finished 10:42; transfer_stats_v1.py was written 10:45; p4r3 launched "
                "13:04 explicitly to resolve the marginal EXACT effect. So the 10 later "
                "seeds are a pre-specified confirmation for EXACT, and additional data "
                "(not a pre-registered confirmation) for MSP, which was already "
                "significant in discovery. Pooled rows are descriptive precision only.")


@table("T24", "training_trajectory")
def t24():
    from analysis.fast_eval_v1 import evaluate
    STEPS = [250, 500, 1000, 2000, 4000, 8000, 12000, 16000, 20000]
    SEEDS = [101, 123, 202, 456, 789]
    DATA = "data/mul4_pool/mul_test.jsonl"
    rows = []
    for arm in ("structured", "shuffled"):
        for stp in STEPS:
            vals = []
            for sd in SEEDS:
                ck = f"runs/p5_{arm}_mul100_s{sd}/step_{stp:06d}.pt"
                if os.path.exists(ck):
                    vals.append(P7(evaluate(ck, DATA)))
            if vals:
                m, _, h = mean_ci(vals)
                rows.append([arm, stp, len(vals), m, m - h, m + h,
                             ";".join(f"{v:.4f}" for v in vals)])
        vals = [P7(evaluate(f"runs/p5_{arm}_mul100_s{sd}/final.pt", DATA))
                for sd in SEEDS]
        m, _, h = mean_ci(vals)
        rows.append([arm, 20000, len(vals), m, m - h, m + h,
                     ";".join(f"{v:.4f}" for v in vals)])
    return emit("T24", "training_trajectory",
                ["arm", "step", "n", "p7_mean", "ci_lo", "ci_hi", "per_seed"], rows,
                ["runs/p5_*/step_*.pt"],
                "MSP accuracy at each periodic checkpoint. Only the two new control arms "
                "carry periodic checkpoints; the real arm has best and final only.")


@table("T09", "addsub_scaling")
def t09():
    from analysis.fast_eval_v1 import evaluate
    rows = []
    for lab, run, note in [
            ("0 (exposure-matched, 1,818 steps)", "runs/p1s4_S0_N1000",
             "N=1,000 unique MUL"),
            ("10,000", "runs/p1s4_S10k_N1000", "N=1,000 unique MUL"),
            ("100,000", "runs/p1s4_S100k_N1000", "N=1,000 unique MUL"),
            ("1,000,000", "runs/p1s4_S1M_N1000", "N=1,000 unique MUL"),
            ("0 (exposure-matched, 1,818 steps)", "runs/p1s4_S0_N100000",
             "N=100,000 unique MUL"),
            ("0 (STEP-matched, 20,000 steps)", "runs/p1s3_mulonly_uniq100000_20k",
             "N=100,000 unique MUL"),
            ("1,000,000 (STEP-matched, 20,000 steps)", "runs/p1s4_S1M_N100000",
             "N=100,000 unique MUL")]:
        f = f"{run}/final.pt"
        if not os.path.exists(f):
            continue
        import torch
        c = torch.load(f, map_location="cpu", weights_only=False)
        d = evaluate(f, "data/mul4_pool/mul_test.jsonl")
        rows.append([lab, note, c["args"]["max_steps"], DG(d), MID(d), P7(d), EX(d)])
    return emit("T09", "addsub_scaling",
                ["addsub_rows", "mul_regime", "steps", "digit", "interior_MID",
                 "p7_MSP", "exact"], rows,
                ["runs/p1s4_*", "runs/paper4_mulonly_exposurematched_seed123"],
                "Two distinct effects that must not be conflated. EXPOSURE-MATCHED rows "
                "(N=1,000 regime): ADD/SUB scale 0 -> 1M leaves interior accuracy flat, so "
                "ADD/SUB *diversity* does nothing for interior multiplication. STEP-MATCHED "
                "rows (N=100,000 regime): adding 1M ADD/SUB rows at a fixed step budget "
                "*costs* interior accuracy, because it dilutes MUL presentations. The second "
                "is a dilution effect, not a data-diversity effect.")


@table("T16", "curriculum")
def t16():
    import torch
    from analysis.fast_eval_v1 import evaluate
    arms = {}
    for lab, pat in [("random init", "runs/p2_scratch_mul100k_*|runs/p2_equivcheck_scratch_*"),
                     ("from perfect ADD/SUB", "runs/p2_curr_from_addsub_*")]:
        cands = []
        for g in pat.split("|"):
            cands += glob.glob(g)
        for d in sorted(cands):
            f = f"{d}/final.pt"
            if not os.path.exists(f):
                continue
            c = torch.load(f, map_location="cpu", weights_only=False)
            sd = c["args"]["seed"]
            e = evaluate(f, "data/mul4_pool/mul_test.jsonl")
            arms.setdefault(lab, {})[sd] = (MID(e), DG(e), P7(e), EX(e), os.path.basename(d))
    rows = []
    for lab, per in arms.items():
        for sd in sorted(per):
            v = per[sd]
            rows.append([lab, sd, v[4], v[0], v[1], v[2], v[3], ""])
    A, B = arms["random init"], arms["from perfect ADD/SUB"]
    for lab, per in arms.items():
        v = [per[s][0] for s in sorted(per)]
        m, sdv, h = mean_ci(v)
        rows.append([f"{lab} — UNPAIRED mean", len(v), "", m, None, None, None,
                     f"sd {sdv:.2f}, seeds {sorted(per)}"])
    common = sorted(set(A) & set(B))
    d = [A[s][0] - B[s][0] for s in common]
    if len(d) >= 2:
        m, sdv, h = mean_ci(d)
        rows.append(["PAIRED (seed-matched only)", len(common), "", m, m - h, m + h, None,
                     f"seeds {common}; per-seed {[round(x,2) for x in d]}"])
    return emit("T16", "curriculum",
                ["init", "seed_or_n", "run", "interior_MID", "digit_or_lo", "p7_or_hi",
                 "exact", "note"], rows,
                ["runs/p2_scratch_*", "runs/p2_curr_from_addsub_*"],
                "Stage 1 ADD/SUB to convergence, then MUL-only from that checkpoint, against "
                "the identical recipe from random init. Four random-init runs exist at seeds "
                "{123, 456, 789, 101}; the seed-123 one is p2_equivcheck_scratch_s123. The "
                "curriculum arm has {123, 456, 789}, so three seeds pair genuinely and s101 "
                "has no counterpart and is correctly excluded from the paired statistic. "
                "(An earlier version of this table globbed only p2_scratch_* , missed the "
                "seed-123 run, and wrongly reported that the pairing was invalid.) No positive "
                "curriculum benefit; the point estimate is negative and n=3 is not decisive "
                "against the random-init spread. Curricula are known to be unreliable for "
                "arithmetic (BIBLIOGRAPHY 6d), so this is consistent with the literature. "
                "CHECKPOINT: this table uses final.pt; the report section 7.7 used best.pt and "
                "reports paired -7.12 pp. Both are internally consistent and give the same "
                "qualitative answer; the per-seed differences reconcile exactly under that "
                "checkpoint change.")





def main():
    want = sys.argv[1:] or sorted(REG)
    os.makedirs(OUT, exist_ok=True)
    print(f"generating {len(want)} tables into {OUT}/\n")
    done, failed = [], []
    for tid in want:
        if tid not in REG:
            print(f"  {tid}: unknown"); continue
        name, fn = REG[tid]
        try:
            fn(); done.append(tid)
        except Exception as e:
            print(f"  {tid:5s} {name:34s} FAILED: {type(e).__name__}: {e}")
            failed.append(tid)
    print(f"\n  {len(done)} generated, {len(failed)} failed{': ' + ','.join(failed) if failed else ''}")


if __name__ == "__main__":
    main()
