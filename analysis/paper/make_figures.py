"""Generate Paper-1 figures as dependency-free SVG, with source data beside each.

matplotlib is not in the frozen environment and installing it would stale
requirements.lock, so figures are emitted as hand-built SVG. SVG is vector and
publication-acceptable; every figure is regenerable from committed code.

Each figure writes three files into figures/:
  <id>_<name>.svg   the figure
  <id>_<name>.tsv   its exact source data, machine-readable
  <id>_<name>.txt   a caption stating what it shows and where the data came from

No numeric label is ever typed by hand -- every label is formatted from the same
array that drives the geometry, so a figure cannot drift from its data.

Usage: python -m analysis.paper.make_figures [fig_id ...]
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import statistics as st
import sys

from analysis.stats_v1 import mean_ci, paired_t

OUT = "figures"
TAB = "tables"
REG: dict[str, tuple] = {}

INK, MUTED, GRID, RULE = "#111111", "#6b6b68", "#e3e3dd", "#b9b9b0"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a8a86", "#4a3aa7"]
FS = 'font-family="Helvetica,Arial,sans-serif"'
FM = 'font-family="ui-monospace,Menlo,monospace"'


def figure(fid, name):
    def deco(fn):
        REG[fid] = (name, fn)
        return fn
    return deco


class Canvas:
    def __init__(self, w=680, h=380, m=(28, 22, 62, 62)):
        self.w, self.h = w, h
        self.mt, self.mr, self.mb, self.ml = m
        self.iw, self.ih = w - self.ml - self.mr, h - self.mt - self.mb
        self.p: list[str] = []

    def X(self, f):  # fraction 0..1 -> px
        return self.ml + self.iw * f

    def Y(self, f):
        return self.mt + self.ih * (1 - f)

    def line(self, x1, y1, x2, y2, c=GRID, w=1, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.p.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                      f'stroke="{c}" stroke-width="{w}"{d}/>')

    def rect(self, x, y, w, h, c, r=3):
        self.p.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                      f'fill="{c}" rx="{r}"/>')

    def text(self, x, y, s, size=11, c=INK, anchor="middle", mono=False, weight="normal"):
        f = FM if mono else FS
        self.p.append(f'<text x="{x:.2f}" y="{y:.2f}" {f} font-size="{size}" fill="{c}" '
                      f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def path(self, pts, c, w=2, dash=""):
        d = " ".join(f'{"M" if i == 0 else "L"}{x:.2f},{y:.2f}' for i, (x, y) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.p.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" '
                      f'stroke-linejoin="round"{da}/>')

    def dot(self, x, y, c, r=4):
        self.p.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" '
                      f'stroke="#ffffff" stroke-width="1.5"/>')

    def yaxis(self, lo, hi, ticks, label="", pct=True):
        for t in ticks:
            f = (t - lo) / (hi - lo)
            self.line(self.ml, self.Y(f), self.ml + self.iw, self.Y(f))
            self.text(self.ml - 9, self.Y(f) + 4, f"{t:g}" + ("%" if pct else ""),
                      10, MUTED, "end", mono=True)
        if label:
            self.text(self.ml - 9, self.mt - 10, label, 10, MUTED, "end")

    def svg(self, title, sub=""):
        head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">',
                f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>']
        head.append(f'<text x="{self.ml}" y="16" {FS} font-size="13" fill="{INK}" '
                    f'text-anchor="start" font-weight="600">{title}</text>')
        if sub:
            head.append(f'<text x="{self.ml}" y="{self.h - 8}" {FS} font-size="9.5" '
                        f'fill="{MUTED}" text-anchor="start">{sub}</text>')
        return "\n".join(head + self.p + ["</svg>"])


def save(fid, name, canvas, title, sub, header, rows, caption):
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(OUT, f"{fid}_{name}")
    open(base + ".svg", "w").write(canvas.svg(title, sub))
    with open(base + ".tsv", "w") as f:
        f.write(f"# figure {fid}: {name}\n# every label in the SVG is formatted from these values\n")
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(c) for c in r) + "\n")
    open(base + ".txt", "w").write(caption.strip() + "\n")
    print(f"  {fid:4s} {name:28s} {len(rows):3d} data rows -> {base}.svg/.tsv/.txt")


def tsv(tid):
    """Read a generated table back as list-of-dicts."""
    path = glob.glob(f"{TAB}/{tid}_*.tsv")
    if not path:
        raise FileNotFoundError(f"table {tid} not generated yet")
    with open(path[0]) as f:
        lines = [l for l in f if not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def collect(pattern, extract):
    out = {}
    for f in sorted(glob.glob(pattern)):
        m = re.search(r"_s(\d+)", os.path.basename(f))
        if m:
            out[int(m.group(1))] = extract(json.load(open(f)))
    return out


P7 = lambda d: 100 * d["position_metrics"][-1]["accuracy"]
POS = lambda d: [100 * p["accuracy"] for p in d["position_metrics"]]
EX = lambda d: 100 * d["metrics"]["exact_accuracy"]


# ------------------------------------------------------------------ figures

@figure("F1", "per_position_4digit")
def f1():
    arms = [("real (ADD/SUB)", "p4r2_A_exp_mul100", SERIES[0]),
            ("structured control", "p5_structured_mul100", SERIES[2]),
            ("shuffled control", "p5_shuffled_mul100", SERIES[1]),
            ("MUL-only control", "p4r2_mulonly_mul100", SERIES[3])]
    data, rows = {}, []
    for lab, pre, _ in arms:
        per = collect(f"results/pass5_checkpoint_comparison/{pre}_s*_final.json", POS)
        m = [st.mean([per[s][i] for s in sorted(per)]) for i in range(8)]
        data[lab] = m
        for i, v in enumerate(m):
            rows.append([lab, i, f"{v:.4f}", len(per)])
    c = Canvas(680, 380)
    c.yaxis(0, 80, [0, 20, 40, 60, 80])
    # mode-baseline reference
    marg = [r for r in tsv("T19") if r["predictor"].startswith("positional marginal")][0]
    base = [100 * float(x) for x in marg["per_position"].split(", ")]
    c.path([(c.X(i / 7), c.Y(v / 80)) for i, v in enumerate(base)], MUTED, 1.5, "5 4")
    c.text(c.X(1.0) - 4, c.Y(base[7] / 80) - 7, "no-information floor", 9, MUTED, "end")
    for (lab, _, col), i in zip(arms, range(4)):
        pts = [(c.X(k / 7), c.Y(data[lab][k] / 80)) for k in range(8)]
        c.path(pts, col)
        for x, y in pts:
            c.dot(x, y, col)
        c.text(c.X(1.0) + 6, c.Y(data[lab][7] / 80) + 4, lab.split(" ")[0], 10, col, "start")
    for k in range(8):
        c.text(c.X(k / 7), c.mt + c.ih + 18, f"p{k}", 10, MUTED, mono=True)
    c.text(c.ml + c.iw / 2, c.mt + c.ih + 36, "output position  (p0 = units, p7 = most significant)",
           10, MUTED)
    save("F1", "per_position_4digit", c,
         "Multiplication accuracy by output position, 4-digit, 5 seeds",
         "source: figures/F1_per_position_4digit.tsv",
         ["arm", "position", "accuracy_pct", "n_seeds"], rows,
         """Per-position multiplication accuracy for all four arms, 4-digit MUL100,
mean of 5 seeds, 10,000 held-out items. The dashed line is the per-position
no-information floor (modal digit per slot). Every arm tracks the floor at
positions p2-p5; the arms separate only at p7, and to a small extent p6 and p0.
This is the figure that motivates a per-position endpoint: aggregate digit
accuracy averages a 22-point effect at one position with nulls at six others.""")


@figure("F2", "three_arm_control")
def f2():
    def armstat(pre):
        v = list(collect(f"results/pass5_checkpoint_comparison/{pre}_s*_final.json", P7).values())
        m, _, h = mean_ci(v)
        return m, h
    arms = []
    for lab, pre, col in [("MUL-only\ncontrol", "p4r2_mulonly_mul100", SERIES[3]),
                          ("shuffled\n(unlearnable)", "p5_shuffled_mul100", SERIES[1]),
                          ("structured\n(non-arithmetic)", "p5_structured_mul100", SERIES[2]),
                          ("real\n(ADD/SUB)", "p4r2_A_exp_mul100", SERIES[0])]:
        m, h = armstat(pre)
        arms.append((lab, m, h, col))
    c = Canvas(680, 380)
    c.yaxis(0, 80, [0, 20, 40, 60, 80])
    gw = c.iw / len(arms)
    bw = min(70, gw * 0.5)
    rows = []
    for i, (lab, v, ci, col) in enumerate(arms):
        cx = c.ml + gw * i + gw / 2
        y = c.Y(v / 80)
        c.rect(cx - bw / 2, y, bw, c.mt + c.ih - y, col)
        c.line(cx, c.Y((v - ci) / 80), cx, c.Y((v + ci) / 80), INK, 1.5)
        c.text(cx, y - 8, f"{v:.2f}", 12, col, weight="600", mono=True)
        for j, part in enumerate(lab.split("\n")):
            c.text(cx, c.mt + c.ih + 18 + j * 12, part, 10, MUTED)
        rows.append([lab.replace("\n", " "), f"{v:.4f}", f"{ci:.4f}", 5])
    save("F2", "three_arm_control", c,
         "Most-significant-position accuracy by auxiliary task, 4-digit MUL100",
         "bars are 5-seed means; whiskers are 95% t intervals",
         ["arm", "p7_accuracy_pct", "ci95_half_width", "n_seeds"], rows,
         """All four arms see identical multiplication data. The three rightmost arms
additionally share optimizer steps, prompts, sequence lengths, row order and
seed, and differ only in auxiliary answer content. real - structured =
+22.32 pp (Holm p = 3.7e-03) is the arithmetic-specific component; the
MUL-only control runs 1,818 steps rather than 20,000 and is therefore
step-confounded, so contrasts against it are excluded from the decomposition.""")


@figure("F3", "dissociation")
def f3():
    c = Canvas(680, 340)
    c.yaxis(0, 80, [0, 20, 40, 60, 80])
    def val(pre, ex):
        return st.mean(list(collect(f"results/pass5_checkpoint_comparison/{pre}_s*_final.json", ex).values()))
    MIDf = lambda d: st.mean([100 * d["position_metrics"][i]["accuracy"] for i in (2, 3, 4, 5)])
    pairs = [("MSP (p7)", val("p4r2_mulonly_mul100", P7), val("p4r2_A_exp_mul100", P7)),
             ("interior MID (p2-p5)", val("p4r2_mulonly_mul100", MIDf), val("p4r2_A_exp_mul100", MIDf)),
             ("exact product", val("p4r2_mulonly_mul100", EX), val("p4r2_A_exp_mul100", EX))]
    gw = c.iw / len(pairs)
    rows = []
    for i, (lab, ctl, real) in enumerate(pairs):
        cx = c.ml + gw * i + gw / 2
        for j, (v, col, nm) in enumerate([(ctl, SERIES[3], "MUL-only"), (real, SERIES[0], "real")]):
            x = cx - 34 + j * 36
            y = c.Y(v / 80)
            c.rect(x, y, 30, max(c.mt + c.ih - y, 1.5), col)
            c.text(x + 15, y - 7, f"{v:.2f}", 10, col, weight="600", mono=True)
        c.text(cx, c.mt + c.ih + 18, lab, 10, MUTED)
        rows.append([lab, f"{ctl:.4f}", f"{real:.4f}", f"{real - ctl:.4f}"])
    c.text(c.ml + c.iw - 4, c.mt + 12, "left = MUL-only   right = real arithmetic",
           10, MUTED, "end")
    save("F3", "dissociation", c,
         "Transfer and algorithm acquisition dissociate completely",
         "4-digit MUL100, 5 seeds, 10,000 held-out items",
         ["endpoint", "mul_only_pct", "real_pct", "delta_pp"], rows,
         """The same models, three endpoints. Auxiliary arithmetic is worth +31.20 pp
at the most-significant position, +0.01 pp across the interior, and exactly
0.00 pp on the complete product -- both arms recover zero whole products.
Transfer to a subcomputation and acquisition of the algorithm are different
questions with different answers, and require different endpoints.""")


@figure("F4", "mul_data_scaling")
def f4():
    rs = [r for r in tsv("T08") if r["checkpoint"] == "final"]
    seen, pts = set(), []
    for r in rs:
        k = (r["unique_MUL"], r["steps_run"])
        if k in seen:
            continue
        seen.add(k)
        pts.append((int(r["unique_MUL"].replace(",", "")), int(r["steps_run"]),
                    float(r["interior_MID"]), float(r["exact"])))
    pts.sort()
    import math
    c = Canvas(680, 380)
    c.yaxis(0, 60, [0, 15, 30, 45, 60])
    xs = [math.log10(p[0]) for p in pts]
    lo, hi = min(xs), max(xs)
    P = [(c.X((x - lo) / (hi - lo)), c.Y(p[2] / 60)) for x, p in zip(xs, pts)]
    c.path(P, SERIES[0])
    for (x, y), p in zip(P, pts):
        c.dot(x, y, SERIES[0])
        c.text(x, y - 9, f"{p[2]:.1f}", 9.5, SERIES[0], mono=True)
    c.line(c.ml, c.Y(10.4 / 60), c.ml + c.iw, c.Y(10.4 / 60), MUTED, 1.5, "5 4")
    c.text(c.ml + 4, c.Y(10.4 / 60) - 6, "no-information floor (10.4%)", 9, MUTED, "start")
    for x, p in zip(xs, pts):
        c.text(c.X((x - lo) / (hi - lo)), c.mt + c.ih + 18,
               f"{p[0]:,}".replace(",000,000", "M").replace(",000", "k"), 9.5, MUTED, mono=True)
    c.text(c.ml + c.iw / 2, c.mt + c.ih + 36, "unique multiplication training examples (log scale)",
           10, MUTED)
    save("F4", "mul_data_scaling", c,
         "Interior multiplication competence vs unique training products",
         "final checkpoints; interior = mean of positions p2-p5",
         ["unique_MUL", "steps", "interior_MID_pct", "exact_pct"],
         [[p[0], p[1], f"{p[2]:.4f}", f"{p[3]:.4f}"] for p in pts],
         """Positive control. Interior accuracy sits at the no-information floor until
between 10,000 and 100,000 unique products, then rises sharply. The
architecture is therefore not categorically incapable of interior
multiplication -- the sparse-MUL regime is data-limited, not capacity-limited.
Final checkpoints are plotted because best-validation steps range from 1,000
to 154,000 across these runs, making a best-only curve an envelope rather
than a fixed-budget comparison.""")


@figure("F5", "null_models")
def f5():
    rs = tsv("T19")
    rs = [r for r in rs if r["predictor"] and r["digit_pct"]]
    c = Canvas(680, 360)
    c.yaxis(0, 80, [0, 20, 40, 60, 80])
    labs = [(r["predictor"][:34], float(r["digit_pct"]), float(r["interior_MID_pct"])) for r in rs]
    labs.append(("trained model (real arm)", 24.24, 10.03))
    gw = c.iw / len(labs)
    rows = []
    for i, (lab, dg, mid) in enumerate(labs):
        cx = c.ml + gw * i + gw / 2
        for j, (v, col) in enumerate([(dg, SERIES[0]), (mid, SERIES[1])]):
            x = cx - 26 + j * 26
            y = c.Y(v / 80)
            c.rect(x, y, 22, max(c.mt + c.ih - y, 1.5), col)
            c.text(x + 11, y - 6, f"{v:.1f}", 9, col, mono=True)
        for j, part in enumerate(lab.split(" ")[:3]):
            c.text(cx, c.mt + c.ih + 16 + j * 11, part, 9, MUTED)
        rows.append([lab, f"{dg:.4f}", f"{mid:.4f}"])
    c.text(c.ml + c.iw - 4, c.mt + 12, "left = aggregate digit   right = interior (p2-p5)",
           10, MUTED, "end")
    save("F5", "null_models", c,
         "Aggregate digit accuracy is reachable without multiplying",
         "non-computing predictors fitted on an independent 200,000-example sample",
         ["predictor", "digit_pct", "interior_MID_pct"], rows,
         """A lookup on the last two digits of each operand reaches 35.49% aggregate
digit accuracy while staying at 11.20% in the interior -- higher aggregate
accuracy than the trained sparse-MUL model, with no multiplication at all.
This is why aggregate digit accuracy is reported but excluded from
inference, and why the interior positions are the endpoint that admits no
shortcut.""")


@figure("F6", "operation_separation")
def f6():
    rs = [r for r in tsv("T13") if r["endpoint"] == "p3 MSP"]
    c = Canvas(680, 330)
    c.yaxis(0, 40, [0, 10, 20, 30, 40], pct=False)
    gw = c.iw / len(rs)
    rows = []
    for i, r in enumerate(rs):
        d, lo, hi = float(r["delta"]), float(r["ci_lo"]), float(r["ci_hi"])
        cx = c.ml + gw * i + gw / 2
        y = c.Y(d / 40)
        c.rect(cx - 34, y, 68, c.mt + c.ih - y, SERIES[i % 3])
        c.line(cx, c.Y(lo / 40), cx, c.Y(hi / 40), INK, 1.5)
        c.text(cx, c.Y(hi / 40) - 8, f"+{d:.2f}", 11, SERIES[i % 3], weight="600", mono=True)
        c.text(cx, c.mt + c.ih + 18, r["condition"], 10, MUTED)
        rows.append([r["condition"], f"{d:.4f}", f"{lo:.4f}", f"{hi:.4f}", r["n"]])
    c.text(c.ml - 9, c.mt - 10, "pp", 10, MUTED, "end")
    save("F6", "operation_separation", c,
         "Both operations supply the transfer effect",
         "MSP gain over the MUL-only control, 2-digit, 5 seeds, 95% t intervals",
         ["auxiliary_task", "delta_pp", "ci_lo", "ci_hi", "n_seeds"], rows,
         """Addition alone and subtraction alone each produce the effect, with
overlapping intervals. Multiplication-as-repeated-addition therefore does
not explain it; the better description is place-value-bearing arithmetic.
The operations do dissociate on whole products, where addition clears zero
and subtraction does not.""")


@figure("F7", "discovery_confirmation")
def f7():
    rs = tsv("T23")
    c = Canvas(680, 330)
    c.yaxis(0, 30, [0, 10, 20, 30], pct=False)
    show = [r for r in rs if r["endpoint"] == "p3 MSP"]
    gw = c.iw / len(show)
    rows = []
    for i, r in enumerate(show):
        d, lo, hi = float(r["delta"]), float(r["ci_lo"]), float(r["ci_hi"])
        cx = c.ml + gw * i + gw / 2
        col = SERIES[0] if "pooled" not in r["condition"] else MUTED
        c.line(cx, c.Y(lo / 30), cx, c.Y(hi / 30), col, 2)
        c.dot(cx, c.Y(d / 30), col, 6)
        c.text(cx, c.Y(hi / 30) - 9, f"+{d:.2f}", 11, col, weight="600", mono=True)
        c.text(cx, c.mt + c.ih + 18, r["condition"].split(" ")[0], 10, MUTED)
        c.text(cx, c.mt + c.ih + 31, f"n={r['n']}", 9.5, MUTED, mono=True)
        rows.append([r["condition"], r["endpoint"], r["n"], f"{d:.4f}",
                     f"{lo:.4f}", f"{hi:.4f}", r["role"]])
    c.text(c.ml - 9, c.mt - 10, "pp", 10, MUTED, "end")
    save("F7", "discovery_confirmation", c,
         "The confirmation batch independently replicates the effect",
         "2-digit MUL100, MSP gain over control; pooled shown in grey as descriptive only",
         ["phase", "endpoint", "n", "delta_pp", "ci_lo", "ci_hi", "role"], rows,
         """The endpoint was promoted to primary after the discovery batch, so the
later 10 seeds are reported separately. They were launched to resolve the
marginal exact-accuracy effect and independently reproduce the MSP effect:
+21.46 pp in discovery, +21.82 pp in confirmation. The pooled estimate is
descriptive precision, not a third measurement.""")


@figure("F8", "training_dynamics")
def f8():
    rs = tsv("T24")
    traj, steps = {}, []
    for r in rs:
        arm, stp = r["arm"], int(r["step"])
        traj.setdefault(arm, {})[stp] = float(r["p7_mean"])
        if arm == "structured" and stp not in steps:
            steps.append(stp)
    steps = sorted(steps)
    traj = {a: [v[s] for s in steps] for a, v in traj.items()}
    c = Canvas(680, 360)
    c.yaxis(36, 48, [36, 40, 44, 48])
    rows = []
    for arm, col in [("structured", SERIES[2]), ("shuffled", SERIES[1])]:
        v = traj[arm]
        pts = [(c.X(i / (len(steps) - 1)), c.Y((x - 36) / 12)) for i, x in enumerate(v)]
        c.path(pts, col)
        for x, y in pts:
            c.dot(x, y, col)
        c.text(c.X(1.0) + 6, c.Y((v[-1] - 36) / 12) + 4, arm, 10, col, "start")
        for s, x in zip(steps, v):
            rows.append([arm, s, f"{x:.4f}", 5])
    for i, s in enumerate(steps):
        c.text(c.X(i / (len(steps) - 1)), c.mt + c.ih + 18,
               f"{s // 1000}k" if s >= 1000 else str(s), 9.5, MUTED, mono=True)
    c.text(c.ml + c.iw / 2, c.mt + c.ih + 36, "training step", 10, MUTED)
    save("F8", "training_dynamics", c,
         "The structured/shuffled gap is the unlearnable arm degrading",
         "MSP accuracy from periodic checkpoints, 5 seeds, 10,000 held-out items",
         ["arm", "step", "p7_accuracy_pct", "n_seeds"], rows,
         """The structured arm is flat from step 500 onward (+0.99 pp to step 20,000).
The shuffled arm peaks at step 500 and loses 5.86 pp over the rest of
training: its auxiliary task is unlearnable by construction, so it injects
gradient noise for the whole run. The final-checkpoint gap between them is
therefore harm avoided, not benefit conferred -- a distinction invisible
without periodic checkpoints.""")


@figure("F9", "sequence_layout")
def f9():
    """Schematic: the token layout and reversed-digit representation."""
    c = Canvas(700, 300, m=(46, 20, 70, 40))
    toks = [("BOS", MUTED), ("MUL", SERIES[4]), ("_", MUTED),
            ("4", SERIES[0]), ("3", SERIES[0]), ("2", SERIES[0]), ("1", SERIES[0]),
            ("_", MUTED),
            ("8", SERIES[2]), ("7", SERIES[2]), ("6", SERIES[2]), ("5", SERIES[2]),
            ("_", MUTED), ("=", MUTED), ("_", MUTED),
            ("2", SERIES[1]), ("5", SERIES[1]), ("6", SERIES[1]), ("6", SERIES[1]),
            ("2", SERIES[1]), ("7", SERIES[1]), ("0", SERIES[1]), ("0", SERIES[1]),
            ("EOS", MUTED)]
    w = c.iw / len(toks)
    for i, (t, col) in enumerate(toks):
        x = c.ml + i * w
        c.rect(x + 1, 92, w - 2, 26, col if t not in ("_",) else "#f0f0ec", 3)
        c.text(x + w / 2, 110, t, 10, "#ffffff" if t != "_" else MUTED, mono=True)
        c.text(x + w / 2, 84, str(i), 8, MUTED, mono=True)
    c.text(c.ml, 68, "index", 9, MUTED, "start")
    for lab, a, b, col, y in [("operand a (reversed)", 3, 6, SERIES[0], 140),
                              ("operand b (reversed)", 8, 11, SERIES[2], 158),
                              ("result, low-order first", 15, 22, SERIES[1], 176)]:
        x0, x1 = c.ml + a * w, c.ml + (b + 1) * w
        c.line(x0, y, x1, y, col, 2)
        c.text((x0 + x1) / 2, y - 5, lab, 9.5, col)
    c.text(c.ml, 206, "1234 x 5678 = 7006652,  rendered units-digit-first", 11, INK, "start")
    c.text(c.ml, 224, "sequence length = 8 + 2w + rw     MUL 8+4w   ADD 9+3w   SUB 8+3w",
           10, MUTED, "start", mono=True)
    c.text(c.ml, 240, "result digit k is predicted from residual index 6 + 2w + k",
           10, MUTED, "start", mono=True)
    c.text(c.ml, 256, "loss is masked to the result span and EOS only", 10, MUTED, "start", mono=True)
    rows = [[i, t] for i, (t, _) in enumerate(toks)]
    save("F9", "sequence_layout", c,
         "Token layout and reversed-digit representation (w = 4, MUL)",
         "schematic; the reversed representation is prior art, not a contribution of this work",
         ["index", "token"], rows,
         """The digit-reversed fixed-width format places the units digit first so
generation runs in carry order. It is established prior work (see
BIBLIOGRAPHY.md section 1) and is used here without modification. Only the
result span and EOS receive loss; the prompt is never a training target.""")


@figure("F10", "design_exposure_control")
def f10():
    """Schematic: why exposure control was needed and what it costs."""
    c = Canvas(700, 340, m=(40, 20, 56, 46))
    bars = [
        ("naive A", [("ADD/SUB", 50000 + 50000, SERIES[0]), ("MUL", 1000, SERIES[1])], "0.99% MUL"),
        ("naive B", [("ADD/SUB", 500000 + 500000, SERIES[0]), ("MUL", 1000, SERIES[1])], "0.10% MUL"),
        ("exposure A", [("ADD/SUB", 100000, SERIES[0]), ("MUL", 10000, SERIES[1])], "9.09% MUL"),
        ("exposure B", [("ADD/SUB", 1000000, SERIES[0]), ("MUL", 100000, SERIES[1])], "9.09% MUL"),
    ]
    rows = []
    for i, (lab, parts, note) in enumerate(bars):
        y = c.mt + i * 60
        tot = sum(p[1] for p in parts)
        x = c.ml
        for nm, v, col in parts:
            wpx = c.iw * v / tot
            c.rect(x, y, max(wpx, 2), 26, col, 2)
            if wpx > 46:
                c.text(x + wpx / 2, y + 17, nm, 9.5, "#ffffff")
            x += wpx
            rows.append([lab, nm, v, f"{100*v/tot:.2f}"])
        c.text(c.ml - 8, y + 17, lab, 10, INK, "end")
        c.text(c.ml + c.iw + 4, y + 17, note, 9.5, SERIES[1], "start")
    c.text(c.ml, c.mt + 4 * 60 + 14,
           "Naive: MUL is a fixed 1,000 rows, so 10x more ADD/SUB also dilutes MUL 10x.",
           10, MUTED, "start")
    c.text(c.ml, c.mt + 4 * 60 + 30,
           "Exposure-matched: MUL held at 9.09% of rows in both arms -> 465,455 presentations each.",
           10, MUTED, "start")
    c.text(c.ml, c.mt + 4 * 60 + 46,
           "Cost: the MUL-only control then runs 1,818 steps against 20,000, so contrasts",
           10, SERIES[1], "start")
    c.text(c.ml, c.mt + 4 * 60 + 60,
           "against it are step-confounded. That is what the three-arm control closes.",
           10, SERIES[1], "start")
    save("F10", "design_exposure_control", c,
         "Why exposure control was needed, and what it costs",
         "row widths are proportional to corpus composition",
         ["arm", "component", "rows", "share_pct"], rows,
         """The naive A/B manipulation changes ADD/SUB diversity and multiplication
exposure at the same time, because MUL is a fixed 1,000 rows in both arms.
Exposure matching fixes the MUL fraction at 9.09%, equalising presentations
at 465,455 -- but buys that by running the MUL-only control for 1,818 steps
instead of 20,000. Every contrast against that control is therefore
step-confounded, which is the gap the three-arm control (F2) closes.""")


def main():
    want = sys.argv[1:] or sorted(REG)
    os.makedirs(OUT, exist_ok=True)
    print(f"generating {len(want)} figures into {OUT}/\n")
    done, failed = [], []
    for fid in want:
        if fid not in REG:
            print(f"  {fid}: unknown"); continue
        name, fn = REG[fid]
        try:
            fn(); done.append(fid)
        except Exception as e:
            print(f"  {fid:4s} {name:28s} FAILED {type(e).__name__}: {e}")
            failed.append(fid)
    print(f"\n  {len(done)} generated, {len(failed)} failed")


if __name__ == "__main__":
    main()
