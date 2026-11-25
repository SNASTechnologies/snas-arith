"""Recompute the model, tokenizer and training specification and write
provenance/spec_verification.txt.

Every figure in the record is derived here, from the source code and from the
files themselves: parameter counts from src.model, the vocabulary from
src.tokenizer, configurations and hyperparameters from each checkpoint, and
hashes from the data and checkpoint files on disk.

    python -m analysis.paper.spec_verification            # write the record
    python -m analysis.paper.spec_verification --check    # compare; exit 1 on any difference

Run from the repository root. Needs the checkpoints under runs/ (archived
separately) and the datasets under data/ (python reproduce.py data); anything
absent is counted as absent rather than failing. The output contains no
timestamps, paths outside the repository or machine details, so it is
byte-identical wherever it is run against the same files.

A checkpoint is unpickled only after its SHA-256 matches
provenance/checkpoint_inventory.json.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import torch

import reproduce
from src.model import TinyDecoderOnlyTransformer, TransformerConfig
from src.tokenizer import ArithmeticTokenizer

OUT = Path("provenance/spec_verification.txt")
INVENTORY = Path("provenance/checkpoint_inventory.json")
DATA_MANIFEST = Path("provenance/paper_data_manifest.json")

PAPER_PARAMS = 405_504          # baseline parameter count reported in the paper
BASELINE = dict(max_seq_len=32, n_layers=2, d_model=128, n_heads=4, d_mlp=512)
HYPERPARAMETERS = ("learning_rate", "weight_decay", "grad_clip", "batch_size",
                   "dropout", "max_seq_len")
PRECISION = re.compile(r"^\s*(torch\.backends\.(?:cuda\.matmul|cudnn)\.allow_tf32"
                       r"|torch\.set_float32_matmul_precision)\b(.*)$")
TRAINING_LOOP = re.compile(r"\bmodel\.train\(\)")   # model training, not probe fitting
SOURCE_DIRS = ("src", "analysis", "experiments", "tests")   # plus top-level *.py


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tally(counter: Counter) -> str:
    return "{" + ", ".join(f"{k!r}: {v}" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))) + "}"


def parameter_groups(model: torch.nn.Module) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name, p in model.named_parameters():
        parts = name.split(".")
        key = f"blocks.*.{parts[2]}" if parts[0] == "blocks" else parts[0]
        groups[key] = groups.get(key, 0) + p.numel()
    return groups


def section_architecture(lines: list[str]) -> bool:
    vocab = len(ArithmeticTokenizer.create().tokenToId)
    model = TinyDecoderOnlyTransformer(
        TransformerConfig.fromDict({"vocab_size": vocab, "dropout": 0.0, **BASELINE}))
    total = sum(p.numel() for p in model.parameters())
    ok = total == PAPER_PARAMS
    lines += ["ARCHITECTURE",
              f"  baseline configuration: {BASELINE}, vocab_size={vocab}",
              f"  parameters recomputed from src.model: {total:,}   "
              f"(paper: {PAPER_PARAMS:,})   {'MATCH' if ok else 'MISMATCH'}"]
    n_layers = BASELINE["n_layers"]
    for key, n in parameter_groups(model).items():
        label = key.replace("blocks.*.", f"blocks (x{n_layers}) ")
        lines.append(f"      {label:28s} {n:>9,}")
    tied = model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()
    lines += [f"  output head tied to token embedding: {tied}", ""]
    return ok


def load_verified_checkpoints(lines: list[str]) -> tuple[list[tuple[str, dict]], bool]:
    inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))["checkpoints"]
    loaded, absent, mismatched = [], 0, []
    for rel, entry in sorted(inventory.items()):
        path = Path(rel)
        if not path.exists():
            absent += 1
            continue
        if sha256(path) != entry["checkpoint_sha256"]:
            mismatched.append(rel)
            continue
        loaded.append((rel, torch.load(path, map_location="cpu", weights_only=False)))
    lines += ["CHECKPOINTS",
              f"  listed in {INVENTORY.as_posix()}: {len(inventory)}",
              f"  SHA-256 verified: {len(loaded)}   mismatched: {len(mismatched)}   "
              f"not present: {absent}"]
    lines += [f"      MISMATCH {rel}" for rel in mismatched]
    if absent:
        lines.append("  (checkpoints are archived separately; place them under runs/)")
    lines.append("")
    return loaded, not mismatched


def section_checkpoints(lines: list[str], checkpoints: list[tuple[str, dict]]) -> bool:
    if not checkpoints:
        lines += ["  no verified checkpoints present; checkpoint sections skipped", ""]
        return True
    reference = ArithmeticTokenizer.create().tokenToId
    same_vocab = sum(ck["token_to_id"] == reference for _, ck in checkpoints)

    loads, failures = 0, []
    configs: Counter = Counter()
    for rel, ck in checkpoints:
        cfg = ck["model_config"]
        configs[(cfg["n_layers"], cfg["d_model"], cfg["n_heads"], cfg["d_mlp"], cfg["vocab_size"])] += 1
        try:
            TinyDecoderOnlyTransformer(TransformerConfig.fromDict(cfg)).load_state_dict(
                ck["model_state_dict"], strict=True)
            loads += 1
        except Exception as exc:                       # report, never hide
            failures.append(f"{rel}: {type(exc).__name__}")

    n = len(checkpoints)
    lines += ["TOKENIZER",
              f"  vocabulary in src.tokenizer: {len(reference)} tokens",
              f"  checkpoints whose token_to_id equals it exactly: {same_vocab}/{n}", "",
              "MODEL CONFIGURATIONS  (n_layers, d_model, n_heads, d_mlp, vocab_size)"]
    for cfg, count in sorted(configs.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"      {cfg}  x{count}")
    lines += [f"  state dicts loading strictly into src.model at their recorded "
              f"configuration: {loads}/{n}"]
    lines += [f"      FAILED {f}" for f in failures]
    lines += ["", "TRAINING HYPERPARAMETERS  (as recorded in each checkpoint's arguments)"]
    for key in HYPERPARAMETERS:
        lines.append(f"      {key:16s} {tally(Counter(ck['args'].get(key) for _, ck in checkpoints))}")
    lines.append("")
    return same_vocab == n and loads == n


def resolve(value: str, path: Path) -> str:
    """Resolve a bare name to its module-level constant, in this file or the src module it came from."""
    name = value.split("#")[0].lstrip("= ").strip()
    if not name.isidentifier():
        return name
    candidates = [path]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and any(a.name == name for a in node.names):
            candidates.append(Path(*node.module.split(".")).with_suffix(".py"))
    for c in candidates:
        if c.exists():
            for node in ast.parse(c.read_text(encoding="utf-8")).body:
                if (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and getattr(node.targets[0], "id", None) == name and isinstance(node.value, ast.Constant)):
                    return repr(node.value.value)
    return name


def section_precision(lines: list[str]) -> bool:
    me = Path(__file__).resolve()
    sites, loops = [], []
    files = sorted(Path(".").glob("*.py"))
    for d in SOURCE_DIRS:
        files += sorted(Path(d).rglob("*.py"))
    for path in files:
        if path.resolve() == me:
            continue
        text = path.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            m = PRECISION.match(line)
            if m:
                sites.append((path.as_posix(), i, line.strip(), resolve(m.group(2), path)))
        if TRAINING_LOOP.search(text):
            loops.append(path.as_posix())
    values = sorted({v for *_, v in sites})
    lines += ["NUMERICAL PRECISION",
              f"  statements that set matmul precision (top-level *.py and {', '.join(SOURCE_DIRS)}):"]
    lines += [f"      {p}:{i}: {code}" + (f"   ({v})" if v not in code else "") for p, i, code, v in sites]
    lines += [f"  modules containing a training loop: {loops}",
              f"  distinct precision settings (names resolved to their values): {len(values)}  {values}", ""]
    return len(values) <= 1


def contains_key(obj, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(contains_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(contains_key(v, key) for v in obj)
    return False


def section_datasets(lines: list[str]) -> bool:
    expected: dict[str, str] = {}
    if DATA_MANIFEST.exists():
        for rel, meta in json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))["datasets"].items():
            if meta.get("sha256"):
                expected[rel] = meta["sha256"]
    manifests = reproduce.load_manifests()
    for path, man in manifests:
        for rel, want in reproduce.manifest_outputs(man, path).items():
            expected.setdefault(rel, want)
    ok = bad = absent = 0
    mismatched = []
    for rel, want in sorted(expected.items()):
        path = Path(rel)
        if not path.exists():
            absent += 1
        elif sha256(path) == want:
            ok += 1
        else:
            bad += 1
            mismatched.append(rel)
    seeded = sum(contains_key(man, "seed") for _, man in manifests)
    lines += ["DATASETS",
              f"  per-dataset manifests: {len(manifests)}   recording a generation seed: "
              f"{seeded}/{len(manifests)}",
              f"  datasets with a recorded SHA-256: {len(expected)}",
              f"  verified: {ok}   mismatched: {bad}   not present: {absent}"]
    lines += [f"      MISMATCH {rel}" for rel in mismatched]
    if absent:
        lines.append("  (absent datasets are regenerable: python reproduce.py data)")
    lines.append("")
    return bad == 0


def build() -> tuple[str, bool]:
    lines = ["SPECIFICATION VERIFICATION",
             "Generated by analysis/paper/spec_verification.py", ""]
    ok = section_architecture(lines)
    checkpoints, ck_ok = load_verified_checkpoints(lines)
    ok &= ck_ok
    ok &= section_checkpoints(lines, checkpoints)
    ok &= section_precision(lines)
    ok &= section_datasets(lines)
    lines.append(f"RESULT: {'all checks passed' if ok else 'FAILURES -- see above'}")
    return "\n".join(lines) + "\n", ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help=f"compare against {OUT} instead of writing it")
    args = ap.parse_args()
    text, ok = build()
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"{OUT}: {'identical' if same else 'DIFFERS'}; checks {'passed' if ok else 'FAILED'}")
        return 0 if same and ok else 1
    OUT.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
