#!/usr/bin/env python3
"""Cross-platform reproduction driver for the arithmetic-transformer study.

Pure standard library. Runs on Windows, macOS and Linux with any Python >= 3.9
that can import torch. Nothing here is Unix-specific: GPU selection is passed
through the subprocess environment, every path goes through pathlib, and the
interpreter is taken from sys.executable, so it works inside venv, conda or a
bare system install.

The dataset pipeline is NOT hardcoded. Every command is derived from the JSON
manifests tracked in this repository, so this driver cannot drift out of sync
with the data it rebuilds.

SUBCOMMANDS
  check-env   report platform, interpreter, torch and visible accelerators
  verify      hash every dataset present on disk against its manifest
  data        rebuild all regenerable datasets, in dependency order, and verify
  train       re-run training from the recorded job manifests (*.tsv)
  eval        re-run evaluation from the recorded job manifests (*.tsv)

EXAMPLES
  python reproduce.py check-env
  python reproduce.py verify
  python reproduce.py data --out-root repro
  python reproduce.py eval --jobs experiments/pass4/evals_2digit.tsv --gpus 0,1

Datasets regenerate bit-for-bit. Training does NOT: cuDNN kernel selection and
reduction order make GPU training nondeterministic, and identical seeds have
been observed to land 0.04 apart in final validation loss. Re-trained
checkpoints will therefore differ from the published ones; use the archived
checkpoints if you need to reproduce an evaluation exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent                 # repository root
PY = sys.executable                                     # this interpreter
MANIFEST_GLOBS = ("data/**/*manifest*.json", "data/**/manifest.json")
# Generators that write to a hardcoded path and take no output argument.
FIXED_PATH_GENERATORS = {
    "data/probe_v1": ["analysis.make_probe_sets_v2", "analysis.make_length_sets_v1"],
    "data/pass5": ["analysis.make_synthetic_aux_v1"],
}


# ----------------------------------------------------------------- utilities
def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# Fields that record WHERE a row came from rather than what it contains.
# make_mixed_dataset stamps these into every row, so a dataset rebuilt at a
# different relative path is byte-different but arithmetically identical.
PROVENANCE_FIELDS = ("_source_path",)


def content_sha256(path: Path) -> str:
    """Hash a JSONL dataset ignoring provenance-only fields.

    Uses a byte-level strip rather than json.loads per line: these files reach
    350 MB and full parsing would make verification take minutes per file.
    """
    pat = re.compile(rb',\s*"(?:' + b"|".join(f.encode() for f in PROVENANCE_FIELDS) + rb')":\s*"[^"]*"')
    h = hashlib.sha256()
    with path.open("rb") as f:
        for line in f:
            h.update(pat.sub(b"", line))
    return h.hexdigest()


SOURCE_PATH_FIELD = re.compile(rb'("_source_path":\s*")((?:[^"\\]|\\.)*)(")')


def normalize_source_paths(path: Path, out_root: Path | None) -> bool:
    """Rewrite each row's _source_path to its canonical repository-relative POSIX form.

    src.make_mixed_dataset records str(source path): that carries the --out-root
    prefix in a sandbox rebuild and backslashes on Windows. Neither is part of the
    dataset, and both would change its bytes and hash. Returns True if rewritten.
    """
    prefix = (out_root.as_posix().rstrip("/") + "/").encode() if out_root else None
    raw = path.read_bytes()

    def canonical(m: re.Match) -> bytes:
        value = m.group(2).replace(b"\\\\", b"/")       # JSON-escaped backslash -> /
        if prefix and value.startswith(prefix):
            value = value[len(prefix):]
        return m.group(1) + value + m.group(3)

    new = SOURCE_PATH_FIELD.sub(canonical, raw)
    if new != raw:
        path.write_bytes(new)
    return new != raw


def run(cmd: list[str], gpu: str | None = None, log: Path | None = None) -> int:
    """Run a subprocess from the project root. `gpu` sets CUDA_VISIBLE_DEVICES."""
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as fh:
            return subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return subprocess.call(cmd, cwd=ROOT, env=env)


def accelerators() -> tuple[str, int]:
    """Return (backend, count). Falls back to CPU when torch or CUDA is absent."""
    try:
        import torch
    except Exception:
        return "cpu (torch not importable)", 0
    if torch.cuda.is_available():
        return "cuda", torch.cuda.device_count()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", 1
    return "cpu", 0


# ----------------------------------------------------------------- manifests
def load_manifests() -> list[tuple[Path, dict]]:
    out, seen = [], set()
    for pattern in MANIFEST_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            if p in seen:
                continue
            seen.add(p)
            try:
                out.append((p, json.loads(p.read_text(encoding="utf-8"))))
            except Exception as exc:
                print(f"  ! unreadable manifest {p}: {exc}")
    return out


def manifest_outputs(man: dict, man_path: Path | None = None) -> dict[str, str]:
    """Map relative output path -> expected sha256, for any manifest schema.

    `man_path` lets the product-disjoint schema -- which records hashes per
    split but no paths -- resolve its outputs as siblings of the manifest file.
    """
    if "output" in man and "output_sha256" in man:                       # mixture
        return {man["output"]: man["output_sha256"]}
    if "files" in man:                                                    # sampled split
        return {v["path"]: v["sha256"] for v in man["files"].values()}
    if "splits" in man:                                                   # clean split
        res: dict[str, str] = {}
        rel_dir = None
        if man_path is not None:
            try:
                rel_dir = man_path.parent.relative_to(ROOT).as_posix()
            except ValueError:
                rel_dir = None
        for name, v in man["splits"].items():
            if "sha256" not in v:
                continue
            rel = v.get("path") or (f"{rel_dir}/mul_{name}.jsonl" if rel_dir else None)
            if rel:
                res[rel] = v["sha256"]
        return res
    return {}


def derive_command(man: dict, remap: dict[str, str], out_root: Path | None) -> list[str] | None:
    """Reconstruct the exact generation command from a manifest."""
    def dest(rel: str) -> str:
        return str(Path(out_root) / rel) if out_root else rel

    if "files" in man:                                                   # make_sampled_splits
        first = next(iter(man["files"].values()))["path"]
        outdir = dest(str(Path(first).parent))
        cmd = [PY, "-m", "src.make_sampled_splits",
               "--op", man["op"], "--digit-width", str(man["digit_width"]),
               "--train-examples", str(man["train_examples"]),
               "--val-examples", str(man["val_examples"]),
               "--test-examples", str(man["test_examples"]),
               "--seed", str(man["seed"]), "--output-dir", outdir]
        if not man.get("reversed_digits", True):
            cmd.append("--normal-digits")
        if man.get("eval_splits_first"):
            cmd.append("--eval-splits-first")
        return cmd

    if "splits" in man and man.get("policy", "").startswith("product-disjoint"):
        sample = next(iter(man["splits"].values()))
        outdir = dest(str(Path(sample["path"]).parent)) if "path" in sample else dest("data/mul2_clean")
        return [PY, "-m", "analysis.make_clean_splits_v1", outdir, str(man["seed"])]

    if "sources" in man and "output" in man:                             # make_mixed_dataset
        cmd = [PY, "-m", "src.make_mixed_dataset"]
        for s in man["sources"]:
            cmd += ["--source", remap.get(s["path"], s["path"]), s["take_arg"]]
        out = dest(man["output"])
        cmd += ["--output", out, "--manifest", out[:-6] + ".manifest.json",
                "--seed", str(man["seed"])]
        if man.get("shuffle"):
            cmd.append("--shuffle")
        if man.get("repeat_if_needed"):
            cmd.append("--repeat-if-needed")
        return cmd

    return None


def topo_order(entries: list[tuple[Path, dict]]) -> list[tuple[Path, dict]]:
    """Order manifests so every mixture runs after the sources it consumes."""
    produced: dict[str, int] = {}
    for i, (mpath, man) in enumerate(entries):
        for rel in manifest_outputs(man, mpath):
            produced[rel] = i
    order, state = [], {}

    def visit(i: int) -> None:
        if state.get(i) == 2:
            return
        if state.get(i) == 1:                       # cycle: emit and move on
            return
        state[i] = 1
        for s in entries[i][1].get("sources", []):
            j = produced.get(s["path"])
            if j is not None and j != i:
                visit(j)
        state[i] = 2
        order.append(entries[i])

    for i in range(len(entries)):
        visit(i)
    return order


# ----------------------------------------------------------------- commands
def cmd_check_env(_: argparse.Namespace) -> int:
    backend, n = accelerators()
    print("environment")
    print(f"  platform    {platform.platform()}")
    print(f"  python      {platform.python_version()} ({PY})")
    print(f"  project     {ROOT}")
    try:
        import torch
        print(f"  torch       {torch.__version__} (cuda {torch.version.cuda})")
    except Exception as exc:
        print(f"  torch       NOT AVAILABLE -- {exc}")
    print(f"  accelerator {backend}" + (f" x{n}" if n else ""))
    lock = ROOT / "provenance/requirements.lock"
    print(f"  lockfile    {'present' if lock.exists() else 'MISSING'} ({lock})")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Hash every dataset against the recorded manifests.

    The comprehensive provenance manifest covers all datasets, including the few
    directories whose generators emitted no manifest of their own; per-dataset
    manifests fill any remaining gaps.
    """
    base = Path(args.out_root) if args.out_root else Path(".")
    expected: dict[str, str] = {}

    provenance = ROOT / "provenance/paper_data_manifest.json"
    if provenance.exists():
        datasets = json.loads(provenance.read_text(encoding="utf-8")).get("datasets", {})
        for rel, meta in datasets.items():
            if meta.get("sha256"):
                expected[rel] = meta["sha256"]
        print(f"comprehensive manifest: {len(expected)} datasets")
    else:
        print("comprehensive manifest absent; using per-dataset manifests only")

    for path, man in load_manifests():
        for rel, want in manifest_outputs(man, path).items():
            expected.setdefault(rel, want)

    ok = bad = absent = 0
    print(f"verifying {len(expected)} datasets (root: {base})\n")
    for rel, want in sorted(expected.items()):
        f = (ROOT / base / rel) if args.out_root else (ROOT / rel)
        if not f.exists():
            absent += 1
            if args.verbose:
                print(f"  absent   {rel}")
            continue
        got = sha256(f)
        if got == want:
            ok += 1
            if args.verbose:
                print(f"  ok       {rel}")
        else:
            bad += 1
            print(f"  MISMATCH {rel}\n    expected {want}\n    actual   {got}")

    print(f"\n  {ok} verified, {bad} mismatched, {absent} not present")
    if absent and not args.out_root:
        print("  (absent files are regenerable: python reproduce.py data)")
    return 1 if bad else 0


def cmd_data(args: argparse.Namespace) -> int:
    out_root = Path(args.out_root) if args.out_root else None
    if out_root:
        print(f"rebuilding into {out_root}/ (originals untouched)\n")
    entries = topo_order(load_manifests())
    remap: dict[str, str] = {}
    order_shown: list[str] = []
    built = skipped = failed = 0
    if args.dry_run:
        print("DRY RUN -- commands in dependency order, nothing is executed\n")

    for path, man in entries:
        outs = manifest_outputs(man, path)
        cmd = derive_command(man, remap, out_root)
        label = next(iter(outs), str(path))
        if args.dry_run and cmd is not None:
            print(f"  {len(order_shown)+1:2d}. {label}")
            print(f"      {' '.join(cmd)}")
            order_shown.append(label)
            for rel in outs:
                if out_root:
                    remap[rel] = str(out_root / rel)
            built += 1
            continue
        if cmd is None:
            print(f"  skip     {label}  (no derivable command; schema: {sorted(man)[:3]})")
            skipped += 1
            continue
        target = ROOT / (out_root / label if out_root else Path(label))
        if target.exists() and not args.force:
            stale = [rel for rel, want in outs.items()             # present is not enough: verify it
                     if not (ROOT / (out_root / rel if out_root else Path(rel))).exists()
                     or sha256(ROOT / (out_root / rel if out_root else Path(rel))) != want]
            if not stale:
                print(f"  present  {label}  (verified; use --force to rebuild)")
                skipped += 1
                if out_root:
                    remap[label] = str(out_root / label)
                continue
            print(f"  rebuild  {label}  ({len(stale)} output(s) missing or not matching the recorded hash)")
        print(f"  build    {label}")
        tracked_manifest = path.read_bytes() if path.exists() else None   # restored after the run
        logf = (ROOT / "repro_logs" / (Path(label).stem + ".log")) if args.quiet else None

        # Product-disjoint splitters refuse to write into an existing directory
        # (an overwrite guard). On a fresh clone the directory already exists,
        # because its manifest is tracked beside the data. Build into a temp
        # sibling and move the outputs in, leaving the tracked manifest alone.
        if "splits" in man and cmd[2].startswith("analysis.make_clean_splits"):
            final_dir = ROOT / Path(cmd[3])
            if final_dir.exists():
                tmp_dir = final_dir.parent / (final_dir.name + ".repro_tmp")
                shutil.rmtree(tmp_dir, ignore_errors=True)
                cmd = list(cmd)
                cmd[3] = str(tmp_dir)
                rc = run(cmd, log=logf)
                if rc == 0:
                    final_dir.mkdir(parents=True, exist_ok=True)
                    for f in sorted(tmp_dir.glob("*.jsonl")):
                        shutil.move(str(f), str(final_dir / f.name))
                shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                rc = run(cmd, log=logf)
        else:
            rc = run(cmd, log=logf)
        if tracked_manifest is not None and path.read_bytes() != tracked_manifest:
            path.write_bytes(tracked_manifest)
            print(f"    restored tracked manifest {path.relative_to(ROOT).as_posix()}")
        if rc != 0:
            print(f"    FAILED (exit {rc})")
            failed += 1
            continue
        built += 1
        if "sources" in man:                              # make_mixed_dataset output
            for rel in outs:
                f = ROOT / (out_root / rel if out_root else Path(rel))
                if f.exists() and normalize_source_paths(f, out_root):
                    print(f"    normalised _source_path in {rel}")
        for rel, want in outs.items():
            f = ROOT / (out_root / rel if out_root else Path(rel))
            if not f.exists():
                print(f"    missing output {rel}")
                failed += 1
                continue
            orig = ROOT / rel
            if out_root and orig.exists():
                # sandbox rebuild: provenance paths legitimately differ
                same = content_sha256(f) == content_sha256(orig)
                flag = "CONTENT OK" if same else "CONTENT MISMATCH"
            else:
                same = sha256(f) == want
                flag = "OK" if same else "HASH MISMATCH"
            print(f"    {flag}  {rel}")
            if not same:
                failed += 1
            elif out_root:
                remap[rel] = str(out_root / rel)

    if out_root or args.dry_run:
        print("\nfixed-path generators (they write to fixed paths, so run them manually):")
        for d, mods in FIXED_PATH_GENERATORS.items():
            for m in mods:
                print(f"  {PY} -m {m}        # writes {d}")
    else:
        print("\nfixed-path generators:")
        provenance = ROOT / "provenance" / "paper_data_manifest.json"
        expected = (json.loads(provenance.read_text(encoding="utf-8")).get("datasets", {})
                    if provenance.exists() else {})
        for d, mods in FIXED_PATH_GENERATORS.items():
            want = [r for r in expected if r.startswith(d + "/")]
            if want and all((ROOT / r).exists() for r in want) and not args.force:
                print(f"  skip (exists) {d}")
                skipped += 1
                continue
            for m in mods:
                print(f"  {m}  ->  {d}")
                log = (ROOT / "repro_logs" / (m.rsplit(".", 1)[-1] + ".log")) if args.quiet else None
                rc = run([PY, "-m", m], log=log)
                if rc:
                    print(f"    FAILED (exit {rc})")
                    failed += 1
                else:
                    built += 1
    print(f"\n  {built} built, {skipped} skipped, {failed} problems")
    return 1 if failed else 0


def _dispatch(jobs: list[list[str]], gpus: list[str], logs: list[Path]) -> int:
    """Run jobs across the given devices, one concurrent job per device."""
    running: list[tuple[subprocess.Popen, str, Path]] = []
    failures = 0
    queue = list(zip(jobs, logs))
    while queue or running:
        while queue and len(running) < max(1, len(gpus)):
            cmd, log = queue.pop(0)
            free = list(gpus)                            # devices not held by a running job
            for _, held, _ in running:
                if held in free:
                    free.remove(held)
            gpu = free[0] if gpus else None
            log.parent.mkdir(parents=True, exist_ok=True)
            fh = log.open("w", encoding="utf-8")
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                                             stderr=subprocess.STDOUT), gpu or "cpu", log))
            print(f"  [{gpu or 'cpu'}] {' '.join(cmd[2:6])} ...")
        done = [t for t in running if t[0].poll() is not None]
        for proc, gpu, log in done:
            running.remove((proc, gpu, log))
            if proc.returncode != 0:
                failures += 1
                print(f"  FAILED (exit {proc.returncode}) -- see {log}")
        if running and not done:
            time.sleep(0.2)                       # wake when any job finishes, not only the oldest
    return failures


def _read_jobs(tsv: Path) -> list[list[str]]:
    rows = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(line.split("\t"))
    return rows


def cmd_train(args: argparse.Namespace) -> int:
    gpus = args.gpus.split(",") if args.gpus else []
    cmds, logs = [], []
    for row in _read_jobs(Path(args.jobs)):
        out, train, val, extra = row[0], row[1], row[2], " ".join(row[3:])   # as run_trains.sh
        if (ROOT / out / "final.pt").exists() and not args.force:            # finished runs only
            print(f"  skip (complete) {out}")
            continue
        if (ROOT / out).exists():
            print(f"  rerun (incomplete: no final.pt) {out}")
        cmds.append([PY, "-m", "src.train", "--train-path", train, "--val-path", val,
                     "--output-dir", out] + extra.split())
        logs.append(ROOT / "repro_logs" / (Path(out).name + ".log"))
    print(f"dispatching {len(cmds)} training runs over {gpus or ['cpu']}\n")
    return 1 if _dispatch(cmds, gpus, logs) else 0


def cmd_eval(args: argparse.Namespace) -> int:
    gpus = args.gpus.split(",") if args.gpus else []
    cmds, logs = [], []
    for row in _read_jobs(Path(args.jobs)):
        ckpt, data, out = row[0], row[1], row[2]
        if (ROOT / out).exists() and not args.force:
            print(f"  skip (exists) {out}")
            continue
        cmds.append([PY, "-m", "src.eval", "--checkpoint", ckpt, "--data-path", data,
                     "--results-json", out, "--print-examples", "0", "--print-failures", "0",
                     "--max-new-tokens", "16"])   # as for every committed result
        logs.append(ROOT / "repro_logs" / (Path(out).stem + ".evallog"))
    print(f"dispatching {len(cmds)} evaluations over {gpus or ['cpu']}\n")
    return 1 if _dispatch(cmds, gpus, logs) else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduction driver.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-env").set_defaults(fn=cmd_check_env)

    v = sub.add_parser("verify")
    v.add_argument("--out-root", default=None, help="verify a rebuild directory instead of the originals")
    v.add_argument("-v", "--verbose", action="store_true")
    v.set_defaults(fn=cmd_verify)

    d = sub.add_parser("data")
    d.add_argument("--out-root", default=None,
                   help="sandbox rebuild into this directory instead of the canonical paths; "
                        "byte hashes will differ because make_mixed_dataset records source "
                        "paths per row, so comparison falls back to content hashes")
    d.add_argument("--force", action="store_true", help="rebuild even if the output already exists")
    d.add_argument("-q", "--quiet", action="store_true", help="send generator output to repro_logs/")
    d.add_argument("-n", "--dry-run", action="store_true", help="print the derived commands without running them")
    d.set_defaults(fn=cmd_data)

    for name, fn in (("train", cmd_train), ("eval", cmd_eval)):
        p = sub.add_parser(name)
        p.add_argument("--jobs", required=True, help="a recorded *.tsv job manifest")
        p.add_argument("--gpus", default=None, help="comma-separated device ids, e.g. 0,1,2,3")
        p.add_argument("--force", action="store_true", help="re-run even if the output exists")
        p.set_defaults(fn=fn)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
