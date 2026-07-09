from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            row["_source_path"] = str(path)
            row["_source_line"] = line_idx
            row["_original_id"] = row.get("id")
            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def write_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            out = dict(row)
            out["id"] = f"mixed_{idx:08d}"
            out["_mix_index"] = idx
            f.write(json.dumps(out) + "\n")


def parse_take(take: str, n_available: int) -> int:
    if take == "all":
        return n_available

    n = int(take)

    if n < 0:
        raise ValueError("TAKE must be nonnegative or 'all'.")

    return n


def take_rows(
    rows: list[dict[str, Any]],
    n_take: int,
    *,
    repeat_if_needed: bool,
) -> list[dict[str, Any]]:
    if n_take <= len(rows):
        return [dict(row) for row in rows[:n_take]]

    if not repeat_if_needed:
        raise ValueError(
            f"Requested {n_take} rows, but source only has {len(rows)}. "
            f"Use --repeat-if-needed to allow repeated examples."
        )

    out: list[dict[str, Any]] = []

    while len(out) < n_take:
        for row in rows:
            if len(out) >= n_take:
                break
            out.append(dict(row))

    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a reproducible mixed JSONL arithmetic dataset."
    )

    parser.add_argument(
        "--source",
        action="append",
        nargs=2,
        metavar=("PATH", "TAKE"),
        required=True,
        help=(
            "Source JSONL path and number of rows to take. "
            "TAKE can be an integer or 'all'. "
            "Example: --source data/add.jsonl all"
        ),
    )

    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--repeat-if-needed", action="store_true")

    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []

    for source_path_str, take_str in args.source:
        source_path = Path(source_path_str)

        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        rows = read_jsonl(source_path)
        n_take = parse_take(take_str, len(rows))
        selected = take_rows(
            rows,
            n_take,
            repeat_if_needed=args.repeat_if_needed,
        )

        all_rows.extend(selected)

        source_manifest.append(
            {
                "path": str(source_path),
                "sha256": sha256_file(source_path),
                "available_rows": len(rows),
                "taken_rows": len(selected),
                "take_arg": take_str,
            }
        )

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(all_rows)

    write_jsonl(all_rows, args.output)

    op_counts = Counter(row.get("op", "UNKNOWN") for row in all_rows)

    output_sha256 = sha256_file(args.output)

    manifest = {
        "output": str(args.output),
        "output_sha256": output_sha256,
        "total_rows": len(all_rows),
        "shuffle": args.shuffle,
        "seed": args.seed,
        "repeat_if_needed": args.repeat_if_needed,
        "op_counts": dict(op_counts),
        "sources": source_manifest,
    }

    manifest_path = args.manifest
    if manifest_path is None:
        manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote mixed dataset to {args.output}")
    print(f"Wrote manifest to {manifest_path}")
    print(f"Total rows: {len(all_rows)}")
    print(f"Operation counts: {dict(op_counts)}")


if __name__ == "__main__":
    main()
