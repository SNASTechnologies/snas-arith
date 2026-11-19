from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from itertools import cycle, islice
from pathlib import Path
from typing import Any


idPrefix = "mixed"
idWidth = 8
hashChunkSize = 1024 * 1024
manifestSuffix = ".manifest.json"


def sha256File(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(hashChunkSize), b""):
            digest.update(chunk)

    return digest.hexdigest()


def readJsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for lineIndex, line in enumerate(file):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            row["_source_path"] = str(path)
            row["_source_line"] = lineIndex
            row["_original_id"] = row.get("id")
            rows.append(row)

    if not rows:
        raise ValueError(f"No rows found in {path}")

    return rows


def writeJsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for index, row in enumerate(rows):
            out = dict(row)
            out["id"] = f"{idPrefix}_{index:0{idWidth}d}"
            out["_mix_index"] = index
            file.write(json.dumps(out) + "\n")


def parseTake(take: str, available: int) -> int:
    if take == "all":
        return available

    count = int(take)

    if count < 0:
        raise ValueError("TAKE must be nonnegative or 'all'.")

    return count


def takeRows(
    rows: list[dict[str, Any]],
    count: int,
    *,
    repeatIfNeeded: bool,
) -> list[dict[str, Any]]:
    if count > len(rows) and not repeatIfNeeded:
        raise ValueError(
            f"Requested {count} rows, but source only has {len(rows)}. "
            f"Use --repeat-if-needed to allow repeated examples."
        )

    return [dict(row) for row in islice(cycle(rows), count)]


def defaultManifestPath(outputPath: Path) -> Path:
    return outputPath.with_suffix(outputPath.suffix + manifestSuffix)


def parseArgs() -> argparse.Namespace:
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

    return parser.parse_args()


def main() -> None:
    args = parseArgs()

    allRows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []

    for sourceText, takeText in args.source:
        sourcePath = Path(sourceText)

        if not sourcePath.exists():
            raise FileNotFoundError(f"Source file not found: {sourcePath}")

        rows = readJsonl(sourcePath)
        count = parseTake(takeText, len(rows))
        selected = takeRows(rows, count, repeatIfNeeded=args.repeat_if_needed)

        allRows.extend(selected)

        sources.append(
            {
                "path": str(sourcePath),
                "sha256": sha256File(sourcePath),
                "available_rows": len(rows),
                "taken_rows": len(selected),
                "take_arg": takeText,
            }
        )

    if args.shuffle:
        random.Random(args.seed).shuffle(allRows)

    writeJsonl(allRows, args.output)

    opCounts = Counter(row.get("op", "UNKNOWN") for row in allRows)

    manifest = {
        "output": str(args.output),
        "output_sha256": sha256File(args.output),
        "total_rows": len(allRows),
        "shuffle": args.shuffle,
        "seed": args.seed,
        "repeat_if_needed": args.repeat_if_needed,
        "op_counts": dict(opCounts),
        "sources": sources,
    }

    manifestPath = args.manifest
    if manifestPath is None:
        manifestPath = defaultManifestPath(args.output)

    manifestPath.parent.mkdir(parents=True, exist_ok=True)

    with manifestPath.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print(f"Wrote mixed dataset to {args.output}")
    print(f"Wrote manifest to {manifestPath}")
    print(f"Total rows: {len(allRows)}")
    print(f"Operation counts: {dict(opCounts)}")


if __name__ == "__main__":
    main()
