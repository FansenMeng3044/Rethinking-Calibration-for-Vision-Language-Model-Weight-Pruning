#!/usr/bin/env python3
"""Inspect source boundaries in the official LLaVA-NeXT raw-format JSON."""

import argparse
import collections
import json
from pathlib import Path


def source_signature(row: dict, signature_field: str) -> tuple[str, str]:
    if signature_field == "image_prefix":
        image = row.get("image")
        if isinstance(image, str) and image:
            return "image_prefix", image.split("/", 1)[0]
        return "image_prefix", "<missing>"
    if signature_field == "id_prefix":
        identifier = str(row.get("id", ""))
        return "id_prefix", identifier.split("_", 1)[0]
    for key in (
        "data_source",
        "source",
        "dataset",
        "dataset_name",
        "origin",
    ):
        value = row.get(key)
        if isinstance(value, str) and value:
            return key, value
    image = row.get("image")
    if isinstance(image, str) and image:
        return "image_prefix", image.split("/", 1)[0]
    identifier = str(row.get("id", ""))
    return "id_prefix", identifier.split("_", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", type=Path)
    parser.add_argument(
        "--signature-field",
        choices=("auto", "image_prefix", "id_prefix"),
        default="auto",
    )
    args = parser.parse_args()

    with args.json_path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON list")

    counts = collections.Counter(
        source_signature(row, args.signature_field) for row in rows
    )
    runs: list[tuple[int, int, tuple[str, str]]] = []
    start = 0
    signature = source_signature(rows[0], args.signature_field)
    for index, row in enumerate(rows[1:], 1):
        current = source_signature(row, args.signature_field)
        if current != signature:
            runs.append((start, index, signature))
            start, signature = index, current
    runs.append((start, len(rows), signature))

    print(f"rows={len(rows)}")
    print(f"keys={sorted(rows[0])}")
    for index in (0, 1, min(10, len(rows) - 1), len(rows) - 1):
        row = rows[index]
        print(
            json.dumps(
                {
                    "index": index,
                    "id": row.get("id"),
                    "image": row.get("image"),
                    "signature": source_signature(row, args.signature_field),
                    "keys": sorted(row),
                    "first_conversation": (
                        row.get("conversations", [None])[0]
                        if row.get("conversations")
                        else None
                    ),
                },
                ensure_ascii=False,
            )
        )
    print("COUNTS")
    for signature, count in counts.most_common():
        print(json.dumps({"signature": signature, "count": count}))
    print("CONTIGUOUS_RUNS")
    for start, end, signature in runs:
        print(
            json.dumps(
                {
                    "start": start,
                    "end": end,
                    "count": end - start,
                    "signature": signature,
                }
            )
        )


if __name__ == "__main__":
    main()
