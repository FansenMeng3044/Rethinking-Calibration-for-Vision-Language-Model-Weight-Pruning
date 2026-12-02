#!/usr/bin/env python3
"""Strictly verify the nine lmms-eval v0.4 artifacts used by ATV."""

import argparse
import json
from pathlib import Path


EXPECTED_ROWS = {
    "ok_vqa_val2014": 5046,
    "vizwiz_vqa_val": 4319,
    "textvqa_val": 5000,
    "gqa": 12578,
    "pope": 9000,
    "scienceqa_img": 2017,
    "mmbench_en_dev": 4329,
    "mme": 2374,
    "mmmu_val": 900,
}


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path)
    args = parser.parse_args()

    if not args.result_root.is_dir():
        raise FileNotFoundError(args.result_root)
    result_paths = sorted(args.result_root.rglob("*_results.json"))
    if not result_paths:
        raise FileNotFoundError(
            f"No lmms-eval results JSON under {args.result_root}"
        )

    task_results: dict[str, dict] = {}
    for path in result_paths:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        results = payload.get("results")
        if isinstance(results, dict):
            for task, values in results.items():
                task_results[task] = {
                    "path": str(path.resolve()),
                    "metrics": values,
                }

    missing_results = sorted(set(EXPECTED_ROWS) - set(task_results))
    if missing_results:
        raise RuntimeError(
            f"Missing official eval result blocks: {missing_results}"
        )

    samples: dict[str, dict] = {}
    for task, expected_rows in EXPECTED_ROWS.items():
        candidates = sorted(
            args.result_root.rglob(f"*_samples_{task}.jsonl"),
            key=lambda path: path.stat().st_mtime_ns,
        )
        if not candidates:
            raise FileNotFoundError(
                f"Missing samples JSONL for official eval task {task}"
            )
        path = candidates[-1]
        rows = count_lines(path)
        if rows != expected_rows:
            raise RuntimeError(
                f"Official eval task {task} has {rows} sample rows; expected "
                f"{expected_rows}: {path}"
            )
        samples[task] = {
            "path": str(path.resolve()),
            "rows": rows,
        }

    summary = {
        "status": "complete",
        "task_count": len(EXPECTED_ROWS),
        "tasks": list(EXPECTED_ROWS),
        "results": task_results,
        "samples": samples,
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.summary_out.with_name(
            f"{args.summary_out.name}.tmp"
        )
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(args.summary_out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Official Qwen ATV nine-eval verification: COMPLETE")


if __name__ == "__main__":
    main()
