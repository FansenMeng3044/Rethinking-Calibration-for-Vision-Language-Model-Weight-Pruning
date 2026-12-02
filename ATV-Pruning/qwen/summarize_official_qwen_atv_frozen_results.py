#!/usr/bin/env python3
"""Build a compact comparison of official ATV and frozen-selection extension."""

import argparse
import csv
import json
from pathlib import Path


PRIMARY_METRICS = (
    ("OK-VQA", "ok_vqa_val2014", "exact_match,none", 100.0, "accuracy (%)"),
    ("VizWiz-VQA", "vizwiz_vqa_val", "exact_match,none", 100.0, "accuracy (%)"),
    ("TextVQA", "textvqa_val", "exact_match,none", 100.0, "accuracy (%)"),
    ("GQA", "gqa", "exact_match,none", 100.0, "accuracy (%)"),
    ("POPE", "pope", "pope_accuracy,none", 100.0, "accuracy (%)"),
    ("ScienceQA-IMG", "scienceqa_img", "exact_match,none", 100.0, "accuracy (%)"),
    ("MMBench EN Dev", "mmbench_en_dev", "gpt_eval_score,none", 1.0, "score"),
    ("MMMU Val", "mmmu_val", "mmmu_acc,none", 100.0, "accuracy (%)"),
)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def metric(summary: dict, task: str, key: str) -> float:
    return float(summary["results"][task]["metrics"][key])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--frozen-summary", type=Path, required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--hint-manifest", type=Path, required=True)
    parser.add_argument("--selection-cache", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    baseline = read_json(args.baseline_summary)
    frozen = read_json(args.frozen_summary)
    calibration_manifest = read_json(args.calibration_manifest)
    hint_manifest = read_json(args.hint_manifest)
    selection_cache = read_json(args.selection_cache)
    if baseline.get("status") != "complete" or frozen.get("status") != "complete":
        raise RuntimeError("Both nine-eval summaries must be complete")

    rows = []
    for display, task, key, scale, unit in PRIMARY_METRICS:
        baseline_value = metric(baseline, task, key) * scale
        frozen_value = metric(frozen, task, key) * scale
        rows.append(
            {
                "benchmark": display,
                "metric": key,
                "unit": unit,
                "official_atv": baseline_value,
                "sameimage_frozen": frozen_value,
                "delta_frozen_minus_official": frozen_value - baseline_value,
            }
        )

    baseline_mme_perception = metric(
        baseline, "mme", "mme_perception_score,none"
    )
    baseline_mme_cognition = metric(
        baseline, "mme", "mme_cognition_score,none"
    )
    frozen_mme_perception = metric(
        frozen, "mme", "mme_perception_score,none"
    )
    frozen_mme_cognition = metric(
        frozen, "mme", "mme_cognition_score,none"
    )
    baseline_mme = baseline_mme_perception + baseline_mme_cognition
    frozen_mme = frozen_mme_perception + frozen_mme_cognition
    rows.append(
        {
            "benchmark": "MME",
            "metric": "perception + cognition",
            "unit": "points",
            "official_atv": baseline_mme,
            "sameimage_frozen": frozen_mme,
            "delta_frozen_minus_official": frozen_mme - baseline_mme,
        }
    )

    accuracy_rows = [row for row in rows if row["unit"] != "points"]
    baseline_average = sum(
        row["official_atv"] for row in accuracy_rows
    ) / len(accuracy_rows)
    frozen_average = sum(
        row["sameimage_frozen"] for row in accuracy_rows
    ) / len(accuracy_rows)
    payload = {
        "experiment": {
            "base_model": "Qwen2-VL-7B-Instruct",
            "official_atv": {
                "calibration": "official ShareGPT4V multimodal",
                "seed": 21,
                "nsamples": 128,
                "alpha": 1.0,
                "sparsity": 0.6,
            },
            "sameimage_frozen": {
                "calibration": (
                    "same official multimodal stream plus one-to-one "
                    "same-image key-content/hint text statistics"
                ),
                "visual_selection": (
                    "exact frozen official multimodal ATV cache"
                ),
                "multimodal_weight": 0.5,
                "text_weight": 0.5,
                "sparsity": 0.6,
            },
        },
        "provenance": {
            "calibration_manifest": str(
                args.calibration_manifest.resolve()
            ),
            "selected_rows_sha256": calibration_manifest[
                "selected_rows_sha256"
            ],
            "hint_manifest": str(args.hint_manifest.resolve()),
            "hint_content_sha256": hint_manifest["content_sha256"],
            "hint_prompt_sha256": hint_manifest["prompt_sha256"],
            "selection_cache": str(args.selection_cache.resolve()),
            "selection_cache_layers": len(selection_cache["layers"]),
            "selection_cache_samples_per_layer": len(
                selection_cache["layers"][0]["indices"]
            ),
        },
        "metrics": rows,
        "eight_accuracy_style_mean": {
            "note": "Unweighted mean of eight percentage-scale tasks; excludes MME",
            "official_atv": baseline_average,
            "sameimage_frozen": frozen_average,
            "delta_frozen_minus_official": frozen_average - baseline_average,
        },
        "mme_breakdown": {
            "official_atv": {
                "perception": baseline_mme_perception,
                "cognition": baseline_mme_cognition,
                "total": baseline_mme,
            },
            "sameimage_frozen": {
                "perception": frozen_mme_perception,
                "cognition": frozen_mme_cognition,
                "total": frozen_mme,
            },
        },
    }

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output_prefix.with_suffix(".json")
    csv_path = args.output_prefix.with_suffix(".csv")
    markdown_path = args.output_prefix.with_suffix(".md")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with markdown_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "| Benchmark | Official ATV | Same-image frozen | Delta |\n"
            "|---|---:|---:|---:|\n"
        )
        for row in rows:
            handle.write(
                f"| {row['benchmark']} | {row['official_atv']:.4f} | "
                f"{row['sameimage_frozen']:.4f} | "
                f"{row['delta_frozen_minus_official']:+.4f} |\n"
            )
        handle.write(
            "\nEight-task percentage mean (excluding MME): "
            f"{baseline_average:.4f} -> {frozen_average:.4f} "
            f"({frozen_average - baseline_average:+.4f}).\n"
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {markdown_path}")


if __name__ == "__main__":
    main()
