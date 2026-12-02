#!/usr/bin/env python3
"""Static audit of the official ATV-to-LLaVA-NeXT migration."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--original-atv-root",
        type=Path,
        required=True,
        help="Root of the official ATV-Pruning checkout.",
    )
    parser.add_argument(
        "--tamp-root",
        type=Path,
        required=True,
        help="Root of the TAMP checkout containing the LLaVA port.",
    )
    parser.add_argument(
        "--runner",
        type=Path,
        required=True,
        help="ATV LLaVA calibration runner.",
    )
    return parser.parse_args()


def definitions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }


def require_text(path: Path, needle: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if needle not in text:
        raise SystemExit(f"FAIL: {label}: {needle!r} missing from {path}")
    print(f"PASS: {label}")


def main() -> None:
    args = parse_args()
    original = args.original_atv_root / "qwen" / "activation_aware_pruner.py"
    port = args.tamp_root / "llava" / "pruners" / "wanda_pruner.py"
    evaluate = args.tamp_root / "llava" / "evaluate.py"

    for path in (original, port, evaluate, args.runner):
        if not path.is_file():
            raise SystemExit(f"FAIL: required file missing: {path}")

    original_defs = definitions(original)
    port_defs = definitions(port)
    for definition in ("WrappedATV", "ActivationAwarePruner"):
        if definition not in original_defs:
            raise SystemExit(
                f"FAIL: official ATV definition {definition} is missing"
            )
    for definition in (
        "WrappedATV",
        "compute_atv_text_only_selection",
        "compute_atv_visual_token_selection",
        "LLaVALayerATVPruner",
    ):
        if definition not in port_defs:
            raise SystemExit(f"FAIL: port definition {definition} is missing")
        print(f"PASS: port defines {definition}")

    require_text(
        original,
        "cos_dist = 1 - cos_sim",
        "official cosine-distance rule",
    )
    require_text(
        original,
        "k = round(min(1, self.alpha * cos_dist_avg) * num_text_tokens)",
        "official alpha/k rule",
    )
    require_text(
        original,
        "k = min(num_img_tokens, k)",
        "official visual-token clamp",
    )
    require_text(
        port,
        "distance = 1 - F.cosine_similarity(",
        "LLaVA cosine-distance mapping",
    )
    require_text(
        port,
        "k = round(selection_scale * counts[\"text_tokens\"])",
        "LLaVA alpha/k mapping",
    )
    require_text(
        port,
        "k = min(counts[\"visual_tokens\"], k)",
        "LLaVA visual-token clamp",
    )
    require_text(
        port,
        "text_tokens = inp[~image_mask & valid_mask]",
        "all valid non-padding text tokens retained",
    )
    require_text(
        port,
        "selected_visual_tokens = visual_tokens[selected_idxs]",
        "only selected visual tokens retained",
    )
    require_text(
        port,
        "sparsity_ratio_granularity must be omitted or 'none'",
        "uniform-sparsity guard",
    )
    require_text(
        port,
        "return _ATVUniformSparsity(ratio)",
        "ATV bypasses TAMP nonuniform sparsity allocators",
    )
    require_text(
        port,
        '"mode": "text_only_zero_visual"',
        "explicit text-only zero-visual ATV mode",
    )
    require_text(
        port,
        '"mean_cosine_distance": None',
        "undefined text-only visual distance is not fabricated",
    )
    require_text(
        evaluate,
        'choices=["wanda", "sparsegpt", "magnitude", "atv", "tamp"]',
        "ATV CLI registration",
    )
    require_text(args.runner, "--prune_method atv", "runner selects ATV")
    require_text(
        args.runner,
        "--sparsity_ratio_granularity none",
        "runner enforces uniform sparsity",
    )
    print("ATV_LLAVA_MIGRATION_STATIC_VALIDATION_OK")


if __name__ == "__main__":
    main()
