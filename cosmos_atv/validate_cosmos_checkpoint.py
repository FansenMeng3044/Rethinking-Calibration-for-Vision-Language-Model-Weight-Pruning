#!/usr/bin/env python3
"""Reload and strictly validate a saved Cosmos ATV Reasoner checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoProcessor, Cosmos3EdgeForConditionalGeneration

import cosmos_atv_prune as atv


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def assert_zero_report(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    for branch in ("vision", "ar", "combined_target_linears"):
        for key in ("parameters", "zeros"):
            if int(actual[branch][key]) != int(expected[branch][key]):
                raise RuntimeError(
                    f"Reloaded {branch}.{key}={actual[branch][key]} != saved {expected[branch][key]}"
                )
        if not math.isclose(
            float(actual[branch]["zero_ratio"]),
            float(expected[branch]["zero_ratio"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"Reloaded {branch} zero ratio changed: "
                f"{actual[branch]['zero_ratio']} != {expected[branch]['zero_ratio']}"
            )


def weight_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    mapping = payload.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise RuntimeError(f"Invalid safetensors index: {index_path}")
    return {str(key): str(value) for key, value in mapping.items()}


def compare_non_target_tensors(
    base_dir: Path,
    checkpoint_dir: Path,
    ar_target_modules: list[str],
) -> dict[str, Any]:
    base_map = weight_map(base_dir)
    checkpoint_map = weight_map(checkpoint_dir)
    if set(base_map) != set(checkpoint_map):
        missing = sorted(set(base_map) - set(checkpoint_map))
        extra = sorted(set(checkpoint_map) - set(base_map))
        raise RuntimeError(
            f"Checkpoint tensor-key mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    target_keys = {f"{name}.weight" for name in ar_target_modules}
    missing_targets = sorted(target_keys - set(base_map))
    if missing_targets:
        raise RuntimeError(f"AR target tensors missing from checkpoint index: {missing_targets[:5]}")

    groups: dict[tuple[str, str], list[str]] = {}
    for key in sorted(set(base_map) - target_keys):
        groups.setdefault((base_map[key], checkpoint_map[key]), []).append(key)
    compared = 0
    mismatches: list[str] = []
    for (base_shard, checkpoint_shard), keys in groups.items():
        with safe_open(base_dir / base_shard, framework="pt", device="cpu") as dense_file, safe_open(
            checkpoint_dir / checkpoint_shard, framework="pt", device="cpu"
        ) as sparse_file:
            for key in keys:
                dense = dense_file.get_tensor(key)
                sparse = sparse_file.get_tensor(key)
                if dense.dtype != sparse.dtype or dense.shape != sparse.shape or not torch.equal(dense, sparse):
                    mismatches.append(key)
                compared += 1
    if mismatches:
        raise RuntimeError(
            "ATV changed non-target Reasoner tensors; first mismatches: "
            + ", ".join(mismatches[:10])
        )
    return {
        "target_tensor_count": len(target_keys),
        "non_target_tensor_count": compared,
        "non_target_bitwise_equal": compared,
        "non_target_mismatches": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--protocol", choices=("joint", "separate"), required=True)
    parser.add_argument("--preset", choices=("mmbench", "mmmu", "okvqa"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    if state.get("phase") != "complete":
        raise RuntimeError(f"Pruning state is not complete: {state}")
    if metadata.get("protocol_short") != args.protocol:
        raise RuntimeError(f"Protocol mismatch: {metadata.get('protocol_short')} != {args.protocol}")
    if metadata.get("algorithm") != "ATV-Pruning":
        raise RuntimeError(f"Not an ATV checkpoint: {metadata.get('algorithm')!r}")
    expected_variant = (
        "official_multimodal_visual_cosine"
        if args.protocol == "joint"
        else "text_only_zero_visual_ablation"
    )
    if metadata.get("algorithm_variant") != expected_variant:
        raise RuntimeError(
            f"ATV variant mismatch: {metadata.get('algorithm_variant')!r} != {expected_variant!r}"
        )
    if bool(metadata.get("official_multimodal_atv")) != (args.protocol == "joint"):
        raise RuntimeError("official_multimodal_atv flag contradicts the selected protocol")
    if metadata.get("partial_run") and not args.allow_partial:
        raise RuntimeError("Formal checkpoint cannot be a partial-layer run")
    if not metadata.get("partial_run"):
        if int(metadata.get("vision_layers_requested", -1)) != 0:
            raise RuntimeError("ATV checkpoint attempted vision-layer pruning")
        if int(metadata.get("ar_layers_requested", -1)) != 28:
            raise RuntimeError("Formal checkpoint did not prune all 28 AR layers")
    if not metadata.get("generator_excluded"):
        raise RuntimeError("Generator exclusion is not recorded")
    if (
        not metadata.get("vision_encoder_dense")
        or not metadata.get("projector_dense")
        or not metadata.get("embedding_norm_lm_head_dense")
    ):
        raise RuntimeError("Dense vision/projector/embedding/norm/lm_head contract changed")
    if float(metadata.get("vision_sparsity_target", -1)) != 0.0:
        raise RuntimeError("ATV metadata contains non-zero vision sparsity")
    layer_statistics = metadata.get("layer_statistics")
    expected_layers = int(metadata.get("ar_layers_requested", -1))
    if not isinstance(layer_statistics, list) or len(layer_statistics) != expected_layers:
        raise RuntimeError(
            f"Expected {expected_layers} ATV layer statistics, got "
            f"{None if not isinstance(layer_statistics, list) else len(layer_statistics)}"
        )
    for index, layer in enumerate(layer_statistics):
        if args.protocol == "joint":
            if layer.get("mode") != "multimodal_atv":
                raise RuntimeError(f"Joint ATV layer {index} has wrong mode")
            if layer.get("mean_cosine_distance") is None or not layer.get("alpha_effective"):
                raise RuntimeError(f"Joint ATV layer {index} lacks effective visual selection")
            if any(int(value) <= 0 for value in layer.get("visual_tokens", [])):
                raise RuntimeError(f"Joint ATV layer {index} contains no visual tokens")
        else:
            if layer.get("mode") != "text_only_zero_visual":
                raise RuntimeError(f"Text-only ATV layer {index} has wrong mode")
            if layer.get("mean_cosine_distance") is not None or layer.get("selection_scale") is not None:
                raise RuntimeError(f"Text-only ATV layer {index} fabricated visual selection")
            if layer.get("alpha_effective"):
                raise RuntimeError(f"Text-only ATV layer {index} incorrectly enables alpha")
            if any(int(value) != 0 for value in layer.get("visual_tokens", [])):
                raise RuntimeError(f"Text-only ATV layer {index} contains visual tokens")
            if any(int(value) != 0 for value in layer.get("selected_visual_tokens", [])):
                raise RuntimeError(f"Text-only ATV layer {index} selected visual tokens")

    checkpoint = run_dir / "checkpoint"
    required_files = ("config.json", "model.safetensors.index.json", "processor_config.json")
    for name in required_files:
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(checkpoint / name)

    device = torch.device(args.device)
    dtype_name = str(metadata["dtype"])
    model = Cosmos3EdgeForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=dtype_from_name(dtype_name),
        low_cpu_mem_usage=True,
        attn_implementation=str(metadata["attention_implementation"]),
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(checkpoint)

    audit = atv.module_audit(model)
    if audit["generator_modules"]:
        raise RuntimeError("Reloaded Reasoner unexpectedly contains Generator parameters")
    max_ar = int(metadata["ar_layers_requested"]) if metadata.get("partial_run") else 0
    actual_zero_report = atv.target_zero_report(
        model,
        max_ar_layers=max_ar,
    )
    assert_zero_report(actual_zero_report, metadata["zero_report"])
    non_target_validation = compare_non_target_tensors(
        Path(metadata["model_path"]).resolve(),
        checkpoint,
        audit["ar_linear_names"],
    )

    calibration_args = SimpleNamespace(
        protocol=args.protocol,
        calibration_preset=[args.preset],
        preset_file=str(Path(__file__).with_name("calibration_presets.json")),
        calibration_json=[],
        ar_calibration_json=[],
        verification_json=[],
        image_root=[],
        nsamples=1,
        nsamples_per_file=0,
    )
    atv.apply_calibration_presets(calibration_args)
    calibration = atv.build_protocol_calibration(calibration_args)
    verification = atv.verify_full_multimodal_forward(
        model,
        processor,
        calibration.verification_records[0],
        device,
        4096,
        False,
        int(metadata.get("min_image_pixels", 65_536)),
        int(metadata.get("max_image_pixels", 1_048_576)),
    )
    validation = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "protocol": args.protocol,
        "preset": args.preset,
        "partial_run": bool(metadata.get("partial_run")),
        "reload_zero_report": actual_zero_report,
        "non_target_tensor_validation": non_target_validation,
        "reload_multimodal_verification": verification,
        "checkpoint_bytes": sum(path.stat().st_size for path in checkpoint.rglob("*") if path.is_file()),
        "validated": True,
    }
    validation_path = run_dir / "checkpoint_validation.json"
    validation_path.write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run_dir / ".checkpoint_validated").write_text(
        json.dumps({"validation": str(validation_path)}) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(validation, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
