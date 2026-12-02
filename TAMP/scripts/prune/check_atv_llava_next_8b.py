#!/usr/bin/env python3
"""Preflight checks for ATV-Pruning on LLaVA-NeXT 8B in the TAMP env."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import Version


REQUIRED_PACKAGES = {
    "torch": SpecifierSet(">=2.2,<2.3"),
    "torchvision": SpecifierSet(">=0.17,<0.18"),
    "transformers": SpecifierSet(">=4.42,<4.43"),
    "accelerate": SpecifierSet(">=0.26,<1"),
    "flash-attn": SpecifierSet(">=2.5,<2.6"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path("/private/workspace/hycui/project/Tamp"),
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            "/private/workspace/hycui/model/llama3-llava-next-8b"
        ),
    )
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--task-split-path", type=Path)
    parser.add_argument("--task-name")
    parser.add_argument("--image-folder", type=Path)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--skip-cuda", action="store_true")
    return parser.parse_args()


def check_versions() -> dict[str, str]:
    installed: dict[str, str] = {}
    for package, requirement in REQUIRED_PACKAGES.items():
        try:
            installed_version = version(package)
        except PackageNotFoundError as exc:
            raise SystemExit(f"Required package is missing: {package}") from exc
        if Version(installed_version) not in requirement:
            raise SystemExit(
                f"{package}=={installed_version} is incompatible; "
                f"required {requirement}"
            )
        installed[package] = installed_version
    return installed


def check_model(model_path: Path) -> dict[str, Any]:
    model_path = model_path.resolve()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"Model config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    architectures = config.get("architectures", [])
    if config.get("model_type") != "llava":
        raise SystemExit(
            f"Expected model_type='llava', got {config.get('model_type')!r}"
        )
    if "LlavaLlamaForCausalLM" not in architectures:
        raise SystemExit(
            "Expected LlavaLlamaForCausalLM in model architectures, "
            f"got {architectures}"
        )

    weight_files = sorted(model_path.glob("*.safetensors"))
    weight_files.extend(sorted(model_path.glob("*.bin")))
    if not weight_files:
        raise SystemExit(f"No model weights found under: {model_path}")

    return {
        "path": str(model_path),
        "model_type": config["model_type"],
        "architectures": architectures,
        "weight_files": len(weight_files),
        "vision_tower": config.get("mm_vision_tower"),
    }


def check_calibration(args: argparse.Namespace) -> dict[str, Any] | None:
    values = (
        args.data_path,
        args.task_split_path,
        args.task_name,
        args.image_folder,
    )
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise SystemExit(
            "Calibration validation requires --data-path, "
            "--task-split-path, --task-name, and --image-folder together"
        )

    data_path = args.data_path.resolve()
    split_path = args.task_split_path.resolve()
    image_folder = args.image_folder.resolve()
    if not data_path.is_file():
        raise SystemExit(f"Calibration data not found: {data_path}")
    if not split_path.is_file():
        raise SystemExit(f"Calibration task split not found: {split_path}")
    if not image_folder.is_dir():
        raise SystemExit(f"Calibration image folder not found: {image_folder}")

    with data_path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    with split_path.open("r", encoding="utf-8") as handle:
        task_split = json.load(handle)
    if args.task_name not in task_split:
        raise SystemExit(
            f"Calibration task {args.task_name!r} is absent from {split_path}"
        )

    start, end = task_split[args.task_name]
    if not (0 <= start < end <= len(records)):
        raise SystemExit(
            f"Invalid task range [{start}, {end}) for {len(records)} records"
        )
    if end - start < args.nsamples:
        raise SystemExit(
            f"Task {args.task_name!r} has {end - start} samples, "
            f"but --nsamples={args.nsamples}"
        )

    missing_images = []
    for record in records[start:end]:
        image = record.get("image")
        if not isinstance(image, str) or not image:
            missing_images.append("<missing image field>")
            continue
        image_path = Path(image)
        if not image_path.is_absolute():
            image_path = image_folder / image_path
        if not image_path.is_file():
            missing_images.append(str(image_path))
        if len(missing_images) >= 5:
            break
    if missing_images:
        raise SystemExit(
            "Calibration images are missing, first failures: "
            + ", ".join(missing_images)
        )

    return {
        "data_path": str(data_path),
        "task_split_path": str(split_path),
        "task": args.task_name,
        "range": [start, end],
        "available_samples": end - start,
        "requested_samples": args.nsamples,
        "image_folder": str(image_folder),
    }


def check_atv_runtime(skip_cuda: bool) -> dict[str, Any]:
    import torch

    from llava.pruners.wanda_pruner import (
        LLaVALayerATVPruner,
        WrappedATV,
        compute_atv_visual_token_selection,
    )

    del LLaVALayerATVPruner
    layer_input = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]
    )
    layer_output = torch.tensor(
        [[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]
    )
    image_mask = torch.tensor([[False, True, True, False]])

    selected, statistics = compute_atv_visual_token_selection(
        [layer_input], [layer_output], [image_mask], alpha=0.5
    )
    if selected[0].tolist() != [0]:
        raise SystemExit(
            f"ATV synthetic selection failed: {selected[0].tolist()}"
        )

    linear = torch.nn.Linear(2, 2, bias=False)
    wrapper = WrappedATV(linear, layer_name="synthetic")
    wrapper.add_batch(
        layer_input,
        layer_output,
        image_mask=image_mask,
        selected_idxs=selected[0],
    )
    expected_tokens = torch.cat(
        (layer_input[0][~image_mask[0]], layer_input[0][image_mask[0]][[0]]),
        dim=0,
    )
    expected_scaler = expected_tokens.float().pow(2).sum(dim=0)
    if not torch.allclose(wrapper.scaler_row.cpu(), expected_scaler):
        raise SystemExit(
            "ATV synthetic activation statistic failed: "
            f"actual={wrapper.scaler_row.tolist()}, "
            f"expected={expected_scaler.tolist()}"
        )

    cuda: dict[str, Any] = {"checked": not skip_cuda}
    if not skip_cuda:
        if not torch.cuda.is_available():
            raise SystemExit("PyTorch cannot access CUDA")
        cuda.update(
            {
                "torch_cuda": torch.version.cuda,
                "device_count": torch.cuda.device_count(),
                "devices": [
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "capability": list(
                            torch.cuda.get_device_capability(index)
                        ),
                    }
                    for index in range(torch.cuda.device_count())
                ],
            }
        )

    return {
        "synthetic_selection": selected[0].tolist(),
        "synthetic_statistics": statistics,
        "cuda": cuda,
    }


def main() -> None:
    args = parse_args()
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(
            f"ATV/TAMP requires Python 3.10, got {sys.version.split()[0]}"
        )
    if args.nsamples <= 0:
        raise SystemExit("--nsamples must be positive")

    project_dir = args.project_dir.resolve()
    if not (project_dir / "llava" / "evaluate.py").is_file():
        raise SystemExit(f"TAMP checkout is incomplete: {project_dir}")
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    os.chdir(project_dir)

    summary = {
        "python": sys.version.split()[0],
        "packages": check_versions(),
        "model": check_model(args.model_path),
        "calibration": check_calibration(args),
        "runtime": check_atv_runtime(args.skip_cuda),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("ATV LLaVA-NeXT 8B preflight: READY")


if __name__ == "__main__":
    main()
