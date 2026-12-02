#!/usr/bin/env python3
"""Load all 128 official ShareGPT4V rows through Qwen's ATV data loader."""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor

from qwen.data_loader import create_qwen2vl_dataloader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--task-split-path", required=True)
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_path)
    np.random.seed(21)
    data_args = Namespace(
        data_path=args.data_path,
        task_split_path=args.task_split_path,
        task_name="sharegpt4v",
        image_folder=args.image_folder,
        seed=21,
        nsamples=128,
        sample_select="random",
        calibration_modality="multimodal",
    )
    loader = create_qwen2vl_dataloader(
        processor, data_args=data_args, num_workers=0
    )
    image_token_id = processor.tokenizer.convert_tokens_to_ids(
        "<|image_pad|>"
    )
    if not isinstance(image_token_id, int) or image_token_id < 0:
        raise ValueError("Could not resolve Qwen image token ID")

    sequence_lengths = []
    visual_token_counts = []
    for sample_index, batch in enumerate(loader):
        input_ids = batch.get("input_ids")
        pixel_values = batch.get("pixel_values")
        attention_mask = batch.get("attention_mask")
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError(f"Sample {sample_index} has no input_ids tensor")
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.numel() == 0:
            raise TypeError(
                f"Sample {sample_index} has no non-empty pixel_values tensor"
            )
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.shape != input_ids.shape
            or not attention_mask.bool().all()
        ):
            raise ValueError(
                f"Sample {sample_index} has an invalid attention mask"
            )
        visual_tokens = int((input_ids == image_token_id).sum().item())
        if visual_tokens <= 0:
            raise ValueError(
                f"Sample {sample_index} contains no Qwen image tokens"
            )
        sequence_lengths.append(int(input_ids.numel()))
        visual_token_counts.append(visual_tokens)

    if len(sequence_lengths) != 128:
        raise RuntimeError(
            f"Loaded {len(sequence_lengths)} calibration rows; expected 128"
        )
    sampled_indices = [
        int(index) for index in loader.dataset.sampled_indices
    ]
    summary = {
        "status": "ready",
        "task": "sharegpt4v",
        "seed": 21,
        "nsamples": 128,
        "sampled_indices": sampled_indices,
        "sequence_length_min": min(sequence_lengths),
        "sequence_length_max": max(sequence_lengths),
        "visual_tokens_min": min(visual_token_counts),
        "visual_tokens_max": max(visual_token_counts),
        "all_attention_positions_valid": True,
        "all_images_processed": True,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.summary_out.with_name(
        f"{args.summary_out.name}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(args.summary_out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Official ShareGPT4V Qwen data-loader smoke: READY")


if __name__ == "__main__":
    main()
