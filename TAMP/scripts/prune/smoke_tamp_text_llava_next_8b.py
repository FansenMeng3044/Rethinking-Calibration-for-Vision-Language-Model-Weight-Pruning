#!/usr/bin/env python3
"""One-sample real-model smoke test for the LLaVA Text-TAMP path."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch

from llava import conversation as conversation_lib
from llava.mm_utils import get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.pruners.data_loader import create_data_loader
from llava.pruners.layer_single_base_pruner import (
    prepare_calibration_input_encoder as prepare_das_input,
)
from llava.pruners.wanda_pruner import LLaMALayerWandaPruner
from llava.utils import disable_torch_init


class ForwardAdapter:
    @staticmethod
    def forward_to_cache(model, batch):
        return model(**batch)


def assert_text_capture(name, captured, masks, attention_masks) -> None:
    if (
        len(captured) != 1
        or len(masks) != 1
        or len(attention_masks) != 1
    ):
        raise RuntimeError(
            f"{name} expected one captured sample, got "
            f"{len(captured)} hidden states, {len(masks)} modality masks, "
            f"and {len(attention_masks)} attention masks."
        )
    hidden_shape = tuple(captured[0].shape[:2])
    mask_shape = tuple(masks[0].shape)
    if hidden_shape != mask_shape:
        raise RuntimeError(
            f"{name} mask/hidden mismatch: {mask_shape} vs {hidden_shape}."
        )
    if masks[0].any():
        raise RuntimeError(f"{name} incorrectly marked text tokens as visual.")
    if tuple(attention_masks[0].shape) != hidden_shape:
        raise RuntimeError(
            f"{name} attention/hidden mismatch: "
            f"{tuple(attention_masks[0].shape)} vs {hidden_shape}."
        )
    if not attention_masks[0].bool().all():
        raise RuntimeError(
            f"{name} one-sample loader unexpectedly produced padding."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--task-split-path", required=True)
    parser.add_argument("--task-name", default="okvqa")
    args = parser.parse_args()

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path, None, model_name
    )
    model.eval()
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        "llava_llama_3"
    ]

    data_args = SimpleNamespace(
        data_path=args.data_path,
        task_split_path=args.task_split_path,
        task_name=args.task_name,
        calibration_modality="text",
        nsamples=1,
        sample_select="random",
        is_multimodal=False,
        image_folder="",
        image_grid_pinpoints=model.config.image_grid_pinpoints,
        image_aspect_ratio=model.config.image_aspect_ratio,
        mm_use_im_start_end=model.config.mm_use_im_start_end,
    )
    loader = create_data_loader(
        tokenizer, image_processor, data_args, num_workers=0
    )
    batch = next(iter(loader))
    if "images" in batch or "image_sizes" in batch or "modalities" in batch:
        raise RuntimeError("Pure-text dataloader unexpectedly emitted image inputs.")

    vision_calls = 0

    def count_vision_calls(_module, _inputs):
        nonlocal vision_calls
        vision_calls += 1

    vision_hook = model.get_vision_tower().register_forward_pre_hook(
        count_vision_calls
    )
    try:
        das_inps, _, _, das_masks, das_attention_masks = prepare_das_input(
            model, loader, "model", 1, "model.layers"
        )
        assert_text_capture(
            "Text-DAS", das_inps, das_masks, das_attention_masks
        )

        amia_inps, _, _, amia_masks, amia_attention_masks = (
            LLaMALayerWandaPruner.prepare_calibration_input_encoder(
                ForwardAdapter(),
                model,
                loader,
                "model",
                1,
                "model.layers",
            )
        )
        assert_text_capture(
            "Text-AMIA", amia_inps, amia_masks, amia_attention_masks
        )
    finally:
        vision_hook.remove()

    if vision_calls != 0:
        raise RuntimeError(
            f"Vision tower ran {vision_calls} time(s) during text-only capture."
        )
    print(
        "Text-TAMP real-model smoke test OK: no image batch fields, "
        "vision tower calls=0, AMIA/DAS masks are all-language and aligned."
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    main()
