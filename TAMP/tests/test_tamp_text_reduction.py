#!/usr/bin/env python3
"""Focused regression tests for the LLaVA Text-TAMP reduction."""

import math
import unittest

import torch
import torch.nn as nn

from llava.pruners.layer_single_base_pruner import (
    LayerSparsity,
    cos_pairwise_density,
    das_diversity_score,
)
from llava.pruners.wanda_pruner import AdaptiveMultimodalInputActivation


class TinyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [nn.Linear(4, 4, bias=False) for _ in range(3)]
        )


class TextTampReductionTest(unittest.TestCase):
    def test_text_das_is_exact_language_term(self):
        embeddings = torch.tensor([[1.0, 0.0], [0.8, 0.6]])
        image_mask = torch.zeros(2, dtype=torch.bool)
        visual, language, cross, defined = cos_pairwise_density(
            embeddings, image_mask
        )
        self.assertEqual(defined, ("l",))
        self.assertEqual(visual, 0.0)
        self.assertEqual(cross, 0.0)
        self.assertAlmostEqual(language, 0.8, places=6)
        self.assertAlmostEqual(
            das_diversity_score(visual, language, cross, defined),
            3.0 * (1.0 - 0.8),
            places=6,
        )

    def test_text_das_excludes_padding(self):
        embeddings = torch.tensor(
            [[1.0, 0.0], [0.8, 0.6], [-1.0, 0.0]]
        )
        image_mask = torch.zeros(3, dtype=torch.bool)
        attention_mask = torch.tensor([True, True, False])
        _, language, _, defined = cos_pairwise_density(
            embeddings,
            image_mask,
            attention_mask=attention_mask,
        )
        self.assertEqual(defined, ("l",))
        self.assertAlmostEqual(language, 0.8, places=6)

    def test_multimodal_das_still_defines_all_three_terms(self):
        embeddings = torch.tensor(
            [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8]]
        )
        image_mask = torch.tensor([True, True, False, False])
        _, _, _, defined = cos_pairwise_density(embeddings, image_mask)
        self.assertEqual(defined, ("v", "l", "vl"))

    def test_text_amia_produces_finite_activation_statistics(self):
        layer = nn.Linear(2, 2, bias=False)
        wrapper = AdaptiveMultimodalInputActivation(layer)
        activations = torch.tensor(
            [[[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]]
        )
        outputs = activations.clone()
        image_mask = torch.zeros((1, 3), dtype=torch.bool)
        attention_score = torch.tensor([0.6, 0.3, 0.1])
        wrapper.add_batch(
            activations,
            outputs,
            image_mask=image_mask,
            score=attention_score,
        )
        self.assertGreater(wrapper.nsamples, 0)
        self.assertTrue(torch.isfinite(wrapper.scaler_row).all())

    def test_text_amia_padding_does_not_change_activation_statistics(self):
        layer = nn.Linear(2, 2, bias=False)
        valid = torch.tensor(
            [[[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]]]
        )
        padded = torch.cat(
            [valid, torch.tensor([[[1000.0, -1000.0]]])], dim=1
        )

        reference = AdaptiveMultimodalInputActivation(layer)
        reference.add_batch(
            valid,
            valid.clone(),
            image_mask=torch.zeros((1, 3), dtype=torch.bool),
            score=torch.tensor([0.6, 0.3, 0.1]),
            attention_mask=torch.ones((1, 3), dtype=torch.bool),
        )

        with_padding = AdaptiveMultimodalInputActivation(layer)
        with_padding.add_batch(
            padded,
            padded.clone(),
            image_mask=torch.zeros((1, 4), dtype=torch.bool),
            score=torch.tensor([0.6, 0.3, 0.1, 999.0]),
            attention_mask=torch.tensor([[True, True, True, False]]),
        )
        self.assertEqual(reference.nsamples, with_padding.nsamples)
        self.assertTrue(
            torch.allclose(reference.scaler_row, with_padding.scaler_row)
        )

    def test_das_rounding_preserves_exact_global_budget(self):
        model = TinyLanguageModel()
        names = [name for name, _ in model.named_parameters()]
        mapping = {name: name for name in names}
        allocator = LayerSparsity(
            model=model,
            data_loader=None,
            loss_func=None,
            num_samples=1,
            original_sparsity=0.5,
            max_sparsity_per_layer=0.6,
            score_method="density_sum",
            layer_to_group_mapping=mapping,
        )
        allocator.importance_measure = {
            name: torch.tensor([score])
            for name, score in zip(names, (3.0, 2.0, 1.0))
        }
        sparsity = allocator.return_sparsity()
        total = sum(parameter.numel() for parameter in model.parameters())
        kept = sum(
            (1.0 - sparsity[name]) * parameter.numel()
            for name, parameter in model.named_parameters()
        )
        self.assertTrue(math.isclose(kept, total * 0.5, abs_tol=1e-6))
        self.assertTrue(all(value <= 0.6 for value in sparsity.values()))


if __name__ == "__main__":
    unittest.main()
