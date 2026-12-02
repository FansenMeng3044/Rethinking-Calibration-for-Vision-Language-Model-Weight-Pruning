# Rethinking Calibration for Vision–Language Model Weight Pruning

Source code for calibration-source selection and joint versus factorized
calibration. This repository contains pruning, calibration, evaluation, dataset
partitioning, and validation code. It does **not** contain experimental results,
predictions, checkpoints, model weights, or datasets.

## Code layout

| Directory | Purpose |
| --- | --- |
| `ECoFLaP/LAVIS/` | BLIP-2 pruning and evaluation implementation |
| `LAVIS_backup/` | Second maintained BLIP-2 implementation used by the paired launchers; the name is retained for compatibility |
| `TAMP/` | LLaVA calibration/pruning, native evaluation, and local lmms tasks |
| `ATV-Pruning/` | Qwen2-VL calibration/pruning and associated utilities |
| `cosmos_wanda/`, `cosmos_sparsegpt/`, `cosmos_atv/`, `cosmos_tamp/` | Cosmos pruning methods, evaluation adapters, and artifact validators |
| `qwen3vl_migration_20261027/` | Qwen3-VL adapter, calibration, pruning, evaluation, and acceptance checks |
| `calibration_protocol/` | Shared exclusion guards, grouped partition builder, full MathVista evaluation, and CPU regression tests |

Root shell scripts retain the existing experiment entry points. They are
templates for the original research environment, not a portable one-command
installer. Check paths and environment variables before executing them.
Server authentication, remote deployment, monitoring records, and operational
cleanup scripts are intentionally omitted.

## Current calibration and evaluation protocol

- QA reference answers enter the calibration forward pass and contribute to
  the collected activations. Evaluation reference answers are reserved for
  identity checks and scoring, not generation prompts.
- MMBench **dev** and the complete MathVista **testmini** are each split into
  fixed, grouped 20% calibration-candidate and 80% evaluation partitions. The
  calibration draw contains 128 examples from the candidate partition. Because
  related examples are grouped, row proportions need not be exactly 20/80.
- Evaluation excludes the entire candidate partition, not merely the selected
  128 examples. Cross-set checks also exclude matching original IDs, images,
  and complete question–answer pairs. Equal question text alone does not exclude
  a different-image example. Exact checks do not establish the absence of all
  semantic or perceptual near-duplicates.
- Exclusion manifests bind actual calibration inputs and checkpoints. Missing,
  changed, or incompatible manifests fail closed; use new output directories
  rather than reusing previous predictions.
- MathVista evaluation includes both multiple-choice and free-form questions.
  Its current scorer is `mathvista_full_offline_typed_exact_match_v1`, **not**
  official GPT-assisted answer extraction. Parsing failures count as incorrect
  and remain in the denominator. Legacy entry-point names containing `540` or
  `mc` are compatibility names, not a request to evaluate only that subset.

This is the updated implementation. It must not be interpreted as a claim that
historical paper scores were recomputed under this newer partition/scoring
protocol. No historical scores or frozen run artifacts are distributed here.

## Environment and local assets

Use separate environments for the model families; their dependency versions
differ. Inspect the relevant `pyproject.toml`, `requirements.txt`, and launcher
before installation. In particular, `TAMP/requirements.txt` is an inherited
environment inventory containing site-specific packages and is not a universal
installation command. Model execution requires compatible CUDA/PyTorch,
Transformers, model files, and separately obtained benchmark data.

The evaluated dataset manifests and their payloads are deliberately not
uploaded. Set `CALIBRATION_PARTITION_MANIFEST` to the approved partition manifest
and `CALIBRATION_EXCLUSION_MANIFEST` to the checkpoint-bound exclusion manifest.
`full_eval_policy.py` pins an approved manifest SHA and checks source-file hashes.
The builder in `calibration_protocol/build_data.py` documents the expected local
data layout and can generate partitions from local inputs. A newly generated
manifest can have a different digest, especially at different filesystem paths;
it needs explicit protocol review and a consistent policy update across model
roots, not bypassing the checks.

Qwen3 uses the unchanged numerical kernel in
`ATV-Pruning/qwen/activation_aware_pruner.py`, verified by `science.py`. Its
on-host runner expects the original `project/ATV-Pruning/` layout and local
readiness/activation records. Those run-specific records are not included.

## CPU regression tests

The isolated shared-protocol tests need Python and Pillow, not model weights:

```bash
python -m pip install Pillow
cd calibration_protocol
python run_cpu_tests.py
```

These tests exercise synthetic inputs, exclusion and fixed-partition contracts,
prompt/reference separation, full-task routing, and typed scoring. They do not
constitute a GPU evaluation or an accuracy result. Dataset construction also
requires PyArrow; model-specific tests have additional dependencies.

## Attribution

This repository includes modified third-party implementations. See
`THIRD_PARTY_NOTICES.md` and the licenses retained in the respective directories.
