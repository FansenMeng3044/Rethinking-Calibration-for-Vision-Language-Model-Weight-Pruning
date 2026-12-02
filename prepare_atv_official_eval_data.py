#!/usr/bin/env python3
"""Prepare and validate the exact public datasets used by ATV's Qwen eval.sh.

The ATV lmms-eval v0.4 task YAML files are the source of truth.  Some of those
YAML files pass ``token: True`` even though the corresponding Hub repositories
are public.  When no Hugging Face token is configured, current
huggingface_hub releases reject that flag before making an anonymous request.
This helper changes only that transport flag to ``False``; task definitions,
splits, prompts, generation settings, post-processing, and metrics remain
loaded directly from the pinned ATV evaluator source tree.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ATV_TASKS = (
    "ok_vqa_val2014",
    "vizwiz_vqa_val",
    "textvqa_val",
    "gqa",
    "pope",
    "scienceqa_img",
    "mmbench_en_dev",
    "mme",
    "mmmu_val",
)

EXPECTED_LMMS_EVAL_COMMIT = "b7b4b1d9163c7e6cbc131cc11eca2695a018a032"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
    ).strip()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return repr(value)


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def flatten_visuals(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(flatten_visuals(item))
        return flattened
    return [value]


def visual_description(value: Any) -> dict[str, Any]:
    from PIL import Image

    if isinstance(value, Image.Image):
        value.load()
        return {
            "type": "PIL.Image",
            "mode": value.mode,
            "size": list(value.size),
        }
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        return {
            "type": "path",
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else None,
        }
    return {"type": type(value).__name__, "repr": repr(value)[:200]}


def select_eval_split(task: Any) -> str:
    config = task.config
    for attr in ("test_split", "validation_split"):
        split = getattr(config, attr, None)
        if split is not None and split in task.dataset:
            return split
    available = list(task.dataset.keys())
    raise RuntimeError(
        f"Could not identify the configured evaluation split; available={available}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmms-eval-repo", required=True, type=Path)
    parser.add_argument("--atv-repo", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--tasks", nargs="*", default=list(ATV_TASKS))
    parser.add_argument(
        "--allow-unpinned-evaluator",
        action="store_true",
        help="Allow a source commit other than ATV's pinned v0.4 checkout.",
    )
    args = parser.parse_args()

    repo = args.lmms_eval_repo.resolve()
    atv_repo = args.atv_repo.resolve()
    source_commit = git(repo, "rev-parse", "HEAD")
    if (
        source_commit != EXPECTED_LMMS_EVAL_COMMIT
        and not args.allow_unpinned_evaluator
    ):
        raise RuntimeError(
            f"Expected lmms-eval commit {EXPECTED_LMMS_EVAL_COMMIT}, "
            f"found {source_commit}"
        )

    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import datasets

    original_load_dataset = datasets.load_dataset
    anonymous_overrides: list[dict[str, Any]] = []

    def load_dataset_public_compatible(*load_args: Any, **load_kwargs: Any) -> Any:
        if load_kwargs.get("token") is True:
            anonymous_overrides.append(
                {
                    "path": load_kwargs.get(
                        "path", load_args[0] if load_args else None
                    ),
                    "name": load_kwargs.get("name"),
                    "at": utc_now(),
                }
            )
            load_kwargs["token"] = False
        return original_load_dataset(*load_args, **load_kwargs)

    datasets.load_dataset = load_dataset_public_compatible

    from lmms_eval.tasks import TaskManager

    official_eval = git(atv_repo, "show", "HEAD:qwen/eval.sh")
    expected_task_csv = ",".join(ATV_TASKS)
    if expected_task_csv not in official_eval:
        raise RuntimeError(
            "ATV qwen/eval.sh no longer contains the expected official task list"
        )

    manifest: dict[str, Any] = {
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "atv_repo": str(atv_repo),
        "atv_commit": git(atv_repo, "rev-parse", "HEAD"),
        "atv_eval_script_blob": git(atv_repo, "rev-parse", "HEAD:qwen/eval.sh"),
        "lmms_eval_repo": str(repo),
        "lmms_eval_commit": source_commit,
        "lmms_eval_describe": git(repo, "describe", "--tags", "--always"),
        "python": sys.executable,
        "datasets_version": datasets.__version__,
        "cache_environment": {
            name: os.environ.get(name)
            for name in (
                "HF_HOME",
                "HF_DATASETS_CACHE",
                "HUGGINGFACE_HUB_CACHE",
                "HF_HUB_CACHE",
            )
        },
        "official_tasks": list(ATV_TASKS),
        "requested_tasks": list(args.tasks),
        "transport_compatibility": {
            "reason": (
                "The server has no Hugging Face token. Public repositories are "
                "downloaded anonymously when an official YAML passes token=True."
            ),
            "semantic_task_fields_changed": False,
            "anonymous_overrides": anonymous_overrides,
        },
        "tasks": {},
    }
    save_manifest(args.manifest, manifest)

    manager = TaskManager(model_name="qwen2_vl")
    for task_name in args.tasks:
        task_record: dict[str, Any] = {
            "status": "loading",
            "started_at": utc_now(),
        }
        manifest["tasks"][task_name] = task_record
        save_manifest(args.manifest, manifest)
        print(f"[{utc_now()}] loading official task {task_name}", flush=True)
        task = None
        loaded = None
        try:
            index = manager.task_index[task_name]
            yaml_path = Path(index["yaml_path"]).resolve()
            yaml_blob = subprocess.check_output(
                ["git", "-C", str(repo), "hash-object", str(yaml_path)],
                text=True,
            ).strip()

            loaded = manager.load_task_or_group(
                [task_name],
                task_type="simple",
            )
            task = loaded[task_name]
            split = select_eval_split(task)
            split_dataset = task.dataset[split]
            row_count = len(split_dataset)
            if row_count <= 0:
                raise RuntimeError(f"{task_name}/{split} is empty")

            probes: dict[str, Any] = {}
            for label, index_value in (("first", 0), ("last", row_count - 1)):
                document = split_dataset[index_value]
                visuals = flatten_visuals(task.doc_to_visual(document))
                if not visuals:
                    raise RuntimeError(
                        f"{task_name}/{split}[{index_value}] has no visual"
                    )
                probes[label] = {
                    "index": index_value,
                    "visuals": [visual_description(v) for v in visuals],
                    "prompt_preview": str(task.doc_to_text(document))[:500],
                }

            config = task.config.to_dict()
            task_record.update(
                {
                    "status": "ready",
                    "completed_at": utc_now(),
                    "yaml_path": str(yaml_path),
                    "yaml_git_blob": yaml_blob,
                    "dataset_path": task.DATASET_PATH,
                    "dataset_name": task.DATASET_NAME,
                    "evaluation_split": split,
                    "available_splits": {
                        name: len(value) for name, value in task.dataset.items()
                    },
                    "row_count": row_count,
                    "fingerprint": getattr(split_dataset, "_fingerprint", None),
                    "features": {
                        key: repr(value)
                        for key, value in split_dataset.features.items()
                    },
                    "cache_files": [
                        json_safe(item)
                        for item in getattr(split_dataset, "cache_files", [])
                    ],
                    "task_config": json_safe(config),
                    "probes": probes,
                }
            )
            print(
                f"[{utc_now()}] ready {task_name}: "
                f"split={split} rows={row_count}",
                flush=True,
            )
        except Exception as exc:
            task_record.update(
                {
                    "status": "failed",
                    "completed_at": utc_now(),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )
            manifest["status"] = "failed"
            manifest["completed_at"] = utc_now()
            save_manifest(args.manifest, manifest)
            raise
        finally:
            save_manifest(args.manifest, manifest)
            del task
            del loaded
            gc.collect()

    manifest["status"] = "ready"
    manifest["completed_at"] = utc_now()
    save_manifest(args.manifest, manifest)
    print(f"[{utc_now()}] all official ATV tasks are ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
