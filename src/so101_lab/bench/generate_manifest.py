"""Generate and physically verify the frozen SO-101 5-task LIBERO-style manifest.

Every single train (30/task) and eval (5/task) instance is simulated with the
MuJoCo IK expert to guarantee 100% physical solvability before being frozen into
`configs/benchmarks/so101_libero5.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import warnings

import numpy as np

from so101_lab.bench.tasks import (
    BENCHMARK_TASKS,
    OOD_EVAL_TASKS,
    OOD_TASK_ORDER,
    TASK_ORDER,
    TaskInstance,
    run_task_expert,
    sample_task_instance,
)


def generate_split(
    task_name: str,
    split: str,
    count: int,
    seed: int,
) -> list[TaskInstance]:
    rng = np.random.default_rng(seed)
    instances: list[TaskInstance] = []
    attempts = 0
    max_attempts = count * 5
    while len(instances) < count and attempts < max_attempts:
        attempts += 1
        inst = sample_task_instance(task_name, split, len(instances), rng)
        ok, _ = run_task_expert(inst, render_frames=False)
        if ok:
            instances.append(inst)
    if len(instances) < count:
        raise RuntimeError(
            f"Only found {len(instances)}/{count} solvable {split} instances for {task_name}"
        )
    print(
        f"  [{task_name}] {split:5s}: {len(instances)}/{count} verified "
        f"(attempts={attempts}, pass_rate={100.0 * count / attempts:.1f}%)"
    )
    return instances


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate frozen 5-task SO-101 benchmark manifest."
    )
    parser.add_argument("--n-train", type=int, default=30)
    parser.add_argument("--n-eval", type=int, default=5)
    parser.add_argument("--train-seed", type=int, default=2026)
    parser.add_argument("--eval-seed", type=int, default=9026)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_libero5.json"),
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)

    manifest = {
        "benchmark_name": "so101_libero5",
        "version": "1.1",
        "n_tasks": len(TASK_ORDER),
        "n_train_per_task": args.n_train,
        "n_eval_per_task": args.n_eval,
        "n_ood_eval_tasks": len(OOD_TASK_ORDER),
        "total_train_instances": len(TASK_ORDER) * args.n_train,
        "total_eval_instances": len(TASK_ORDER) * args.n_eval,
        "total_ood_eval_instances": len(OOD_TASK_ORDER) * args.n_eval,
        "tasks": {},
        "ood_eval_tasks": {},
    }

    for i, task_name in enumerate(TASK_ORDER):
        spec = BENCHMARK_TASKS[task_name]
        train_insts = generate_split(
            task_name, "train", args.n_train, seed=args.train_seed + i * 100
        )
        eval_insts = generate_split(
            task_name, "eval", args.n_eval, seed=args.eval_seed + i * 100
        )
        manifest["tasks"][task_name] = {
            "instruction": spec.instruction,
            "description": spec.description,
            "target_object": spec.target_object,
            "train": [x.to_dict() for x in train_insts],
            "eval": [x.to_dict() for x in eval_insts],
        }

    for i, task_name in enumerate(OOD_TASK_ORDER):
        spec = OOD_EVAL_TASKS[task_name]
        ood_insts = generate_split(
            task_name, "ood_eval", args.n_eval, seed=args.eval_seed + 1000 + i * 100
        )
        manifest["ood_eval_tasks"][task_name] = {
            "instruction": spec.instruction,
            "description": spec.description,
            "target_object": spec.target_object,
            "eval": [x.to_dict() for x in ood_insts],
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nFrozen benchmark manifest written to {args.output} "
        f"({manifest['n_tasks']} tasks: {manifest['total_train_instances']} train + "
        f"{manifest['total_eval_instances']} eval, plus "
        f"{manifest['n_ood_eval_tasks']} OOD unseen-color tasks: "
        f"{manifest['total_ood_eval_instances']} eval — 100% physics-verified)."
    )


if __name__ == "__main__":
    main()
