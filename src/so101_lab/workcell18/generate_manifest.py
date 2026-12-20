"""Generate a frozen, expert-verified benchmark manifest for SO101-Workcell-18.

Every sampled train / eval / ood_eval instance is pre-verified with the MuJoCo
scripted expert (physics-only, fast) so 100% of manifest instances are guaranteed
kinematically and physically solvable before dataset collection or pi0 evaluation.

Usage:
  PYTHONPATH=src:. .venv/bin/python -m so101_lab.workcell18.generate_manifest \
      --out configs/benchmarks/so101_workcell18.json \
      --train-tier13 30 --train-tier45 50 --eval-per-task 5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import time
import warnings

from so101_lab.workcell18.expert import run_workcell_expert
from so101_lab.workcell18.tasks import (
    ALL_TASKS,
    OOD_TASK_ORDER,
    TASK_ORDER,
    sample_task_instance,
)


def _sample_verified_split(
    task_id: str,
    split: str,
    count: int,
    base_seed: int,
    *,
    use_paraphrase: bool = False,
    verify: bool = True,
) -> tuple[list[dict], int]:
    """Samples `count` instances, retrying if expert verification fails."""
    accepted: list[dict] = []
    attempts = 0
    cursor = 0
    max_attempts = max(count * 5, count + 20)

    while len(accepted) < count and attempts < max_attempts:
        seed = base_seed + cursor
        cursor += 1
        attempts += 1
        inst = sample_task_instance(
            task_id,
            split=split,
            instance_id=len(accepted),
            seed=seed,
            use_paraphrase=use_paraphrase,
        )
        if verify:
            ok, _frac, _frames = run_workcell_expert(inst, render_frames=False)
            if not ok:
                continue
        accepted.append(inst.to_dict())

    if len(accepted) < count:
        raise RuntimeError(
            f"Could only verify {len(accepted)}/{count} instances for {task_id} ({split}) "
            f"after {attempts} attempts."
        )
    return accepted, attempts


def _build_id_task_entry(args_tuple: tuple) -> tuple[str, dict, int, int]:
    tid, n_train, eval_n, train_seed, eval_seed, use_paraphrase, verify = args_tuple
    warnings.filterwarnings("ignore", category=UserWarning)
    spec = ALL_TASKS[tid]
    train_list, tr_att = _sample_verified_split(
        tid, "train", n_train, train_seed, use_paraphrase=use_paraphrase, verify=verify
    )
    eval_list, ev_att = _sample_verified_split(
        tid, "eval", eval_n, eval_seed, use_paraphrase=False, verify=verify
    )
    entry = {
        "tier": spec.tier,
        "skill": spec.skill,
        "instruction": spec.instruction,
        "max_steps": spec.max_steps,
        "num_subgoals": spec.num_subgoals,
        "train": train_list,
        "eval": eval_list,
    }
    return tid, entry, tr_att, ev_att


def _build_ood_task_entry(args_tuple: tuple) -> tuple[str, dict, int]:
    tid, ood_n, ood_seed, verify = args_tuple
    warnings.filterwarnings("ignore", category=UserWarning)
    spec = ALL_TASKS[tid]
    eval_list, ev_att = _sample_verified_split(
        tid, "ood_eval", ood_n, ood_seed, use_paraphrase=False, verify=verify
    )
    entry = {
        "tier": 0,
        "skill": spec.skill,
        "ood_axis": spec.ood_axis,
        "instruction": spec.instruction,
        "max_steps": spec.max_steps,
        "num_subgoals": spec.num_subgoals,
        "eval": eval_list,
    }
    return tid, entry, ev_att


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate frozen, expert-verified SO101-Workcell-18 manifest."
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("configs/benchmarks/so101_workcell18.json"),
    )
    parser.add_argument("--train-tier13", type=int, default=30, help="Train eps per Tier 1-3 task.")
    parser.add_argument("--train-tier45", type=int, default=50, help="Train eps per Tier 4-5 task.")
    parser.add_argument("--eval-per-task", type=int, default=5, help="ID eval eps per task.")
    parser.add_argument("--ood-per-task", type=int, default=5, help="OOD eval eps per task.")
    parser.add_argument("--train-seed", type=int, default=20261220)
    parser.add_argument("--eval-seed", type=int, default=20261221)
    parser.add_argument("--ood-seed", type=int, default=20261222)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--no-paraphrase", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    t0 = time.time()
    verify = not args.skip_verify
    tasks_out: dict[str, dict] = {}
    ood_out: dict[str, dict] = {}

    id_jobs = [
        (
            tid,
            args.train_tier13 if ALL_TASKS[tid].tier <= 3 else args.train_tier45,
            args.eval_per_task,
            args.train_seed + idx_t * 10000,
            args.eval_seed + idx_t * 10000 + 5000,
            not args.no_paraphrase,
            verify,
        )
        for idx_t, tid in enumerate(TASK_ORDER)
    ]
    ood_jobs = [
        (tid, args.ood_per_task, args.ood_seed + idx_o * 10000 + 8000, verify)
        for idx_o, tid in enumerate(OOD_TASK_ORDER)
    ]

    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            id_results = list(pool.map(_build_id_task_entry, id_jobs))
            ood_results = list(pool.map(_build_ood_task_entry, ood_jobs))
    else:
        id_results = [_build_id_task_entry(j) for j in id_jobs]
        ood_results = [_build_ood_task_entry(j) for j in ood_jobs]

    total_train = 0
    total_eval = 0
    total_ood = 0

    for tid, entry, tr_att, ev_att in id_results:
        tasks_out[tid] = entry
        total_train += len(entry["train"])
        total_eval += len(entry["eval"])
        print(
            f"[T{entry['tier']}][{tid:28s}] train={len(entry['train']):2d} (att={tr_att:2d}) | "
            f"eval={len(entry['eval']):2d} (att={ev_att:2d})",
            flush=True,
        )

    for tid, entry, ev_att in ood_results:
        ood_out[tid] = entry
        total_ood += len(entry["eval"])
        print(
            f"[OOD][{tid:31s}] eval={len(entry['eval']):2d} (att={ev_att:2d})",
            flush=True,
        )

    manifest = {
        "benchmark_name": "so101_workcell18",
        "version": "1.0",
        "verified": verify,
        "cameras": ["observation.images.top", "observation.images.wrist"],
        "fps": 30,
        "counts": {
            "id_tasks": len(TASK_ORDER),
            "ood_tasks": len(OOD_TASK_ORDER),
            "train_episodes": total_train,
            "id_eval_episodes": total_eval,
            "ood_eval_episodes": total_ood,
        },
        "tasks": tasks_out,
        "ood_eval_tasks": ood_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed = round(time.time() - t0, 1)
    print(
        f"\nSaved verified manifest to {args.out} in {elapsed}s "
        f"(train={total_train}, id_eval={total_eval}, ood_eval={total_ood})"
    )


if __name__ == "__main__":
    main()
