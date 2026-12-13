#!/usr/bin/env python3
"""TabDDPM candidate pools for the confirmatory experiments
(experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md).

Two steps, in two environments (as run_review_ddpm_generate.py):

    # main venv: write every unit's training rows (full partitions and nested subsamples) as arrays
    .venv/bin/python code/scripts/run_confirm_ddpm_generate.py --export
    # separate venv with synthcity 0.2.12 / torch 2.2.2: fit TabDDPM (30,000 steps) and sample pools
    .venv-ddpm/bin/python code/scripts/run_confirm_ddpm_generate.py --workers 4

Optional filters: --experiment A|B, --tasks, --stages, --sizes (250 500 1000 full), --seeds, --dry-run.

One unit = (task, stage, size, generator seed). Fitting, sampling and post-processing are those of
run_review_ddpm_generate.py: class-conditional TabDDPM, library defaults, batch 1,024; 5 x quota
rows per class sampled with the label as the condition, decoded by the plugin's encoder, numerical
values clipped to the training range, binary fields rounded, each class shuffled with seed + label + 17;
no rejection loop. The locked full-size units reuse the Experiment 3 pools (same generator seed,
30,000 steps) instead of refitting them; if a pool is missing it is fitted with that seed.

Outputs (git-ignored): results/rebuild/_pools/confirm_ddpm/<task>/<stage>_<full|nNNN>_s<seed>.{npz,json},
inputs in results/rebuild/_pools/confirm_ddpm/inputs/, log in .../generate_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_common import (BATCH, EXP3_POOLS, MULTIPLIER, POOLS, ROOT, STEPS, TASK_A, all_units,  # noqa: E402
                            generator_seed, input_path, parse_size, pool_path, size_tag)


def export(units) -> None:
    sys.path.insert(0, str(ROOT / "code" / "src"))
    from confirm_common import load_unit_split
    from sepaware.config import load_manifest
    from sepaware.study import MANIFEST
    manifest = load_manifest(MANIFEST)
    (POOLS / "inputs").mkdir(parents=True, exist_ok=True)
    for task, stage, size in sorted({u[:3] for u in units}, key=lambda k: (k[0], k[1], str(k[2]))):
        s, positions = load_unit_split(task, stage, size, manifest)
        extra = {} if positions is None else {"positions": positions, "train_ids": s.train_ids}
        np.savez(input_path(task, stage, size), x=s.train[s.features].to_numpy(float),
                 y=s.train[s.target].to_numpy(int), features=np.array(s.features), target=np.array(s.target), **extra)
        print(task, stage, size_tag(size), s.train.shape, "positives", int(s.train[s.target].sum()), flush=True)


def reuse_exp3(task: str, stage: str, size, seed_index: int) -> bool:
    """Copy the Experiment 3 locked 30,000-step pool for this unit, if it exists."""
    if stage != "locked" or size != "full":
        return False
    src = EXP3_POOLS / task / f"b{STEPS}_s{seed_index}"
    if not (src.with_suffix(".npz").exists() and src.with_suffix(".json").exists()):
        return False
    info = json.loads(src.with_suffix(".json").read_text())
    assert info["generator_seed"] == generator_seed(task, stage, size, seed_index), "Experiment 3 seed mismatch"
    out = pool_path(task, stage, size, seed_index); out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src.with_suffix(".npz"), out.with_suffix(".npz"))
    info.update({"stage": stage, "size": "full", "reused_from": str(src.relative_to(ROOT) if src.is_relative_to(ROOT) else src)})
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    return True


def run_unit(task: str, stage: str, size, seed_index: int) -> str:
    name = f"{task} {stage} {size_tag(size)} s{seed_index}"
    out = pool_path(task, stage, size, seed_index)
    if out.with_suffix(".json").exists():
        return f"{name}: resumed"
    if reuse_exp3(task, stage, size, seed_index):
        return f"{name}: reused Experiment 3 pool"
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader
    from synthcity.utils.reproducibility import enable_reproducible_results

    d = np.load(input_path(task, stage, size))
    features = [str(c) for c in d["features"]]; target = str(d["target"])
    train = pd.DataFrame(d["x"], columns=features); train[target] = d["y"]
    n1 = int(train[target].sum()); n0 = len(train) - n1
    epochs = math.ceil(STEPS / math.ceil(len(train) / BATCH))
    seed = generator_seed(task, stage, size, seed_index)
    enable_reproducible_results(seed)
    workspace = POOLS / "workspace" / f"{task}__{out.name}"
    plugin = Plugins().get("ddpm", is_classification=True, n_iter=epochs, batch_size=BATCH, random_state=seed,
                           workspace=workspace)
    started = time.time()
    plugin.fit(GenericDataLoader(train, target_column=target))
    fit_seconds = time.time() - started
    started = time.time()
    pieces = []
    for label, rows in ((0, MULTIPLIER * n0), (1, MULTIPLIER * n1)):
        torch.manual_seed(seed + label); np.random.seed(seed + label)
        raw = plugin.model.generate(rows, cond=np.full(rows, label, dtype=int))
        raw = plugin.encoder.inverse_transform(raw)
        raw = raw[features].copy()
        for col in features:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(train[col].median())
            if set(train[col].unique()).issubset({0, 1}):
                raw[col] = raw[col].round().clip(0, 1)
            else:
                raw[col] = raw[col].clip(train[col].min(), train[col].max())
        raw[target] = label
        raw = raw.iloc[np.random.default_rng(seed + label + 17).permutation(len(raw))]
        pieces.append(raw[features + [target]])
    pool = pd.concat(pieces, ignore_index=True)
    sample_seconds = time.time() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), x=pool[features].to_numpy(float), y=pool[target].to_numpy(int))
    history = getattr(plugin, "loss_history", None)
    if isinstance(history, pd.DataFrame) and len(history):
        losses = history.select_dtypes("number").iloc[:, -1].tolist()
    else:
        losses = list(history) if history is not None else []
    device = getattr(plugin, "device", None) or getattr(getattr(plugin, "model", None), "device", None)
    info = {"task": task, "stage": stage, "size": size, "steps": STEPS, "epochs": epochs, "seed_index": seed_index,
            "generator_seed": seed, "n_train": len(train), "fit_seconds": fit_seconds, "sample_seconds": sample_seconds,
            "quota_n0": n0, "quota_n1": n1,
            "pool_n0": int((pool[target] == 0).sum()), "pool_n1": int((pool[target] == 1).sum()),
            "final_loss": float(losses[-1]) if losses else None,
            "num_timesteps": getattr(plugin.model, "num_timesteps", None), "torch": torch.__version__,
            "device": str(device), "cuda_available": bool(torch.cuda.is_available())}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    shutil.rmtree(workspace, ignore_errors=True)
    return f"{name}: fit {fit_seconds:.0f}s sample {sample_seconds:.0f}s ({info['device']})"


def select_units(args) -> list:
    units = all_units()
    if args.experiment == "A":
        units = [u for u in units if u[0] == TASK_A]
    elif args.experiment == "B":
        units = [u for u in units if u[0] != TASK_A]
    if args.tasks:
        units = [u for u in units if u[0] in args.tasks]
    if args.stages:
        units = [u for u in units if u[1] in args.stages]
    if args.sizes:
        wanted = {parse_size(s) for s in args.sizes}
        units = [u for u in units if u[2] in wanted]
    if args.seeds is not None:
        units = [u for u in units if u[3] in args.seeds]
    return units


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    p.add_argument("--experiment", choices=["A", "B"])
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--stages", nargs="*")
    p.add_argument("--sizes", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    units = select_units(args)
    if args.export:
        return export(units)
    def reusable(u) -> bool:
        return u[1] == "locked" and u[2] == "full" and (EXP3_POOLS / u[0] / f"b{STEPS}_s{u[3]}.json").exists()
    missing = sorted({u[:3] for u in units if not input_path(*u[:3]).exists() and not reusable(u)},
                     key=lambda k: (k[0], k[1], str(k[2])))
    if missing:
        sys.exit(f"inputs missing for {len(missing)} (task, stage, size); run --export first in the main venv")
    todo = [u for u in units if not pool_path(*u).with_suffix(".json").exists()]
    # longest fits first (full partitions, larger tasks), so the pool of workers stays busy
    todo.sort(key=lambda u: (u[2] != "full", -(u[2] if u[2] != "full" else 10**6), u[0] == TASK_A))
    print(f"{len(units)} units selected, {len(todo)} to generate", flush=True)
    if args.dry_run:
        for u in todo:
            print(u)
        return
    log = POOLS / "generate_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, *u): u for u in todo}
    for done, fut in enumerate(as_completed(futures), 1):
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "unit": list(map(str, futures[fut])), "status": status,
                  "done": done, "total": len(todo), "message": message}
        with log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    for process in list(getattr(executor, "_processes", {}).values()):
        process.kill()
    sys.stdout.flush()
    os._exit(1 if failures else 0)


if __name__ == "__main__":
    main()
