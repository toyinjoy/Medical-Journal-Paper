#!/usr/bin/env python3
"""SimpleTableDiffusion v1/v2 on Vigitel smoking (experiments/protocol/STD_V2_PROTOCOL.md).

Three phases, each resumable:

  --phase tune    v2 grid (6 configurations) on the 20 inner splits of the five outer folds, seed 0,
                  Standard selection only. Units: results/rebuild/std/tune/<stage>__<config>/
  --phase choose  per outer fold, the configuration with the best pooled inner-test minority F1
                  (tie rule in the protocol). Writes results/rebuild/std/tuning_decision.json
  --phase outer   five outer folds x 3 seeds: v2 with that fold's chosen configuration (arms std_standard,
                  std_sepaware) and v1 (arm std_v1_standard). Units: results/rebuild/std/units/<stage>_s<seed>/

Seeds: generator stable_seed(base, task, stage, "std_generator", seed, config tag); classifier seed as in
run_nested.py (same for every arm, so arms are paired with the real-data and CTGAN predictions).
Per-record predictions (not committed): results/rebuild/_predictions/std/{tune,outer}/...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from sepaware import std  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "std"
PRED = BASE / "_predictions" / "std"
TASK = "vigitel_smoking"
SEEDS = (0, 1, 2)
TUNE_SEED = 0
TIE = 0.005
MULTIPLIER = 5


def limit_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)


def numerical(manifest: dict) -> list[str]:
    feats = manifest["tasks"][TASK]["features"]
    return [f for f in std.STD_NUMERICAL[TASK] if f in feats]


def inner_stages(k: int) -> list[str]:
    return [nested_stage(k, j) for j in ALL_FOLDS if j != k]


def config_by_tag(tag: str) -> std.STDConfig:
    return {c.tag: c for c in (*std.V2_GRID, std.V1)}[tag]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


# --------------------------------------------------------------------------- tune

def tune_unit(stage: str, tag: str, threads: int) -> str:
    limit_threads(threads)
    path = OUT / "tune" / f"{stage}__{tag}"
    if (path / "complete.json").exists():
        return f"tune {stage} {tag}: resumed"
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(TASK, stage, manifest)
    f, t, train, test = split.features, split.target, split.train, split.test
    cfg = config_by_tag(tag)
    gseed = stable_seed(base, TASK, stage, "std_generator", TUNE_SEED, tag)
    cseed = stable_seed(base, TASK, stage, "classifier", TUNE_SEED)
    pool, info = std.std_pool(train, f, t, numerical(manifest), cfg, gseed, MULTIPLIER)
    n1 = int(train[t].sum()); n0 = len(train) - n1
    labels = pool[t].to_numpy(int)
    ids = np.concatenate([np.flatnonzero(labels == 0)[:n0], np.flatnonzero(labels == 1)[:n1]])   # Standard
    rows, preds = fit_with_training_threshold(pool.iloc[ids].reset_index(drop=True), test, f, t, cseed, threads)
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"stage": stage, "config": tag, **r} for r in rows]).to_csv(path / "scores.csv", index=False)
    info.pop("loss_log", None)
    write_json(path / "provenance.json", {**info, "stage": stage, "classifier_seed": cseed})
    (PRED / "tune").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / "tune" / f"{stage}__{tag}.npz", y_test=test[t].to_numpy(np.int8),
                        test_row_ids=split.test_ids, **preds)
    write_json(path / "complete.json", {"status": "complete"})
    return f"tune {stage} {tag}: fit {info['fit_seconds']:.0f}s"


# --------------------------------------------------------------------------- choose

def choose() -> dict:
    from sklearn.metrics import f1_score
    rows, chosen = [], {}
    for k in ALL_FOLDS:
        scores = {}
        for cfg in std.V2_GRID:
            files = [PRED / "tune" / f"{st}__{cfg.tag}.npz" for st in inner_stages(k)]
            missing = [p.name for p in files if not p.exists()]
            if missing:
                raise FileNotFoundError(f"tuning incomplete for outer fold {k}: {missing}")
            data = [np.load(p) for p in files]
            y = np.concatenate([d["y_test"] for d in data]).astype(int)
            value = float(np.mean([f1_score(y, np.concatenate([d[f"{c}__prediction"] for d in data]), zero_division=0)
                                   for c in CLASSIFIERS]))
            scores[cfg.tag] = value
            rows.append({"outer_fold": k, "config": cfg.tag, "train_steps": cfg.train_steps, "guidance": cfg.guidance,
                         "inner_pooled_minority_f1": value})
        best = max(scores.values())
        near = [c for c in std.V2_GRID if scores[c.tag] >= best - TIE]
        pick = sorted(near, key=lambda c: (c.train_steps, c.guidance))[0]   # shorter training, then weaker guidance
        chosen[k] = pick.tag
        for r in rows:
            if r["outer_fold"] == k:
                r["selected"] = r["config"] == pick.tag
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "tuning.csv", index=False)
    write_json(OUT / "tuning_decision.json", {"chosen_by_outer_fold": {str(k): v for k, v in chosen.items()},
                                              "tie_tolerance": TIE})
    return chosen


# --------------------------------------------------------------------------- outer

def diagnostics(train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame, features: list[str]) -> dict:
    from run_confirm_ddpm import diagnostics as diag
    return diag(train, test, synth, features)


def outer_unit(stage: str, seed_index: int, v2_tag: str, threads: int) -> str:
    limit_threads(threads)
    path = OUT / "units" / f"{stage}_s{seed_index}"
    if (path / "complete.json").exists():
        return f"outer {stage} s{seed_index}: resumed"
    started = time.time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(TASK, stage, manifest)
    f, t, train, test = split.features, split.target, split.train, split.test
    n1 = int(train[t].sum()); n0 = len(train) - n1
    quotas = {0: n0, 1: n1}
    cseed = stable_seed(base, TASK, stage, "classifier", seed_index)
    y = test[t].to_numpy(np.int8)
    arrays = {"y_test": y, "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    rows, sel_rows, diag_rows, prov = [], [], [], {"stage": stage, "seed_index": seed_index, "classifier_seed": cseed}
    for version, tag in (("v2", v2_tag), ("v1", std.V1.tag)):
        cfg = config_by_tag(tag)
        gseed = stable_seed(base, TASK, stage, "std_generator", seed_index, tag)
        try:
            pool, info = std.std_pool(train, f, t, numerical(manifest), cfg, gseed, MULTIPLIER)
        except RuntimeError as error:          # v1 could not fill a class quota (protocol section 4)
            prov[version] = {"config_tag": tag, "failed": str(error)}
            continue
        info.pop("loss_log", None); prov[version] = info
        labels = pool[t].to_numpy(int)
        frames = {}
        if version == "v2":
            geo_seed = stable_seed(base, TASK, stage, "geometry", seed_index, "std")
            sel_seed = stable_seed(base, TASK, stage, "selection", seed_index, "std")
            geometry = compute_geometry(train, pool, f, split.categorical, t, geo_seed, split.train_groups)
            a01 = normalize01(anchor_raw(train, pool, t, split.anchors, split.nominal))
            scale = train[f].std(ddof=0).replace(0, 1).to_numpy()
            for arm, variant in (("std_standard", "standard"), ("std_sepaware", "sepaware")):
                sel = select(variant, pool, labels, quotas, geometry, a01, scale, f, sel_seed, nominal=split.nominal)
                frames[arm] = pool.iloc[np.concatenate([sel[c].chosen for c in (0, 1)])].reset_index(drop=True)
                for c in (0, 1):
                    s = sel[c]
                    sel_rows.append({"arm": arm, "label": c, "repair_fraction": s.repair_fraction,
                                     "diversity_ratio": s.diversity / s.standard_diversity if s.standard_diversity else 1.0,
                                     "standard_overlap": float(np.isin(s.chosen, s.standard).mean())})
        else:
            ids = np.concatenate([np.flatnonzero(labels == 0)[:n0], np.flatnonzero(labels == 1)[:n1]])
            frames["std_v1_standard"] = pool.iloc[ids].reset_index(drop=True)
        for arm, frame in frames.items():
            assert len(frame) == n0 + n1 and frame[t].sum() == n1, f"{arm} breaks the quotas"
            metric_rows, preds = fit_with_training_threshold(frame, test, f, t, cseed, threads)
            rows += [{"arm": arm, "config": tag, **r} for r in metric_rows]
            arrays.update({f"{arm}__{k}": v for k, v in preds.items()})
            diag_rows.append({"arm": arm, "config": tag, **diagnostics(train, test, frame, f)})
    path.mkdir(parents=True, exist_ok=True)
    for frame in (rows, sel_rows, diag_rows):
        for r in frame:
            r.update({"stage": stage, "seed_index": seed_index})
    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(path / "selection.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(path / "diagnostics.csv", index=False)
    (PRED / "outer").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / "outer" / f"{stage}_s{seed_index}.npz", **arrays)
    prov["eval_seconds"] = time.time() - started
    write_json(path / "provenance.json", prov)
    write_json(path / "complete.json", {"status": "complete"})
    return f"outer {stage} s{seed_index}: {time.time() - started:.0f}s"


# --------------------------------------------------------------------------- driver

def run(jobs: list[tuple], workers: int, log_name: str) -> int:
    log = OUT / log_name; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=workers)
    futures = {executor.submit(*job): job for job in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        job = futures[fut]
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "job": [str(x) for x in job[1:-1]], "status": status,
                  "done": done, "total": len(jobs), "message": message}
        with log.open("a") as fh:
            fh.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    for process in list(getattr(executor, "_processes", {}).values()):
        process.kill()
    return failures


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["tune", "choose", "outer"], required=True)
    p.add_argument("--outer", nargs="*", type=int, default=list(ALL_FOLDS), help="outer folds")
    p.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    p.add_argument("--configs", nargs="*", help="tune only: subset of v2 config tags")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.phase == "choose":
        print(json.dumps(choose(), indent=2)); return
    if args.phase == "tune":
        tags = args.configs or [c.tag for c in std.V2_GRID]
        jobs = [(tune_unit, st, tag, args.threads) for k in args.outer for st in inner_stages(k) for tag in tags]
        failures = run(jobs, args.workers, "tune_log.jsonl")
    else:
        decision = OUT / "tuning_decision.json"
        if not decision.exists():
            raise SystemExit("Run --phase tune and --phase choose first: the outer phase uses each fold's chosen config.")
        chosen = {int(k): v for k, v in json.loads(decision.read_text())["chosen_by_outer_fold"].items()}
        jobs = [(outer_unit, nested_stage(k), s, chosen[k], args.threads) for k in args.outer for s in args.seeds]
        failures = run(jobs, args.workers, "outer_log.jsonl")
    sys.stdout.flush()
    os._exit(1 if failures else 0)


if __name__ == "__main__":
    main()
