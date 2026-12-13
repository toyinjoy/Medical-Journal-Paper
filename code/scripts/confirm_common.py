"""Shared definitions for the confirmatory TabDDPM experiments
(experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md).

Imported by run_confirm_ddpm_generate.py (also inside the separate `.venv-ddpm`, so the module
level uses only the standard library and numpy), run_confirm_ddpm.py and analyze_confirm_ddpm.py.

A unit is (task, stage, size, generator seed index); size is an int (subsample) or "full".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POOLS = ROOT / "results" / "rebuild" / "_pools" / "confirm_ddpm"
EXP3_POOLS = ROOT / "results" / "rebuild" / "_pools" / "review_ddpm"   # Experiment 3 (locked, b30000)
UNITS = ROOT / "results" / "rebuild" / "confirm_ddpm" / "units"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "confirm_ddpm"
OUT = ROOT / "results" / "rebuild" / "confirm_ddpm"

SEED_BASE = 20261124            # manifest study.seed_base (checked by the scripts that load the manifest)
STEPS = 30000                   # the single TabDDPM budget
BATCH = 1024
MULTIPLIER = 5
SEEDS = (0, 1, 2)
ALL_STAGES = ("locked", "outer1", "outer2", "outer3", "outer4")
UNTOUCHED_STAGES = ("outer1", "outer2", "outer3", "outer4")
SIZES = (250, 500, 1000)
TASK_A = "covid_mortality"
TASKS_B = ("vigitel_obesity", "vigitel_smoking")
ARMS = ("real", "ddpm_standard", "ddpm_sepaware", "ddpm_confidence")
SYNTHETIC_ARMS = ARMS[1:]


def stable_seed(base: int, *parts) -> int:  # identical to sepaware.study.stable_seed
    value = "|".join(map(str, (base,) + parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little") % (2**31 - 1)


def size_tag(size) -> str:
    return "full" if size == "full" else f"n{int(size)}"


def unit_name(task: str, stage: str, size, seed_index: int) -> str:
    return f"{task}__{stage}__{size_tag(size)}__s{seed_index}"


def pool_path(task: str, stage: str, size, seed_index: int) -> Path:
    """Pool file stem (``.npz`` arrays and ``.json`` metadata)."""
    return POOLS / task / f"{stage}_{size_tag(size)}_s{seed_index}"


def input_path(task: str, stage: str, size) -> Path:
    return POOLS / "inputs" / f"{task}__{stage}__{size_tag(size)}.npz"


def generator_seed(task: str, stage: str, size, seed_index: int) -> int:
    """As Experiment 3 for full partitions (so the locked pools are the same); size appended for subsamples."""
    parts = (task, stage, "ddpm_generator", seed_index, STEPS)
    return stable_seed(SEED_BASE, *(parts if size == "full" else parts + (size_tag(size),)))


def selection_tag(size) -> str:
    """Tag appended to the geometry / selection / privacy seeds (Experiment 3 used ``ddpm<steps>``)."""
    return f"ddpm{STEPS}" if size == "full" else f"ddpm{STEPS}_{size_tag(size)}"


def subsample_positions(y: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Positions (into the training partition) of the stratified, nested subsample of ``size`` records.

    Each class is permuted once with ``seed + label``; a size takes the prefix of each permutation,
    with round(size x positive share) positives and the rest negatives. Prefixes of one permutation
    make the sizes nested (250 within 500 within 1,000).
    """
    y = np.asarray(y, int)
    if size >= len(y):
        raise ValueError(f"subsample size {size} >= training size {len(y)}")
    n1 = int(round(size * y.mean())); counts = {0: size - n1, 1: n1}
    chosen = []
    for label in (0, 1):
        ids = np.flatnonzero(y == label)
        perm = np.random.default_rng(seed + label).permutation(ids)
        chosen.append(perm[:counts[label]])
    return np.sort(np.concatenate(chosen))


def all_units() -> list[tuple[str, str, object, int]]:
    """Every unit of Experiments A and B (including the locked full-size units reused from Experiment 3)."""
    units = [(TASK_A, st, "full", s) for st in ALL_STAGES for s in SEEDS]
    for task in TASKS_B:
        units += [(task, st, n, s) for st in ALL_STAGES for n in SIZES for s in SEEDS]
        units += [(task, st, "full", s) for st in ALL_STAGES for s in SEEDS]
    return units


def parse_size(text: str):
    return "full" if text == "full" else int(text)


def load_unit_split(task: str, stage: str, size, manifest: dict):
    """The sepaware Split of a unit. For a subsample, the training rows are the subsample and the
    training-median imputation is refitted on it (applied to the full test fold, which is never
    subsampled). Returns (split, positions into the full training partition or None)."""
    import dataclasses

    from sepaware import study
    assert manifest["study"]["seed_base"] == SEED_BASE
    assert study.stable_seed(SEED_BASE, "x", 1) == stable_seed(SEED_BASE, "x", 1)
    split = study.load_split(task, stage, manifest)
    if size == "full":
        return split, None
    y = split.train[split.target].to_numpy(int)
    positions = subsample_positions(y, int(size), stable_seed(SEED_BASE, task, stage, "subsample"))
    frame = study.load_task(task, manifest["tasks"][task], study.data_root())
    sub_ids = split.train_ids[positions]
    assert np.array_equal(frame.iloc[sub_ids][split.target].to_numpy(int), y[positions])
    train, test = study.preprocess(frame.iloc[sub_ids], frame.iloc[split.test_ids], split.features, split.target)
    sub = dataclasses.replace(split, train=train, test=test, train_groups=split.train_groups[positions],
                              train_ids=sub_ids)
    return sub, positions
