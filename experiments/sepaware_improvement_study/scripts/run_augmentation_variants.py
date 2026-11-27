#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import scipy
import sdv
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "experiments" / "sepaware_improvement_study"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(STUDY / "src"))
import run_strengthened_experiments as legacy
from improved_selection import (boundary_select, constrained_select, diversity_select,
                                score_candidates, top_select)


def evaluate(training, test, features, target, seed, metadata):
    metrics, predictions = [], []
    for classifier, model in legacy.make_models(seed).items():
        started = time.time()
        fitted = clone(model).fit(training[features], training[target])
        probability = fitted.predict_proba(test[features])[:, 1]
        metrics.append({**metadata, "classifier": classifier,
                        "classifier_seconds": time.time() - started,
                        **legacy.predictive_metrics(test[target].to_numpy(), probability)})
        predictions.extend({**metadata, "classifier": classifier, "row_index": int(i),
                            "y_true": int(y), "probability": float(p)}
                           for i, (y, p) in enumerate(zip(test[target], probability)))
    return metrics, predictions


def selected_metadata(selected, metadata):
    return [{**metadata, "selection_rank": rank, "candidate_index": int(row.candidate_index),
             "generated_class": int(getattr(row, metadata["target"])), "score": float(row.score),
             "realism": float(row.realism), "separability": float(row.separability),
             "probability_raw": float(row.probability_raw), "margin_raw": float(row.margin_raw)}
            for rank, row in enumerate(selected.itertuples(index=False))]


def tune_lambda(pool, train, features, numerical, categorical, target, seed):
    grid = [0, .1, .25, .5, 1, 2]
    split = StratifiedKFold(3, shuffle=True, random_state=seed)
    scores = {value: [] for value in grid}
    for inner_fold, (tr, va) in enumerate(split.split(train, train[target])):
        inner_train, inner_val = train.iloc[tr], train.iloc[va]
        quota = max(0, int((inner_train[target] == 0).sum() - (inner_train[target] == 1).sum()))
        inner_pool = pool[pool[target].eq(1)].copy()
        for value in grid:
            scored, _ = score_candidates(inner_pool, inner_train, features, numerical, categorical,
                                         target, seed + inner_fold, lambda_sep=value)
            selected = top_select(scored, target, {1: min(quota, len(scored))})
            augmented = legacy.augment_minority(inner_train, selected, features, target)
            model = legacy.make_models(seed + inner_fold)["LogisticRegression"]
            fitted = clone(model).fit(augmented[features], augmented[target])
            probability = fitted.predict_proba(inner_val[features])[:, 1]
            scores[value].append(legacy.predictive_metrics(inner_val[target].to_numpy(), probability)["auprc"])
    means = {value: float(np.mean(values)) for value, values in scores.items()}
    selected_value = sorted(grid, key=lambda value: (-means[value], value))[0]
    rows = [{"lambda_sep": value, "inner_mean_auprc": means[value],
             "inner_fold_scores": json.dumps(scores[value])} for value in grid]
    return selected_value, rows


def build_variants(pool, train, features, numerical, categorical, target, quota, seed, max_multiplier):
    variants = {}; audit = {}; tuning = []
    base_n = quota * 5
    base_pool = pool.iloc[:base_n].copy()
    current, current_space = score_candidates(base_pool, train, features, numerical, categorical, target, seed)
    variants["current_sepaware_pool_5x"] = top_select(current, target, {1: quota})
    same, _ = score_candidates(base_pool, train, features, numerical, categorical, target, seed, same_class_realism=True)
    variants["class_conditional_realism"] = top_select(same, target, {1: quota})
    for metric in ["gower", "block_weighted", "shrinkage_mahalanobis_categorical"]:
        scored, _ = score_candidates(base_pool, train, features, numerical, categorical, target, seed, metric=metric)
        variants[f"distance_{metric}"] = top_select(scored, target, {1: quota})
    for value in [0, .1, .25, .5]:
        variants[f"diversity_reward_{value:g}"] = (top_select(current, target, {1: quota}) if value == 0
                                                     else diversity_select(current, current_space, target, {1: quota}, value))
    for core, intermediate, boundary in [(0.7,0.2,0.1),(0.5,0.3,0.2),(0.4,0.3,0.3)]:
        name = f"boundary_quota_{int(core*100)}_{int(intermediate*100)}_{int(boundary*100)}"
        variants[name] = boundary_select(current, target, {1: quota}, {"core":core,"intermediate":intermediate,"boundary":boundary})
    for multiplier in [5, 10, 20]:
        subset = pool.iloc[:quota * multiplier].copy()
        scored, _ = score_candidates(subset, train, features, numerical, categorical, target, seed)
        variants[f"candidate_pool_{multiplier}x"] = top_select(scored, target, {1: quota})
    if max_multiplier >= 50:
        scored, _ = score_candidates(pool.iloc[:quota*50].copy(), train, features, numerical, categorical, target, seed)
        variants["candidate_pool_50x_diagnostic"] = top_select(scored, target, {1:quota})
    chosen_lambda, tuning = tune_lambda(base_pool, train, features, numerical, categorical, target, seed)
    tuned, _ = score_candidates(base_pool, train, features, numerical, categorical, target, seed, lambda_sep=chosen_lambda)
    variants[f"tuned_lambda_sep_{chosen_lambda:g}"] = top_select(tuned, target, {1: quota})
    for confidence in ["cross_fitted_random_forest", "logistic_regression", "catboost"]:
        scored, _ = score_candidates(base_pool, train, features, numerical, categorical, target, seed, confidence=confidence)
        variants[f"confidence_{confidence}"] = top_select(scored, target, {1:quota})
    for method in ["minimum_distance", "cluster_aware"]:
        variants[f"constraint_{method}"] = constrained_select(current, current_space, target, {1:quota}, method, seed)
    for name, selected in variants.items():
        audit[name] = {"available": len(pool), "selected": len(selected), "candidate_shortfall": max(0, quota-len(selected))}
    return variants, audit, chosen_lambda, tuning


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(legacy.SPECS), choices=list(legacy.SPECS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=STUDY/"results"/"variants_augmentation")
    args = parser.parse_args(); out = args.output_dir; out.mkdir(parents=True, exist_ok=True)
    versions = {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                "scipy":scipy.__version__,"sklearn":sklearn.__version__,"sdv":sdv.__version__,"catboost":catboost.__version__}
    (out/"software_versions.json").write_text(json.dumps(versions,indent=2))
    metric_rows=[]; prediction_rows=[]; diagnostic_rows=[]; selection_rows=[]; tuning_rows=[]; run_rows=[]
    for key in args.datasets:
        raw, features, target = legacy.load_dataset(key, 42)
        for repeat in range(args.repeats):
            splitter=StratifiedKFold(args.folds,shuffle=True,random_state=42+repeat)
            for fold,(tr,te) in enumerate(splitter.split(raw,raw[target])):
                fold_seed=42+repeat*1000+fold*37
                train0,test0=raw.iloc[tr],raw.iloc[te]
                imputer,_=legacy.fit_fold_imputer(train0,features)
                train=legacy.impute_frame(train0,imputer,features,target); test=legacy.impute_frame(test0,imputer,features,target)
                categorical=[c for c in features if train[c].nunique()<=10 and np.allclose(train[c],train[c].round())]
                numerical=[c for c in features if c not in categorical]
                quota=int((train[target]==0).sum()-(train[target]==1).sum())
                for gi,generator in enumerate(["CTGAN","TVAE"]):
                    generator_seed=fold_seed+10000*(gi+1); max_multiplier=50 if key=="covid" else 20
                    started=time.time()
                    if generator=="TVAE":
                        synth=legacy.train_minority_generator(generator,train,features,args.epochs,generator_seed)
                        pool=legacy.minority_candidate_pool(synth,quota,train,features,target,max_multiplier)
                    else:
                        synth=legacy.train_generator(generator,train,features,target,args.epochs,generator_seed)
                        pool=legacy.candidate_pool(synth,quota,train,features,target,max_multiplier)
                    pool=pool[pool[target].eq(1)].reset_index(drop=True)
                    generator_seconds=time.time()-started
                    if len(pool)<quota*max_multiplier: max_multiplier=len(pool)//quota
                    variants,audit,chosen_lambda,tuning=build_variants(pool,train,features,numerical,categorical,target,quota,generator_seed,max_multiplier)
                    for row in tuning:
                        tuning_rows.append({"dataset":legacy.SPECS[key].name,"repeat":repeat,"fold":fold,"generator":generator,
                                            "partition_seed":42+repeat,"generator_seed":generator_seed,"selected_lambda":chosen_lambda,**row})
                    for variant,selected in variants.items():
                        vstart=time.time(); metadata={"dataset":legacy.SPECS[key].name,"task":key,"regime":"augmentation",
                            "repeat":repeat,"fold":fold,"partition_seed":42+repeat,"fold_seed":fold_seed,
                            "generator":generator,"generator_seed":generator_seed,"method":variant,"target":target,
                            "n_train":len(train),"n_test":len(test),"n_selected":len(selected)}
                        augmented=legacy.augment_minority(train,selected,features,target)
                        met,pred=evaluate(augmented,test,features,target,fold_seed,metadata)
                        metric_rows.extend(met); prediction_rows.extend(pred)
                        diagnostic_rows.append({**metadata,"generator_seconds":generator_seconds,
                            "selection_evaluation_seconds":time.time()-vstart,"peak_rss_kb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                            **audit[variant],**legacy.structure_privacy_metrics(train,test,selected,features,target)})
                        selection_rows.extend(selected_metadata(selected,metadata))
                    run_rows.append({"dataset":key,"repeat":repeat,"fold":fold,"generator":generator,"status":"completed","generator_seconds":generator_seconds})
                    for name,rows in [("fold_metrics",metric_rows),("predictions",prediction_rows),("diagnostics",diagnostic_rows),("selected_candidates",selection_rows),("lambda_tuning",tuning_rows),("run_status",run_rows)]:
                        pd.DataFrame(rows).to_csv(out/f"{name}_checkpoint.csv",index=False)
                    print(json.dumps(run_rows[-1]),flush=True)
    for name,rows in [("fold_metrics",metric_rows),("predictions",prediction_rows),("diagnostics",diagnostic_rows),("selected_candidates",selection_rows),("lambda_tuning",tuning_rows),("run_status",run_rows)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)


if __name__ == "__main__": main()
