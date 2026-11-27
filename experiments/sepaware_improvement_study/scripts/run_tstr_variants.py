#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, platform, resource, sys, time
from pathlib import Path
import catboost, numpy as np, pandas as pd, scipy, sdv, sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

ROOT=Path(__file__).resolve().parents[3]; STUDY=ROOT/'experiments'/'sepaware_improvement_study'
sys.path[:0]=[str(ROOT/'experiments'),str(ROOT/'code'/'scripts'),str(STUDY/'src'),str(STUDY/'scripts'),str(ROOT/'code'/'src')]
import run_strengthened_experiments as legacy
import run_tstr as current_tstr
from sepaware.diagnostics import fidelity,structure_privacy
from improved_selection import score_candidates,top_select,diversity_select,boundary_select,constrained_select
from run_augmentation_variants import evaluate,selected_metadata


def subset_pool(pool,target,quotas,multiplier):
    return pd.concat([pool[pool[target].eq(label)].head(quota*multiplier) for label,quota in sorted(quotas.items())],ignore_index=True)


def tune_lambda(pool,train,test_features,numerical,categorical,target,seed):
    grid=[0,.1,.25,.5,1,2]; values={v:[] for v in grid}; cv=StratifiedKFold(3,shuffle=True,random_state=seed)
    for inner_fold,(tr,va) in enumerate(cv.split(train,train[target])):
        inner_train,inner_val=train.iloc[tr],train.iloc[va]; quotas=inner_train[target].value_counts().astype(int).to_dict()
        for value in grid:
            scored,_=score_candidates(pool,inner_train,test_features,numerical,categorical,target,seed+inner_fold,lambda_sep=value)
            feasible={label:min(quota,int(scored[target].eq(label).sum())) for label,quota in quotas.items()}
            selected=top_select(scored,target,feasible)
            model=legacy.make_models(seed+inner_fold)['LogisticRegression']; fitted=clone(model).fit(selected[test_features],selected[target])
            prob=fitted.predict_proba(inner_val[test_features])[:,1]
            values[value].append(legacy.predictive_metrics(inner_val[target].to_numpy(),prob)['auprc'])
    means={v:float(np.mean(s)) for v,s in values.items()}; chosen=sorted(grid,key=lambda v:(-means[v],v))[0]
    return chosen,[{'lambda_sep':v,'inner_mean_auprc':means[v],'inner_fold_scores':json.dumps(values[v])} for v in grid]


def variants_for(pool,train,features,numerical,categorical,target,quotas,seed,max_multiplier):
    base=subset_pool(pool,target,quotas,5); variants={}
    current,space=score_candidates(base,train,features,numerical,categorical,target,seed)
    variants['current_sepaware_pool_5x']=top_select(current,target,quotas)
    same,_=score_candidates(base,train,features,numerical,categorical,target,seed,same_class_realism=True)
    variants['class_conditional_realism']=top_select(same,target,quotas)
    for metric in ['gower','block_weighted','shrinkage_mahalanobis_categorical']:
        scored,_=score_candidates(base,train,features,numerical,categorical,target,seed,metric=metric)
        variants[f'distance_{metric}']=top_select(scored,target,quotas)
    for value in [0,.1,.25,.5]:
        variants[f'diversity_reward_{value:g}']=top_select(current,target,quotas) if value==0 else diversity_select(current,space,target,quotas,value)
    for core,intermediate,boundary in [(.7,.2,.1),(.5,.3,.2),(.4,.3,.3)]:
        variants[f'boundary_quota_{int(core*100)}_{int(intermediate*100)}_{int(boundary*100)}']=boundary_select(current,target,quotas,{'core':core,'intermediate':intermediate,'boundary':boundary})
    for multiplier in [5,10,20]:
        sub=subset_pool(pool,target,quotas,multiplier); scored,_=score_candidates(sub,train,features,numerical,categorical,target,seed)
        variants[f'candidate_pool_{multiplier}x']=top_select(scored,target,quotas)
    if max_multiplier>=50:
        sub=subset_pool(pool,target,quotas,50); scored,_=score_candidates(sub,train,features,numerical,categorical,target,seed)
        variants['candidate_pool_50x_diagnostic']=top_select(scored,target,quotas)
    chosen,tuning=tune_lambda(base,train,features,numerical,categorical,target,seed)
    scored,_=score_candidates(base,train,features,numerical,categorical,target,seed,lambda_sep=chosen)
    variants[f'tuned_lambda_sep_{chosen:g}']=top_select(scored,target,quotas)
    for confidence in ['cross_fitted_random_forest','logistic_regression','catboost']:
        scored,_=score_candidates(base,train,features,numerical,categorical,target,seed,confidence=confidence)
        variants[f'confidence_{confidence}']=top_select(scored,target,quotas)
    for method in ['minimum_distance','cluster_aware']:
        variants[f'constraint_{method}']=constrained_select(current,space,target,quotas,method,seed)
    return variants,chosen,tuning


def main():
    p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',default=list(legacy.SPECS),choices=list(legacy.SPECS)); p.add_argument('--repeats',type=int,default=3); p.add_argument('--folds',type=int,default=5); p.add_argument('--epochs',type=int,default=30); p.add_argument('--output-dir',type=Path,default=STUDY/'results'/'variants_tstr'); args=p.parse_args()
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    (out/'software_versions.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'sdv':sdv.__version__,'catboost':catboost.__version__},indent=2))
    metrics=[];predictions=[];diagnostics=[];selections=[];tuning_rows=[];statuses=[]
    for key in args.datasets:
        raw,features,target=legacy.load_dataset(key,42)
        for repeat in range(args.repeats):
            cv=StratifiedKFold(args.folds,shuffle=True,random_state=42+repeat)
            for fold,(tr,te) in enumerate(cv.split(raw,raw[target])):
                fold_seed=42+repeat*1000+fold*37; train0,test0=raw.iloc[tr],raw.iloc[te]; imputer,_=legacy.fit_fold_imputer(train0,features); train=legacy.impute_frame(train0,imputer,features,target); test=legacy.impute_frame(test0,imputer,features,target)
                categorical=[c for c in features if train[c].nunique()<=10 and np.allclose(train[c],train[c].round())]; numerical=[c for c in features if c not in categorical]; quotas=train[target].value_counts().astype(int).to_dict()
                for gi,generator in enumerate(['CTGAN','TVAE']):
                    seed=fold_seed+10000*(gi+1); maximum=50 if key=='covid' else 20; started=time.time(); pools=[]
                    joint=legacy.train_generator(generator,train,features,target,args.epochs,seed) if generator=='CTGAN' else None
                    for label,quota in sorted(quotas.items()):
                        fitted=joint if joint is not None else current_tstr.class_generator(generator,train,features,target,label,args.epochs,seed+label)
                        pools.append(current_tstr.class_pool(generator,fitted,train,features,target,label,quota,maximum))
                    pool=pd.concat(pools,ignore_index=True); generator_seconds=time.time()-started
                    variants,chosen,tuning=variants_for(pool,train,features,numerical,categorical,target,quotas,seed,maximum)
                    tuning_rows.extend({'dataset':legacy.SPECS[key].name,'repeat':repeat,'fold':fold,'generator':generator,'partition_seed':42+repeat,'generator_seed':seed,'selected_lambda':chosen,**row} for row in tuning)
                    for method,selected in variants.items():
                        vstart=time.time(); meta={'dataset':legacy.SPECS[key].name,'task':key,'regime':'TSTR','repeat':repeat,'fold':fold,'partition_seed':42+repeat,'fold_seed':fold_seed,'generator':generator,'generator_seed':seed,'method':method,'target':target,'n_train':len(train),'n_test':len(test),'n_selected':len(selected)}
                        met,pred=evaluate(selected,test,features,target,fold_seed,meta);metrics+=met;predictions+=pred
                        diagnostics.append({**meta,'available':len(pool),'selected':len(selected),'candidate_shortfall':sum(quotas.values())-len(selected),'generator_seconds':generator_seconds,'selection_evaluation_seconds':time.time()-vstart,'peak_rss_kb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**fidelity(train,selected,numerical,categorical,seed),**structure_privacy(train,test,selected,features,target)})
                        selections+=selected_metadata(selected,meta)
                    statuses.append({'dataset':key,'repeat':repeat,'fold':fold,'generator':generator,'status':'completed','generator_seconds':generator_seconds})
                    for name,rows in [('fold_metrics',metrics),('predictions',predictions),('diagnostics',diagnostics),('selected_candidates',selections),('lambda_tuning',tuning_rows),('run_status',statuses)]: pd.DataFrame(rows).to_csv(out/f'{name}_checkpoint.csv',index=False)
                    print(json.dumps(statuses[-1]),flush=True)
    for name,rows in [('fold_metrics',metrics),('predictions',predictions),('diagnostics',diagnostics),('selected_candidates',selections),('lambda_tuning',tuning_rows),('run_status',statuses)]: pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)

if __name__=='__main__': main()
