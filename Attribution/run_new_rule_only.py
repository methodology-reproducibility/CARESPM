#!/usr/bin/env python3
"""Evaluate ONLY a frozen two-channel attribution rule using completed original run.
No training, no changes to original checkpoint. Requires save_raw=true.
"""
from __future__ import annotations
import argparse, csv, json, sqlite3, math, os, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from study_core import load_npz, windows, localization_metrics, stable_seed, atomic_json

RULE='CARESPM_TwoChannel'

def channel_scores(x,rec,mu,std,epsilon):
    d=np.abs(x.mean(axis=1)-mu)/np.maximum(std,epsilon)
    r=np.mean(np.square((x-rec)/np.maximum(std,epsilon)),axis=1)
    return np.stack((d,r),axis=1)

def fit_reference_channels(x,rec,mu,std,eps):
    v=np.log1p(channel_scores(x,rec,mu,std,eps))
    med=np.median(v,axis=0)
    iqr=np.quantile(v,.75,axis=0)-np.quantile(v,.25,axis=0)
    return med,np.maximum(iqr,1e-6)

def new_scores(channels,med,iqr):
    v=np.log1p(channels)
    excess=np.maximum((v-med)/iqr,0)
    # Fixed equal-weight combination of independently calibrated channels.
    return 0.5*excess[:,0,:]+0.5*excess[:,1,:]

def aggregate(df,metrics,families):
    # Each case is one unit of observation within a fitted replicate; balance design cells
    # by averaging all complete cells within each independent fitted replicate.
    units=df.groupby(['family','replicate','anomaly','scope','decision_rule'],dropna=False)[metrics].mean().reset_index()
    result=[]
    for keys,g in units.groupby(['anomaly','scope','decision_rule'],dropna=False):
        for metric in metrics:
            stats=[]
            for fam in families:
                vals=g.loc[g.family==fam,metric].dropna().to_numpy(float)
                if not len(vals):break
                stats.append((vals.mean(),vals.var(ddof=1)/len(vals) if len(vals)>1 else np.nan,len(vals)))
            if len(stats)!=len(families):continue
            mean=float(np.mean([v[0] for v in stats]))
            vs=np.array([v[1] for v in stats]); half=np.nan
            if np.isfinite(vs).all():
                var=vs.sum()/len(stats)**2
                den=sum(v*v/(n-1) for v,(_,_,n) in zip(vs,stats))
                dof=vs.sum()**2/den if den>0 else np.inf
                half=float(student_t.ppf(.975,dof)*np.sqrt(var))
            result.append(dict(anomaly=keys[0],scope=keys[1],decision_rule=keys[2],method=RULE,
                               metric=metric,mean=mean,ci_halfwidth=half,ci_low=mean-half,
                               ci_high=mean+half,n_replicates=sum(z[2] for z in stats)))
    return pd.DataFrame(result)

def run(args):
    source=args.source.resolve(); output=args.output.resolve()
    if source==output or source in output.parents:
        raise ValueError('Output must be separate from the original study folder.')
    if not (source/'checkpoint.sqlite').exists():raise FileNotFoundError(source/'checkpoint.sqlite')
    config=json.loads((source/'config_used.json').read_text())
    if not config['save_raw']:raise ValueError('Original study did not save raw evidence. Cannot reuse cases without rerunning them.')
    # Query source read-only. Original SQLite file is never modified.
    con=sqlite3.connect(f'file:{(source/"checkpoint.sqlite").as_posix()}?mode=ro',uri=True)
    records=con.execute("SELECT case_id,unit_id,payload FROM cases WHERE status='complete' ORDER BY unit_id,case_id").fetchall()
    con.close()
    original_hash=hashlib.sha256((source/'config_used.json').read_bytes()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    manifest=output/'new_rule_manifest.json'
    state={'rule':RULE,'source':str(source),'config_sha256':original_hash,'calibration':'positive log1p median-IQR excess per variable and channel','weights':[.5,.5]}
    if manifest.exists() and json.loads(manifest.read_text())!=state:raise ValueError('Output belongs to another study. Use a new output directory.')
    atomic_json(manifest,state)
    completed=set()
    rowsfile=output/'new_rule_cases.csv'
    if rowsfile.exists():
        completed=set(pd.read_csv(rowsfile,usecols=['case_id']).case_id.astype(str))
    newrows=[]; activeunit=None; net=None
    try:
        for n,(case_id,unit_id,payload_json) in enumerate(records,1):
            if case_id in completed:continue
            payload=json.loads(payload_json)
            if payload['case']['anomaly']=='none':continue
            rawpath=source/'raw'/f'{case_id}.npz'
            if not rawpath.exists():raise FileNotFoundError(f'Missing original raw evidence: {rawpath}')
            if unit_id!=activeunit:
                if net is not None:
                    del net
                    import tensorflow as tf
                    tf.keras.backend.clear_session()
                from tf_engine import build_network, predict_batched
                import tensorflow as tf
                unit={'unit_id':unit_id,'unit_seed':stable_seed(config['seed'],payload['case']['family'],payload['case']['replicate'],'baseline')}
                net=build_network(config,stable_seed(unit['unit_seed'],'joint'))
                # Restore original fitted weights; do not train or modify original checkpoints.
                checkpoint=tf.train.latest_checkpoint(str(source/'models'/unit_id/'joint'))
                if not checkpoint:raise FileNotFoundError(f'No joint model checkpoint for {unit_id}')
                status=tf.train.Checkpoint(model=net,model_variables=[v.value if hasattr(v,'value') and not callable(v.value) else v for v in net.variables]).restore(checkpoint)
                status.assert_existing_objects_matched()
                baseline=load_npz(source/'models'/unit_id/'baseline.npz')
                ref=load_npz(source/'models'/unit_id/'attribution_reference.npz')
                mu,std=ref['mean'],ref['std']
                xc,_,_=windows(baseline['cal'],config['past_len'],config['horizon'])
                _,rc,_=predict_batched(net,xc,config['fit']['inference_batch_size'])
                med,iqr=fit_reference_channels(xc,rc,mu,std,config['scoring']['attribution_epsilon'])
                activeunit=unit_id
                print(f'Loaded {unit_id}; processed {n-1}/{len(records)} original cases',flush=True)
            raw=load_npz(rawpath)
            selected=raw['attribution_window_indices'].astype(int)
            if not len(selected):continue
            monitor=baseline['monitor'].copy()
            loc=raw['injected_locations'].astype(int)
            monitor[loc[:,0],loc[:,1]]+=raw['injected_changes']
            # Original selected indices refer to windows within monitoring block.
            L=config['past_len']
            X=np.stack([monitor[i:i+L] for i in selected]).astype('float32')
            from tf_engine import predict_batched
            _,rec,_=predict_batched(net,X,config['fit']['inference_batch_size'])
            score=new_scores(channel_scores(X,rec,mu,std,config['scoring']['attribution_epsilon']),med,iqr)
            scorelookup={int(i):j for j,i in enumerate(selected)}
            past=raw['input_support'].astype(bool)
            sampled=raw['sampled_input_indices'].astype(int)
            origin=raw['origins'].astype(int)
            start=int(raw['episode_start']);end=int(raw['episode_end_exclusive'])
            full=sampled[(origin[sampled]-L+1>=start)&(origin[sampled]<end)]
            scopes=[('input_overlap','none',sampled),('input_full_episode','none',full)]
            for d in payload['detection']:
                rule=d['decision_rule']; flags=raw['flags_'+rule].astype(bool)
                eligible=(past.sum(axis=1)>0)&(past.sum(axis=1)<config['p'])
                flagged=sampled[flags[sampled]]
                first=d.get('first_true_flag_index',-1)
                first=int(first) if first is not None else -1
                first_idxs=np.array([first],dtype=int) if first>=0 and eligible[first] else np.array([],dtype=int)
                local=np.flatnonzero(flags&eligible)[:1]
                scopes += [('flagged_input_overlap',rule,flagged),('first_true_signal',rule,first_idxs),('first_localizable_signal',rule,local)]
            for scope,rule,idxs in scopes:
                ms=[]
                for idx in idxs:
                    idx=int(idx)
                    tie=np.random.default_rng(stable_seed(payload['case']['case_seed'],'ties',idx)).uniform(size=config['p'])
                    ms.append(localization_metrics(score[scorelookup[idx]],past[idx],config['attribution_budgets'],tie))
                row={**payload['case'],'scope':scope,'decision_rule':rule,'method':RULE,
                     'n_attribution_windows':len(idxs)}
                for key in ['MR','AMR','AveragePrecision','AttributionMass','ZeroVector']+[f'{kind}At{k}' for kind in ('Precision','Recall') for k in config['attribution_budgets']]:
                    v=np.array([m[key] for m in ms],float)
                    row[key]=float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan
                newrows.append(row)
            completed.add(case_id)
            if len(completed)%args.flush_every==0:
                pd.concat([pd.read_csv(rowsfile) if rowsfile.exists() else pd.DataFrame(),pd.DataFrame(newrows)],ignore_index=True).to_csv(rowsfile,index=False)
                newrows=[]
                print(f'New rule: {len(completed)} cases processed',flush=True)
    finally:
        if newrows:
            pd.concat([pd.read_csv(rowsfile) if rowsfile.exists() else pd.DataFrame(),pd.DataFrame(newrows)],ignore_index=True).to_csv(rowsfile,index=False)
    if rowsfile.exists():
        df=pd.read_csv(rowsfile)
        metric=['MR','AMR','AveragePrecision','AttributionMass','ZeroVector']+[x for x in df if x.startswith(('PrecisionAt','RecallAt'))]
        summary=aggregate(df,metric,config['families'])
        summary.to_csv(output/'new_rule_equal_family.csv',index=False)
        print('Finished:',len(completed),'injected cases. Output:',rowsfile,flush=True)
        if not summary.empty:
            print(summary[(summary.scope=='input_overlap')&(summary.metric=='AMR')][['anomaly','mean','ci_halfwidth','n_replicates']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Existing completed attribution_results folder')
    p.add_argument('--output',type=Path,default=Path('attribution_new_rule_results'),help='Separate output folder')
    p.add_argument('--flush-every',type=int,default=20)
    run(p.parse_args())
