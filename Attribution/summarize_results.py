"""Replication-level estimates, 95% t intervals, and paired attribution contrasts.

Overlapping windows NEVER serve as independent confidence-interval replicates.
Cases sharing a fitted model are averaged within unit before broad summaries.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def interval(x):
    a=np.asarray(x,dtype=float)
    a=a[np.isfinite(a)]
    n=len(a)
    if not n:
        return {"mean":np.nan,"ci_halfwidth":np.nan,"ci_low":np.nan,"ci_high":np.nan,"n_replicates":0}
    mean=float(a.mean())
    half=float(student_t.ppf(.975,n-1)*a.std(ddof=1)/math.sqrt(n)) if n>=2 else np.nan
    return {"mean":mean,"ci_halfwidth":half,"ci_low":mean-half,"ci_high":mean+half,"n_replicates":n}


def save_frame(path,frame):
    temp=path.with_name(path.name+".tmp")
    frame.to_csv(temp,index=False)
    os.replace(temp,path)


def long_summary(df,groupcols,metrics):
    rows=[]
    for key,group in df.groupby(groupcols,dropna=False,sort=True):
        key=key if isinstance(key,tuple) else (key,)
        label=dict(zip(groupcols,key))
        for metric in metrics:
            rows.append({**label,"metric":metric,**interval(group[metric])})
    return pd.DataFrame(rows)


def equal_family_interval(group,metric,required_families):
    stats=[]
    for family in required_families:
        values=group.loc[group.family==family,metric].dropna().to_numpy(float)
        if not len(values):
            return {"mean":np.nan,"ci_halfwidth":np.nan,"ci_low":np.nan,"ci_high":np.nan,
                    "n_families":len(required_families),"n_replicates":len(group),"complete_family_coverage":False}
        stats.append((float(values.mean()),float(values.var(ddof=1)/len(values)) if len(values)>1 else np.nan,len(values)))
    nf=len(stats)
    mean=sum(s[0] for s in stats)/nf
    variances=np.array([s[1] for s in stats])
    if np.isfinite(variances).all():
        varmean=variances.sum()/nf**2
        denom=sum(v*v/(s[2]-1) for v,s in zip(variances,stats))
        dfree=variances.sum()**2/denom if denom>0 else np.inf
        half=float(student_t.ppf(.975,dfree)*np.sqrt(varmean))
    else:
        half=np.nan
    return {"mean":mean,"ci_halfwidth":half,"ci_low":mean-half,"ci_high":mean+half,
            "n_families":nf,"n_replicates":sum(s[2] for s in stats),"complete_family_coverage":True}


def summarize(directory: Path,config: dict,store):
    file=directory/"simulation_results.csv"
    if not file.exists():
        return
    df=pd.read_csv(file)
    if df.empty:
        return
    df=df[df.anomaly!="none"].copy()
    if df.empty:
        return
    metrics=[x for x in ("MR","AMR","AveragePrecision","AttributionMass","ZeroVector") if x in df]
    metrics += [x for x in df if x.startswith("PrecisionAt") or x.startswith("RecallAt")]
    condition=["family","anomaly","group_size","layout","strength","scope","decision_rule","method"]
    save_frame(directory/"summary_by_condition.csv",long_summary(df,condition,metrics))
    complete_units=[r[0] for r in store.db.execute("SELECT unit_id FROM units WHERE status='complete'")]
    # Broad averages use complete design blocks, not whichever conditions finished first.
    complete=df[df.unit_id.isin(complete_units)]
    if complete.empty:
        return
    unitcols=["unit_id","family","replicate","anomaly","scope","decision_rule","method"]
    unitmeans=complete.groupby(unitcols,dropna=False)[metrics].mean().reset_index()
    save_frame(directory/"replicate_level_means.csv",unitmeans)
    save_frame(directory/"summary_by_anomaly.csv",long_summary(unitmeans,["family","anomaly","scope","decision_rule","method"],metrics))
    # Pool families equally; observations within one fitted unit remain a cluster.
    overall=[]
    for key,group in unitmeans.groupby(["anomaly","scope","decision_rule","method"],dropna=False):
        label=dict(zip(["anomaly","scope","decision_rule","method"],key))
        for metric in metrics:
            overall.append({**label,"metric":metric,**equal_family_interval(group,metric,config["families"])})
    save_frame(directory/"summary_equal_family.csv",pd.DataFrame(overall))
    # Paired differences computed on the same cases first, then averaged within fit.
    mergecols=["case_id","unit_id","family","replicate","anomaly","scope","decision_rule"]
    primary=complete[complete.method=="CARESPM"][mergecols+metrics]
    other=complete[complete.method!="CARESPM"][mergecols+["method"]+metrics]
    pairs=other.merge(primary,on=mergecols,suffixes=("_other","_carespm"),validate="many_to_one")
    for metric in metrics:
        pairs[metric]=pairs[metric+"_carespm"]-pairs[metric+"_other"]
    pu=pairs.groupby(["unit_id","family","replicate","anomaly","scope","decision_rule","method"],dropna=False)[metrics].mean().reset_index()
    paired=long_summary(pu,["family","anomaly","scope","decision_rule","method"],metrics)
    paired.rename(columns={"method":"comparator"},inplace=True)
    paired["contrast"]="CARESPM_minus_comparator"
    save_frame(directory/"paired_comparisons.csv",paired)
    # Episode detection remains visible beside conditional localization performance.
    dd=pd.read_csv(directory/"detection_results.csv")
    dd=dd[dd.unit_id.isin(complete_units)]
    dm=[x for x in ("EpisodeDetected","DetectionDelay","FirstDetectedForecastOnly","FPR","F1","Recall",
                   "PreEpisodeAnyAlert","AnyFalseAlert","FlagFraction") if x in dd]
    du=dd.groupby(["unit_id","family","replicate","anomaly","decision_rule"],dropna=False)[dm].mean().reset_index()
    save_frame(directory/"detection_summary.csv",long_summary(du,["family","anomaly","decision_rule"],dm))
    pooled_pairs=[]
    for key,group in pu.groupby(["anomaly","scope","decision_rule","method"],dropna=False):
        label=dict(zip(["anomaly","scope","decision_rule","comparator"],key))
        for metric in metrics:
            pooled_pairs.append({**label,"metric":metric,"contrast":"CARESPM_minus_comparator",
                                 **equal_family_interval(group,metric,config["families"])})
    save_frame(directory/"paired_equal_family.csv",pd.DataFrame(pooled_pairs))
    write_latex_summary(directory,pd.DataFrame(overall))


def write_latex_summary(directory,df):
    """A compact, generated attribution table; never substitutes illustrative values."""
    subset=df[(df.scope=="input_overlap")&(df.decision_rule=="none")&(df.metric=="AMR")]
    if subset.empty:
        return
    methods=[m for m in ["CARESPM","Departure_only","Sensitivity_only","Reconstruction_error",
                         "Randomized_CARESPM","Random_expected"] if m in subset.method.values]
    labels={"CARESPM":"CARESPM","Departure_only":"Departure only","Sensitivity_only":"Sensitivity only",
            "Reconstruction_error":"Reconstruction error","Randomized_CARESPM":"Randomized network","Random_expected":"Random expectation"}
    lines=[r"% Generated from complete design blocks. Do not present pilot/smoke output as final results.",
           r"\begin{table}[htbp]",r"\centering",r"\footnotesize",
           r"\caption{Chance-adjusted recovery of directly perturbed input variables. Entries are equal-family means $\pm$ approximate 95\% confidence-interval half-widths, computed from independent reference-fit replicates.}",
           r"\label{tab:attribution_recovery}",r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{l"+"c"*len(methods)+"}",r"\toprule",
           "Disturbance & "+" & ".join(labels[m] for m in methods)+r" \\",r"\midrule"]
    names={"mean_shift":"Mean shift","volatility":"Volatility change","trend":"Trend","jump_bursts":"Jump bursts"}
    for anomaly in ["mean_shift","volatility","trend","jump_bursts"]:
        if anomaly not in subset.anomaly.values:
            continue
        cells=[]
        for method in methods:
            row=subset[(subset.anomaly==anomaly)&(subset.method==method)]
            if row.empty or not np.isfinite(row.iloc[0]["mean"]):
                cells.append("--")
            else:
                r=row.iloc[0]
                cells.append(f"${r['mean']:.3f} \\pm {r['ci_halfwidth']:.3f}$" if np.isfinite(r['ci_halfwidth']) else f"${r['mean']:.3f}$")
        lines.append(names[anomaly]+" & "+" & ".join(cells)+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}%",r"}",r"\end{table}",""]
    path=directory/"attribution_summary.tex"
    temp=path.with_name(path.name+".tmp")
    temp.write_text("\n".join(lines),encoding="utf-8")
    os.replace(temp,path)
