#!/usr/bin/env python3
"""Run a checkpointed CARESPM localization study. See README.md before full runs.

Examples:
  python run_attribution_simulations.py --config config_smoke.json --output smoke --resume
  python run_attribution_simulations.py --config config_full.json --output results --resume
  python run_attribution_simulations.py --config config_full.json --plan
  python run_attribution_simulations.py --config config_full.json --output results --summarize-only
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

# Set before TensorFlow import. Thread settings are also exposed in the config.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
import numpy as np

from study_core import (atomic_json,atomic_npz,build_baseline,case_specs,clean_json,
                        evaluate_case,fingerprint,load_npz,ScoreCalibrator,unit_specs,
                        validate_config,windows)
from checkpoint_store import Store,output_lock
from summarize_results import summarize

ROOT=Path(__file__).resolve().parent
LOG=logging.getLogger("carespm_study")


def load_config(path):
    with path.open(encoding="utf-8") as f:
        cfg=json.load(f)
    if "empirical" in cfg["families"]:
        for name in ("returns_csv","groups_csv"):
            filename=Path(cfg["empirical"][name]).expanduser()
            if not filename.is_absolute():
                filename=(path.parent/filename).resolve()
            if not filename.exists():
                raise FileNotFoundError(f"Supply {name}: {filename}")
            cfg["empirical"][name]=str(filename)
    validate_config(cfg)
    return cfg


def source_signature(config):
    files=["run_attribution_simulations.py","study_core.py","tf_engine.py","carespm_backbone.py",
           "checkpoint_store.py","summarize_results.py"]
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    empirical={}
    if "empirical" in config["families"]:
        for k in ("returns_csv","groups_csv"):
            empirical[k]=hashlib.sha256(Path(config["empirical"][k]).read_bytes()).hexdigest()
    return fingerprint({"config":config,"source":hashes,"empirical_data":empirical}),hashes,empirical


def plan(config):
    units=list(unit_specs(config))
    count=sum(sum(1 for _ in case_specs(config,u)) for u in units)
    per=len(list(case_specs(config,units[0])))
    result={"fitted_baseline_replicates":len(units),"episodes_total_including_controls":count,
            "episodes_per_fit":per,"replicates_per_family":config["replicates"],"families":config["families"],
            "attribution_methods":5+int(config["randomized_sanity"]),
            "epochs_per_fit":{"purification":config["fit"]["purify_epochs"] if config["fit"]["purify"] else 0,
                              "joint":config["fit"]["epochs"]},
            "p":config["p"],"input_length":config["past_len"],"forecast_horizon":config["horizon"],
            "raw_evidence_saved":config["save_raw"],
            "warning":"Synthetic families are newly specified DGPs, not the prior detection-table generators. Runtime and disk usage depend on the computer and settings; measure smoke/pilot runs first."}
    return result


def configure_logging(directory):
    LOG.setLevel(logging.INFO)
    fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream=logging.StreamHandler(sys.stdout);stream.setFormatter(fmt);LOG.addHandler(stream)
    file=logging.FileHandler(directory/"run.log",encoding="utf-8");file.setFormatter(fmt);LOG.addHandler(file)


def get_baseline(config,unit,directory):
    path=directory/"baseline.npz"
    metadata=directory/"baseline_metadata.json"
    if path.exists() and metadata.exists():
        base=load_npz(path)
        base["metadata"]=json.loads(metadata.read_text())
        return base
    base=build_baseline(config,unit)
    atomic_npz(path,**{k:v for k,v in base.items() if k!="metadata"})
    atomic_json(metadata,base["metadata"])
    return base


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config",type=Path,default=ROOT/"config_full.json")
    parser.add_argument("--output",type=Path,default=Path("attribution_results"))
    parser.add_argument("--resume",action="store_true",help="Resume compatible checkpoint; also valid for first run.")
    parser.add_argument("--plan",action="store_true",help="Print design size without loading TensorFlow or fitting.")
    parser.add_argument("--summarize-only",action="store_true",help="Regenerate CSVs and summaries from checkpoint.sqlite; no TensorFlow needed.")
    parser.add_argument("--max-new-cases",type=int,default=None,help="Stop safely after this many newly completed cases; config fingerprint is unchanged.")
    parser.add_argument("--fail-fast",action="store_true",help="Stop after first case/training error instead of logging and continuing.")
    parser.add_argument("--new-rule-only", action="store_true", help="Evaluate only the new two-channel rule using saved original checkpoints; no training.")
    parser.add_argument("--source", type=Path, default=None, help="Original completed output folder for --new-rule-only.")
    args=parser.parse_args(argv)
    if args.new_rule_only:
        if args.source is None:
            parser.error("--new-rule-only requires --source ORIGINAL_OUTPUT_FOLDER")
        from run_new_rule_only import run as run_new_rule
        if args.output == Path("attribution_results"):
            parser.error("For --new-rule-only, specify --output attribution_new_rule_results")
        return run_new_rule(argparse.Namespace(source=args.source, output=args.output, flush_every=20))
    config=load_config(args.config.resolve())
    design=plan(config)
    if args.plan:
        print(json.dumps(design,indent=2));return 0
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    signature,source_hashes,data_hashes=source_signature(config)
    all_units=list(unit_specs(config))
    all_cases=[case for unit in all_units for case in case_specs(config,unit)]
    with output_lock(output):
        configure_logging(output)
        store=Store(output)
        try:
            store.register(signature,all_units,all_cases,args.resume or args.summarize_only)
            if args.summarize_only:
                store.export();summarize(output,config,store)
                LOG.info("Regenerated CSVs and replication-level summaries.");return 0
            atomic_json(output/"config_used.json",config)
            atomic_json(output/"design_plan.json",design)
            source_copy=output/"source_snapshot";source_copy.mkdir(exist_ok=True)
            for name in source_hashes:
                shutil.copy2(ROOT/name,source_copy/name)
            atomic_json(output/"source_hashes.json",{"code":source_hashes,"empirical_data":data_hashes,"signature":signature})
            if store.counts()["complete"]==store.counts()["total"]:
                store.export();summarize(output,config,store)
                LOG.info("Study already complete; no simulations rerun.");return 0
            try:
                import tensorflow as tf
                from tf_engine import configure_tensorflow,fit_reference,predict_batched,AttributionEngine
            except ImportError as exc:
                raise RuntimeError("TensorFlow is required to run simulations. Install requirements.txt, then run config_smoke.json first.") from exc
            configure_tensorflow(config)
            env={"python":sys.version,"platform":platform.platform(),"tensorflow":tf.__version__,
                 "packages":{name:importlib.metadata.version(name) for name in ("numpy","pandas","scipy","scikit-learn")}}
            env_path=output/"environment.json"
            if env_path.exists():
                previous=json.loads(env_path.read_text())
                if previous.get("tensorflow")!=env["tensorflow"]:
                    raise RuntimeError("TensorFlow version changed since the saved run. Restore the original environment or use a new folder.")
            else:
                atomic_json(env_path,env)
            LOG.info("Design: %s",json.dumps(design))
            successes=0;errors=0
            try:
                for unit in all_units:
                    cases=list(case_specs(config,unit))
                    pending=[case for case in cases if store.status(case["case_id"])[0]!="complete"]
                    if not pending:
                        store.unit_status(unit["unit_id"],"complete");continue
                    pending=[case for case in pending if not (store.status(case["case_id"])[0]=="failed" and
                              store.status(case["case_id"])[1]>=config["runtime"]["max_attempts"])]
                    if not pending:
                        continue
                    if shutil.disk_usage(output).free < config["runtime"]["min_free_gb"]*1024**3:
                        raise OSError("Free disk space is below min_free_gb; free space and resume.")
                    modeldir=output/"models"/unit["unit_id"]
                    modeldir.mkdir(parents=True,exist_ok=True)
                    store.unit_status(unit["unit_id"],"fitting")
                    try:
                        base=get_baseline(config,unit,modeldir)
                        net,mu,std,nret=fit_reference(config,unit,base,modeldir,store.progress)
                        Xcal,Fcal,_=windows(base["cal"],config["past_len"],config["horizon"])
                        calibrator=ScoreCalibrator(config)
                        pred_cal=predict_batched(net,Xcal,config["fit"]["inference_batch_size"])
                        calibrator.fit(Xcal,Fcal,pred_cal)
                        engine=AttributionEngine(config,net,mu,std,unit)
                        atomic_npz(modeldir/"calibration_arrays.npz",mean_z=calibrator.mu,inv_cov_z=calibrator.inv_cov,
                                   med=calibrator.med,iqr=calibrator.iqr,prior_Z=calibrator.prior_Z,
                                   prior_S=np.array(calibrator.prior_S),calibration_scores=calibrator.cal_scores)
                        store.unit_status(unit["unit_id"],"evaluating")
                    except Exception:
                        error=traceback.format_exc();LOG.error("Fit failed: %s\n%s",unit["unit_id"],error)
                        store.unit_status(unit["unit_id"],"failed",error)
                        errors+=1
                        if args.fail_fast or errors>=config["runtime"]["stop_after_errors"]:
                            raise
                        tf.keras.backend.clear_session();gc.collect();continue
                    for case in pending:
                        store.begin(case["case_id"])
                        store.progress({"unit_id":unit["unit_id"],"phase":"case","case_id":case["case_id"]})
                        try:
                            raw=(output/"raw"/(case["case_id"]+".npz")) if config["save_raw"] else None
                            payload=evaluate_case(config,case,base,
                                lambda X:predict_batched(net,X,config["fit"]["inference_batch_size"]),engine,calibrator,raw)
                            payload["metadata"]["retained_fitting_windows"]=nret
                            store.complete(case["case_id"],payload)
                            successes+=1
                            counts=store.counts()
                            LOG.info("Completed %d/%d | %s | %.1fs",counts["complete"],counts["total"],case["case_id"],payload["metadata"]["case_seconds"])
                            if successes%config["runtime"]["export_every_cases"]==0:
                                store.export()
                            if args.max_new_cases is not None and successes>=args.max_new_cases:
                                LOG.info("Requested safe stop after %d new cases. Rerun with --resume to continue.",successes)
                                return 0
                        except KeyboardInterrupt:
                            raise
                        except Exception:
                            error=traceback.format_exc();store.fail(case["case_id"],error)
                            LOG.error("Case failed: %s\n%s",case["case_id"],error)
                            errors+=1
                            if args.fail_fast or errors>=config["runtime"]["stop_after_errors"]:
                                raise
                    is_complete=all(store.status(case["case_id"])[0]=="complete" for case in cases)
                    store.unit_status(unit["unit_id"],"complete" if is_complete else "incomplete")
                    store.export();summarize(output,config,store)
                    del net,engine,calibrator,pred_cal,base,Xcal,Fcal
                    tf.keras.backend.clear_session();gc.collect()
            except KeyboardInterrupt:
                LOG.warning("Interrupted. Completed cases and saved training epochs are preserved; use --resume.")
                return 130
            finally:
                # Also marks a unit complete after a safe stop on its last case.
                for unit in all_units:
                    if all(store.status(case["case_id"])[0]=="complete" for case in case_specs(config,unit)):
                        store.unit_status(unit["unit_id"],"complete")
                store.export();summarize(output,config,store)
            counts=store.counts()
            LOG.info("Final status: %s",counts)
            return 0 if counts["complete"]==counts["total"] else 2
        finally:
            store.progress()
            store.close()


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        LOG.exception("Study stopped: %s",exc)
        sys.exit(1)
