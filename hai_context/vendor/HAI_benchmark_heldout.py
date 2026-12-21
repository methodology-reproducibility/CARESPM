#!/usr/bin/env python
"""CARESPM-only HAI comparison with a separate historical limit-calibration set.

Training and score-reference estimation use the same detector fit as before.
The previously unused external calibration tail is split into RAW disjoint
limit-calibration / validation blocks, per file. All decision rules use the
same fitted model, scores, labels and evaluated indices. No monitoring scores
or test performance metrics select the new limit. The original contaminated-
reference protocol is retained: it sources injections from labeled test
attacks and is NOT silently converted into clean calibration.

This is a new evaluation protocol. Use a NEW local output directory. It does
not guarantee nominal FPR, fix all model/source issues, or create a new causal
streaming scorer. See README.md for limitations and source preservation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback

if '--cpu' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import pandas as pd

from heldout_support import (
    RULES, Journal, array_sha256, atomic_json, confirm_manifest, file_sha256,
    json_safe, json_text, load_score_cache, safe_window_store_class,
    save_score_cache, score_description, select_predictions, single_writer,
    split_limit_validation,
)

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger('hai_heldout')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', required=True)
    p.add_argument('--train-dir')
    p.add_argument('--test-dir')
    p.add_argument('--train-glob')
    p.add_argument('--test-glob')
    p.add_argument('--test-files', nargs='+')
    p.add_argument('--out-dir', default='hai_results_heldout_comparison')
    p.add_argument('--protocol', choices=['phase2_clean','phase1_contaminated','both'], default='phase2_clean')
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--past-len', type=int, default=30)
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--alpha', type=float, default=.01)
    p.add_argument('--calibration-fraction', type=float, default=.20,
                   help='Historical outer tail already reserved by the original benchmark.')
    p.add_argument('--limit-fraction', type=float, default=.50,
                   help='Early fraction of each external calibration tail for fitting the limit; rest is audit-only.')
    p.add_argument('--startup-windows', type=int, default=0,
                   help='Prefix omitted from limit and audit summaries and test metrics, after FULL scoring. '
                        'Default 0 retains all legacy startup windows; changing it defines a separate evaluation scope.')
    p.add_argument('--phase1-contamination', type=float, default=.10)
    p.add_argument('--contamination-mode', choices=['blocks','random'], default='blocks')
    p.add_argument('--contamination-block-length', type=int, default=60)
    p.add_argument('--epochs-scale', type=float, default=1.0)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--max-rows-per-file', type=int)
    p.add_argument('--window-storage', choices=['ram','memmap'], default='memmap')
    p.add_argument('--scratch-dir', help='Local disk only; do not use an active cloud-sync folder.')
    p.add_argument('--input-placement', choices=['cpu','default'], default='cpu',
                   help='The original optional CPU eager-constant guard. default disables that private-API guard.')
    p.add_argument('--cpu-input-min-mib', type=float, default=64.0)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--fail-fast', action='store_true')
    p.add_argument('--max-new-units', type=int,
                   help='Stop after this many newly completed fit/test units, retaining resumable progress.')
    p.add_argument('--summarize-only', action='store_true')
    p.add_argument('--include', nargs='+', default=['CARESPM'], choices=['CARESPM'],
                   help='This diagnostic runner always compares all five CARESPM decision rules on shared scores.')
    a = p.parse_args(argv)
    for n in ['reps','past_len','horizon','stride','contamination_block_length']:
        if getattr(a, n) < 1:
            p.error(f'{n} must be positive.')
    for n in ['alpha','calibration_fraction','limit_fraction']:
        if not np.isfinite(getattr(a,n)) or not 0 < getattr(a,n) < 1:
            p.error(f'{n} must be in (0,1).')
    if not 0 <= a.phase1_contamination < 1:
        p.error('phase1_contamination must be in [0,1).')
    if not np.isfinite(a.epochs_scale) or a.epochs_scale <= 0:
        p.error('epochs_scale must be positive.')
    if a.startup_windows is not None and a.startup_windows < 0:
        p.error('startup_windows must be nonnegative.')
    if a.max_new_units is not None and a.max_new_units < 1:
        p.error('max_new_units must be positive.')
    return a


def run_signature(a, io, collection):
    import sklearn
    params = vars(a).copy()
    for k in ['out_dir','max_new_units','fail_fast','summarize_only']:
        params.pop(k, None)
    files = ['HAI_benchmark_heldout.py','CARESPM_heldout_threshold.py',
             '_hai_legacy_helpers.py','heldout_support.py']
    return {
        'protocol_version':'heldout_limit_comparison_v1',
        'parameters':params,
        'source_sha256':{f:file_sha256(ROOT/f) for f in files},
        'versions':{'python':sys.version.split()[0], 'numpy':np.__version__, 'pandas':pd.__version__,
                    'sklearn':sklearn.__version__, 'tensorflow':io.tf.__version__ if io.tf else None},
        'features':collection.feature_names,
        'dataset_files':[{'path':str(s.path.resolve()),'size':s.path.stat().st_size,
                          'mtime_ns':s.path.stat().st_mtime_ns,'rows':len(s.X)}
                         for s in collection.train_segments+collection.test_segments],
        'rules':RULES,
        'notes':['Data signatures use path/size/mtime, not full CSV content hashes.',
                 'alpha is passed identically to all threshold rules; rank retains rank_top_frac.',
                 'No calibration selection, trimming or tuning uses monitoring labels.',
                 'No change to uploaded architecture, losses, fit, score diagnostics or attribution.'],
    }


def unit_key(protocol, segment, seed):
    return json_text({'protocol':protocol, 'test_path':str(segment.path.resolve()), 'seed':seed})


def safe_arrays(io, store_cls, arrays, labels, a):
    # Scope opened by caller; returned arrays remain valid until that scope exits.
    return io.make_windows_segments(arrays, labels, a.past_len, a.horizon)


def score_historical_segments(model, segments, names, io, store_cls, a, warmup):
    pieces = []
    part_pieces = {}
    details = []
    for values, name in zip(segments, names):
        with store_cls(a.window_storage, a.scratch_dir):
            x,y,_,_ = io.make_windows_segments([values], None, a.past_len, a.horizon)
            if len(x) <= warmup:
                raise ValueError(f'Insufficient windows in {name} after startup exclusion.')
            # Full segment call preserves its within-segment lag and smoothing.
            scores, parts = model.decision_function(x,y,return_parts=True)
            scores = np.asarray(scores,dtype=float)
            if len(scores)!=len(x) or not np.isfinite(scores).all():
                raise ValueError(f'Nonfinite/misaligned historical scores: {name}')
            kept = scores[warmup:].copy()
            pieces.append(kept)
            for k,v in parts.items():
                v = np.asarray(v,dtype=float)
                if len(v)!=len(scores) or not np.isfinite(v).all():
                    raise ValueError(f'Invalid historical component {k}: {name}')
                part_pieces.setdefault(k,[]).append(v[warmup:].copy())
            details.append({'name':name, 'raw_rows':len(values), 'total_windows':len(x),
                            'startup_excluded':warmup,'retained_windows':len(kept),
                            'scores':score_description(kept),
                            'components':{k:score_description(np.asarray(v)[warmup:]) for k,v in parts.items()}})
    return np.concatenate(pieces), {k:np.concatenate(v) for k,v in part_pieces.items()}, details


def compute_unit(a, io, store_cls, cls, collection, segment, protocol, seed):
    """Fitting data and old detector fit call are unchanged; limit data are external."""
    io.set_global_seed(seed)
    rng = np.random.default_rng(seed+3919)
    clean = [s.X.copy() for s in collection.train_segments]
    names = [str(s.path.resolve()) for s in collection.train_segments]
    if protocol=='phase1_contaminated':
        attack_pool = np.concatenate([s.X[s.y==1] for s in collection.test_segments if np.any(s.y==1)])
        pairs = [io.contaminate_phase1(x,attack_pool,a.phase1_contamination,rng,
                                     a.contamination_mode,a.contamination_block_length) for x in clean]
        refs = [p[0] for p in pairs]
        ref_labels = [p[1] for p in pairs]
        del attack_pool,pairs
    else:
        refs=clean
        ref_labels=[np.zeros(len(x),dtype=int) for x in refs]
    observed = float(np.mean(np.concatenate(ref_labels)))
    fit_raw, cal_raw = io.split_segments_fit_calibration(refs,a.calibration_fraction)
    eligible = [(x,lab,name) for x,lab,name in zip(refs,ref_labels,names) if len(x)>=40]
    names = [v[2] for v in eligible]
    cal_labels = [v[1][len(f):] for v,f in zip(eligible,fit_raw)]
    if len(eligible)!=len(fit_raw):
        raise ValueError('Reference split metadata could not be aligned.')
    scaler = io.fit_common_scaler(np.concatenate(fit_raw,axis=0))
    fit = [scaler.transform(x).astype(np.float32) for x in fit_raw]
    cal = [scaler.transform(x).astype(np.float32) for x in cal_raw]
    test = scaler.transform(segment.X).astype(np.float32)
    dim = test.shape[1]
    io.clear_backend()
    # SAME model defaults; only optional post-alert network requests disabled.
    model = cls(a.past_len,a.horizon,dim,llm_enabled=False)
    warmup = int(a.startup_windows)
    limits, validation, cuts = split_limit_validation(cal,a.limit_fraction,a.past_len,a.horizon,warmup)
    labels_limit=[lab[:cut] for lab,cut in zip(cal_labels,cuts)]
    labels_valid=[lab[cut:] for lab,cut in zip(cal_labels,cuts)]
    sizes = {'NFitRows':int(sum(map(len,fit_raw))), 'NExternalCalibrationRows':int(sum(map(len,cal_raw))),
             'NLimitRows':int(sum(map(len,limits))), 'NValidationRows':int(sum(map(len,validation)))}
    del clean,refs,fit_raw,cal_raw,eligible,ref_labels
    gc.collect()
    fit_seconds=score_seconds=cal_seconds=0.0
    try:
        LOG.info('Fit %s %s seed=%s: requested epochs=%s, batch_size=64',
                 protocol,segment.path.name,seed,max(1,int(round(80*a.epochs_scale))))
        with store_cls(a.window_storage,a.scratch_dir):
            xp,yf,_,_=io.make_windows_segments(fit,None,a.past_len,a.horizon)
            started=time.perf_counter()
            model.fit(xp,yf,epochs=max(1,int(round(80*a.epochs_scale))),batch_size=64,verbose=0)
            fit_seconds=time.perf_counter()-started
        del fit,xp,yf
        gc.collect()
        LOG.info('Scoring independent historical limit and validation blocks (no refit).')
        started=time.perf_counter()
        limit_scores,limit_parts,limit_info=score_historical_segments(
            model,limits,[n+'::limit' for n in names],io,store_cls,a,warmup)
        valid_scores,valid_parts,valid_info=score_historical_segments(
            model,validation,[n+'::validation' for n in names],io,store_cls,a,warmup)
        model.set_heldout_calibration_scores(limit_scores,reference_name='external_historical_limit_blocks',
            segment_lengths=[x['retained_windows'] for x in limit_info],warmup_per_segment=warmup)
        cal_seconds=time.perf_counter()-started
        del limits,validation,cal
        gc.collect()
        LOG.info('Scoring evaluation sequence once for all decision rules: %s',segment.path.name)
        with store_cls(a.window_storage,a.scratch_dir):
            xp,yf,yw,idx=io.make_windows_segments([test],[segment.y],a.past_len,a.horizon)
            if len(xp)<=warmup:
                raise ValueError('Too few evaluation windows after startup exclusion.')
            started=time.perf_counter()
            scores,parts=model.decision_function(xp,yf,return_parts=True)
            score_seconds=time.perf_counter()-started
            data={'test_scores':np.asarray(scores,dtype=float), 'test_y':np.asarray(yw,dtype=int),
                  'test_end_idx':np.asarray(idx[0],dtype=int),
                  'internal_reference':np.array(model._fixed_calibration_scores,dtype=float,copy=True),
                  'limit_scores':limit_scores,'validation_scores':valid_scores}
            for prefix,values in [('limit',limit_parts),('validation',valid_parts),('test',parts)]:
                for name,arr in values.items():
                    data[prefix+'_part_'+name]=np.asarray(arr,dtype=float)
            for k,arr in data.items():
                if arr.ndim!=1 or not np.isfinite(arr).all():
                    raise ValueError(f'Nonfinite/malformed output vector: {k}')
            if len(scores)!=len(yw):
                raise ValueError('Test-score alignment failure.')
        # The exact state needed to replay score-only decisions. No untrained model
        # is ever passed to a function requiring network or calibration inference.
        state={k:getattr(model,k) for k in ['alpha','window_size','min_duration',
                                         'rank_top_frac','rank_min_duration','rank_dilate']}
        info={'decision_state':state, 'heldout_metadata':model._heldout_calibration_metadata,
              'startup_windows':warmup, 'limit_segments':limit_info, 'validation_segments':valid_info,
              'normalization':model.stats, 'score_weights':dict(model.weights),
              'configuration':model.get_configuration(),
              'legacy_static_limit':float(model.thresh_static),
              'fit_seconds':fit_seconds,'test_score_seconds':score_seconds,
              'historical_calibration_seconds':cal_seconds, 'sizes':sizes,
              'ObservedPhase1Contamination':observed,
              'ObservedLimitContamination':float(np.mean(np.concatenate(labels_limit))),
              'ObservedValidationContamination':float(np.mean(np.concatenate(labels_valid))),
              'NFeatures':dim,
              'RequestedEpochs':max(1,int(round(80*a.epochs_scale))),
              'RequestedTrainingBatchSize':64,
              'notes':['Uploaded fit code retains its own effective-batch-size overrides and purification cap.',
                       'Historical validation is audit-only: it never selects the limit.',
                       'Contaminated protocol uses the original injected reference blocks without label-based filtering.']}
        return data,info
    finally:
        io._release_detector(model)
        del model
        io.clear_backend()


def replay_model(cls, data, info):
    """Construct a SCORE-ONLY rule object, explicitly without a neural network."""
    obj=cls.__new__(cls)
    for k,v in info['decision_state'].items():
        setattr(obj,k,v)
    obj.network=None
    obj._heldout_calibration_scores=None
    obj._heldout_calibration_metadata={}
    obj.set_fixed_calibration_scores(data['internal_reference'])
    h=info['heldout_metadata']
    obj.set_heldout_calibration_scores(data['limit_scores'],reference_name=h['reference_name'],
        segment_lengths=h['segment_lengths'],warmup_per_segment=h['warmup_per_segment'])
    return obj


def make_rows(a,io,cls,data,info,segment,protocol,seed):
    model=replay_model(cls,data,info)
    scores=data['test_scores']
    labels=data['test_y']
    offset=int(info['startup_windows'])
    start=time.perf_counter()
    chosen=select_predictions(model,scores,a.alpha)
    decision_seconds=time.perf_counter()-start
    use=slice(offset,None)
    s=scores[use]; y=labels[use]
    if len(s)!=len(y) or len(s)<1:
        raise ValueError('Empty/misaligned metric scope.')
    score_hash=array_sha256(s); label_hash=array_sha256(y)
    index_hash=array_sha256(data['test_end_idx'][use])
    common={'ModelFamily':'TemporalDetector','Protocol':protocol,'TestFile':segment.path.name,
            'TestPath':str(segment.path.resolve()),'Seed':seed,
            'PastLen':a.past_len,'Horizon':a.horizon,'Alpha':a.alpha,
            'Phase1Contamination':a.phase1_contamination if protocol=='phase1_contaminated' else 0.0,
            'ObservedPhase1Contamination':info['ObservedPhase1Contamination'],
            'ObservedLimitContamination':info['ObservedLimitContamination'],
            'ObservedValidationContamination':info['ObservedValidationContamination'],
            'NFeatures':info['NFeatures'],**info['sizes'],'NEvalWindows':len(y),
            'NStartupExcluded':offset,'AttackRate':float(y.mean()),
            'ScoresSHA256':score_hash,'LabelsSHA256':label_hash,'IndicesSHA256':index_hash,
            'Implementation':'CARESPM_heldout_threshold.CARESPM',
            'RequestedEpochs':info['RequestedEpochs'],'RequestedTrainingBatchSize':64,
            'ModelAlpha':info['decision_state']['alpha'],
            'FitSeconds':info['fit_seconds'],'TestScoreSeconds':info['test_score_seconds'],
            'LimitCalibrationAndAuditSeconds':info['historical_calibration_seconds'],
            'DecisionSecondsAllRules':decision_seconds,
            # Shared work is identical in each row; not incremental end-to-end cost.
            'Runtime':info['fit_seconds']+info['test_score_seconds']+info['historical_calibration_seconds']+decision_seconds,
            'CacheRestored':bool(info.get('cache_restored',False))}
    rows=[]
    diagnostic_rules=[]
    arrays={'test_scores':scores, 'test_y':labels, 'test_end_idx':data['test_end_idx']}
    for rule,(pred,meta) in chosen.items():
        pred=np.asarray(pred,dtype=int)
        if len(pred)!=len(scores):
            raise ValueError('Decision length does not match shared scores.')
        metrics=io.compute_metrics(y,pred[use],s)
        events=io.event_metrics(y,pred[use])
        row={**common,**metrics,**events,'Model':RULES[rule],'DecisionPath':rule,
             'ThresholdUsed':float(meta['threshold_used']),
             'CalibrationN':int(meta.get('calibration_n',0)),
             'QuantileUsed':float(meta.get('quantile_used',float('nan'))),
             'FallbackReason':''}
        rows.append(row)
        arrays['pred_'+rule]=pred
        if 'threshold_series' in meta:
            arrays['threshold_'+rule]=np.asarray(meta['threshold_series'],dtype=float)
        d={'Model':RULES[rule],'ThresholdUsed':row['ThresholdUsed'],
           'CalibrationN':row['CalibrationN'],'QuantileUsed':row['QuantileUsed'],
           'TestFPR':metrics['FPR'],'TestRecall':metrics['Recall'],
           'TestRawExceedanceRate':float(np.mean(scores>float(meta['threshold_used'])))
                if rule in ('fixed_threshold','heldout_fixed_threshold') else None,
           'ValidationRawExceedanceRate':None,'LimitRawExceedanceRate':None}
        if rule in ('fixed_threshold','heldout_fixed_threshold'):
            h=float(meta['threshold_used'])
            d['ValidationRawExceedanceRate']=float(np.mean(data['validation_scores']>h))
            d['LimitRawExceedanceRate']=float(np.mean(data['limit_scores']>h))
            d['InternalReferenceRawExceedanceRate']=float(np.mean(data['internal_reference']>h))
            if rule=='heldout_fixed_threshold':
                LOG.info('Held-out h=%.6g | limit exceedance=%.3f | independent historical validation exceedance=%.3f | test FPR=%.3f',
                         h,d['LimitRawExceedanceRate'],d['ValidationRawExceedanceRate'],metrics['FPR'])
                if protocol=='phase2_clean' and d['ValidationRawExceedanceRate']>a.alpha:
                    LOG.warning('Historical validation exceedance exceeds alpha. Audit only: no automatic retuning.')
        diagnostic_rules.append(d)
    diagnostic={'Protocol':protocol,'TestFile':segment.path.name,'Seed':seed,
                'StartupWindows':offset,
                'ValidationInterpretation':'no-injection historical check' if protocol=='phase2_clean'
                    else 'contaminated historical alert rate, not a clean null FPR',
                'ObservedLimitContamination':info['ObservedLimitContamination'],
                'ObservedValidationContamination':info['ObservedValidationContamination'],
                'InternalP99':score_description(data['internal_reference'])['p99'],
                'HeldoutP99':score_description(data['limit_scores'])['p99'],
                'ValidationP99':score_description(data['validation_scores'])['p99'],
                'rules':diagnostic_rules}
    return rows,diagnostic,arrays


def main(argv=None):
    a=parse_args(argv)
    out=Path(a.out_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(out/'run.log',encoding='utf-8')])
    # Avoid importing TensorFlow when only exporting an existing journal.
    with single_writer(out):
        if a.summarize_only:
            manifest=out/'run_manifest.json'
            if not manifest.exists() or not (out/'checkpoint.sqlite').exists():
                raise RuntimeError('No completed/partial held-out run is available to summarize.')
            plan=json.loads((out/'design_plan.json').read_text())
            j=Journal(out/'checkpoint.sqlite')
            try:
                state=j.export(out,plan['planned_fits'])
            finally:
                j.close()
            print(json.dumps(state,indent=2)); return 0
        import _hai_legacy_helpers as io
        if io.tf is None:
            raise RuntimeError('TensorFlow is required for neural inference/training. Run in your original research environment.')
        from CARESPM_heldout_threshold import CARESPM
        collection=io.load_hai_collection(Path(a.data_root),Path(a.train_dir) if a.train_dir else None,
            Path(a.test_dir) if a.test_dir else None,stride=a.stride,max_rows_per_file=a.max_rows_per_file,
            train_glob=a.train_glob,test_glob=a.test_glob)
        selected=collection.test_segments
        if a.test_files:
            wanted=set(a.test_files)
            selected=[s for s in selected if s.path.name in wanted or str(s.path) in wanted or str(s.path.resolve()) in wanted]
            if not selected:
                raise ValueError('No --test-files matched.')
        protocols=['phase2_clean','phase1_contaminated'] if a.protocol=='both' else [a.protocol]
        plan=[(protocol,s,seed) for protocol in protocols for s in selected for seed in range(a.reps)]
        signature=confirm_manifest(out,run_signature(a,io,collection))
        atomic_json(out/'design_plan.json',{'planned_fits':len(plan),'rules':RULES,
            'units':[json.loads(unit_key(p,s,k)) for p,s,k in plan]})
        j=Journal(out/'checkpoint.sqlite'); done=j.completed()
        store_cls=safe_window_store_class(io)
        new_count=0
        try:
            with io.large_numpy_inputs_on_cpu(a.input_placement,a.cpu_input_min_mib):
                for protocol,segment,seed in plan:
                    key=unit_key(protocol,segment,seed)
                    if key in done:
                        LOG.info('Skip completed: %s %s seed=%s',protocol,segment.path.name,seed); continue
                    digest=hashlib.sha256(key.encode()).hexdigest()[:24]
                    cache=out/'_score_cache'/f'{digest}.npz'
                    try:
                        restored=False
                        if cache.exists():
                            try:
                                data,info=load_score_cache(cache,signature,key)
                                restored=True
                                LOG.info('Restored complete score/reference cache: %s',cache.name)
                            except Exception as exc:
                                LOG.warning('Cache rejected; reconstructing data and fitting this unit again: %s',exc)
                        if not restored:
                            data,info=compute_unit(a,io,store_cls,CARESPM,collection,segment,protocol,seed)
                            info.update({'signature':signature,'unit_key':key})
                            save_score_cache(cache,data,info)
                        info['cache_restored']=restored
                        rows,diagnostic,decisions=make_rows(a,io,CARESPM,data,info,segment,protocol,seed)
                        # Store detailed score and component distributions alongside CSV summaries.
                        details={**diagnostic,'limit_segments':info['limit_segments'],
                                 'validation_segments':info['validation_segments'],
                                 'legacy_static_limit':info['legacy_static_limit'],
                                 'normalization':info['normalization'],'score_weights':info['score_weights'],
                                 'scores_sha256':rows[0]['ScoresSHA256'],'labels_sha256':rows[0]['LabelsSHA256'],
                                 'test_components':{k:score_description(v) for k,v in data.items() if k.startswith('test_part_')}}
                        atomic_json(out/'diagnostics'/f'{digest}.json',details)
                        # Decisions use a separate integrity-protected archive; not an input cache.
                        save_score_cache(out/'decisions'/f'{digest}.npz',decisions,
                                         {'signature':signature,'unit_key':key,'archive_role':'decisions'})
                        j.store(key,rows,diagnostic); done.add(key); new_count+=1
                        LOG.info('Saved all five rules together: %s %s seed=%s',protocol,segment.path.name,seed)
                    except Exception:
                        message=traceback.format_exc(); LOG.error(message); j.fail(key,message)
                        if a.fail_fast:
                            raise
                    try:
                        state=j.export(out,len(plan)); LOG.info('Progress: %s',state)
                    except PermissionError:
                        LOG.warning('CSV export is locked; database remains current. Close Excel and resume/export later.')
                    if a.max_new_units is not None and new_count>=a.max_new_units:
                        LOG.info('Reached --max-new-units. Repeat the same command to resume.'); break
                    gc.collect()
        except KeyboardInterrupt:
            LOG.warning('Interrupted. Completed units remain committed; incomplete training restarts on resume.')
            return 130
        finally:
            try:
                state=j.export(out,len(plan))
            finally:
                j.close()
        LOG.info('Final progress: %s',state)
        return 0 if state['finished_without_failures'] else 2


if __name__=='__main__':
    raise SystemExit(main())
