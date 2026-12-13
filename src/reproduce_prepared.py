"""Reproduce the revised benchmark from the portable prepared-input archive."""
import argparse, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from prepared_io import config,load_prepared,validate_reference
import run_targeted_finish as t
import run_ps_only_ablation as ab
import run_traditional_baselines as tb


def locked(d,sx,stat,dx,names,a,out,ds,ref):
    ft,va,te=[np.flatnonzero(d.split==s) for s in ('train','val','reserved')]
    audit=[];imp=[];ps=t.make_prior(d,sx,stat,ft,va,'gmm','recurrent',ds,a,audit,imp)
    th=t.threshold_for(d,ft,'gmm');g=t.Task(d,sx,stat,dx,names,ft,va,te,th,{'PS_gmm':ps},a,out,'gmm');g.dev['PS_gmm']=ps[g.dv//len(d.cells)]
    archive=json.loads((ref/'gmm/locked_models.json').read_text(encoding='utf8'))['models']
    arms=['full_tuned','direct_tuned','dynamic_tuned','lite_tuned','direct_cat','direct_xgb','direct_matched','dynamic_matched']
    manifest=pd.read_csv(ref/'gmm/feature_manifest.csv')
    for name in arms:
        m=archive[name];g.search(name,m['mode'],tuple(m['keys']),algo=m['algo'],specs=[m['config']],sub=m.get('sub'))
        if g.models[name]['cols']!=manifest.loc[manifest.model==name,'feature'].tolist():raise ValueError('Feature order mismatch: '+name)
    g.lock();ps[te]=t.prior_one(d,sx,ft,te,'gmm','recurrent',ds,a,0,'PS_gmm_reserved',audit,imp,stat)
    t.table(out/'prior_audit.csv',audit);t.table(out/'prior_importance.csv',imp)
    t.biology_report(d,sx,stat,ft,te,{'PS_gmm':ps},{'PS_gmm':('gmm','recurrent')},out)
    g.evaluate();t.prevalence_report(g,arms)
    # Verify named fitted models; selected_two_stage is not the published model.
    cols=['cohort','cell','model'];old=pd.read_csv(ref/'gmm/metrics.csv');new=pd.read_csv(out/'metrics.csv')
    old=old[old.model.isin(arms)];new=new[new.model.isin(arms)]
    x=old.merge(new,on=cols,suffixes=('_archive','_replay'),validate='one_to_one')
    if len(x)!=len(old) or len(x)!=len(new):raise ValueError('Missing evaluation rows')
    for c in ('n','positive'):
        if not x[c+'_archive'].eq(x[c+'_replay']).all():raise ValueError('Evaluation counts changed')
    for c in ('auc','ap'):x['delta_'+c]=x[c+'_replay']-x[c+'_archive']
    x.to_csv(out/'reproduction_check.csv',index=False)
    maxdiff=float(x[['delta_auc','delta_ap']].abs().max().max())
    t.save_json(out/'reproduction_status.json',dict(max_absolute_metric_difference=maxdiff,within_1e_5=maxdiff<=1e-5,published_model='lite_tuned'))
    print('Maximum metric difference:',maxdiff,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',default='reproduced_results');p.add_argument('--task',choices=['locked','full-grid','ablation','traditional'],default='locked');a=p.parse_args()
    d,sx,stat,dx,names,m=load_prepared(a.input);ds=m['dataset'];seed=m['seed'];cfg=config(seed)
    ref=validate_reference(d,sx,stat,dx,names,ds,seed)
    out=Path(a.output)/ds/f'seed_{seed}'/a.task/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    with threadpool_limits(limits=cfg.threads):
        if a.task=='locked':locked(d,sx,stat,dx,names,cfg,out,ds,ref)
        elif a.task=='full-grid':t.core(d,sx,stat,dx,names,cfg,out,ds)
        elif a.task=='ablation':ab.run_core(d,sx,stat,dx,names,cfg,out,ds,ref)
        else:tb.run(d,sx,stat,dx,names,cfg,out,ref)
    print('RESULTS:',out,flush=True)

if __name__=='__main__':main()
