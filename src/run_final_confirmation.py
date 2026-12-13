"""Frozen internal confirmation of 5hmC2Stage. Core AP selects only on development.
Previously inspected reserved splits are repeated internal evaluations, not new independent cohorts.
Historical membership is reporting-only. No test labels enter fitting or parameter choice.
"""
import argparse, gc, json, time, traceback, zipfile
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits
from run_wig_next_round import load_pbmc, load_brain, threshold, states, metric, require, save_json, table
from run_expansion_round import ModelRun, PriorFactory, report, row_ids, common_dynamic, raw_context
from expansion_data import prepare_raw, common_static, WINDOW_NAMES, block_map, fingerprint
from bio_features import fasta_features
from wig_features import discover_cpg_islands, cpg_island_features

# Same LGB search space for all three families; fixed tie break by grid order.
# Stage 1 frozen recurrent; all raw scores evaluated under unchanged train-fitted GMM endpoint.
def grid(a):
    return [(a.rounds,'sqrt',0),(a.rounds*2,'sqrt',0),(a.rounds,'sqrt',1),(a.rounds,'natural',0)] if not a.fixed_only else [(a.rounds,'sqrt',0)]

def fit(r,name,ft,ps,mode,spec,algo='lgb',shap=False,train_threshold=None):
    rounds,policy,config=spec;old=r.a.rounds;r.a.rounds=rounds
    try:
        pred=r.fit_model(name,ft,ps,mode,algo=algo,policy=policy,config=config,shap=shap,train_threshold=train_threshold);r.rows[-1]['rounds']=rounds;table(r.out/'model_trials.csv',r.rows);return pred
    finally:r.a.rounds=old

def primary_ap(q,name):
    v=q[q.clear & q.core];return metric(v.y_true,v[name])['ap']

def stage1_score(pf,ps,ft,te,tag):
    # Recreate the deterministic outer-training prior after the development-only lock.
    ratio='1' if pf.ds=='Brain' else '5';q=ps['PS_recurrent'].copy();q[te]=pf.train_predict(ft,te,ft,'recurrent',ratio,tag,0)
    for x in pf.audit:
        if x.get('tag')==tag and x.get('fold')=='development_core_target':x['fold']='reserved_core_target'
    table(pf.out/'prior_audit.csv',pf.audit)
    return {'PS_recurrent':q}

def pr_and_calibration(dev,test,models,out):
    dv=dev[dev.clear];tv=test[test.clear];rows=[];curves=[];bins=[]
    for m in models:
        p=np.clip(dv[m].to_numpy(float),1e-6,1-1e-6);u=np.clip(tv[m].to_numpy(float),1e-6,1-1e-6)
        if dv.y_true.nunique()!=2:continue
        cal=LogisticRegression(C=1e6,max_iter=500).fit(logit(p)[:,None],dv.y_true.astype(int));v=cal.predict_proba(logit(u)[:,None])[:,1]
        test.loc[tv.index,m+'_calibrated']=v
        for name,y,score in [('uncalibrated',tv.y_true,u),('development_platt',tv.y_true,v)]:
            rows.append(dict(model=m,method=name,n=len(y),brier=brier_score_loss(y,score),logloss=log_loss(y,score,labels=[0,1]),intercept=float(cal.intercept_[0]),slope=float(cal.coef_[0,0])))
            b=np.minimum((score*10).astype(int),9)
            for j in range(10):
                k=b==j
                if k.any():bins.append(dict(model=m,method=name,bin=j,n=int(k.sum()),mean_score=score[k].mean(),observed_rate=np.asarray(y)[k].mean()))
        for cohort,w in [('core',tv),('historical',tv[tv.historical]),('other_core',tv[~tv.historical])]:
            for cell,z in [('ALL',w),*w.groupby('cell_type',sort=False)]:
                if z.y_true.nunique()!=2:continue
                pp,rr,_=precision_recall_curve(z.y_true,z[m]);ff,tt,_=roc_curve(z.y_true,z[m]);
                for curve,x,y in [('PR',rr,pp),('ROC',ff,tt)]:
                    ii=np.unique(np.linspace(0,len(x)-1,min(len(x),1000)).astype(int));curves.extend(dict(cohort=cohort,cell=cell,model=m,curve=curve,x=x[i],y=y[i]) for i in ii)
    table(out/'calibration.csv',rows);table(out/'calibration_bins.csv',bins);table(out/'curves_plot_points.csv',curves)

def finish(r,contrasts):
    r.q.to_csv(r.out/'reserved_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    report(r.q,r.models,contrasts,r.out,r.a)
    p=r.out/'paired_development_intervals.csv'
    if p.exists():p.rename(r.out/'paired_reserved_intervals.csv')

def core_confirmation(d,sx,stat,dx,names,a,out,ds):
    out.mkdir(exist_ok=True);n=len(d.sites);ft=np.flatnonzero(d.split=='train');va=np.flatnonzero(d.split=='val');te=np.flatnonzero(d.split=='reserved')
    require(len(ft)>0 and len(va)>0 and len(te)>0,'Missing core partition')
    for part in ('train','val','reserved'):require(not set(d.g[d.split==part])&set(d.g[d.split!=part]),'Core partition overlap')
    devout=out/'development';devout.mkdir();r=ModelRun(d,sx,stat,dx,names,ft,va,n,a,devout,ds)
    pf=PriorFactory(d,sx,stat,n,a,devout,ds);ps=pf.get(ft,va,ft,'locked_recurrent');cache={};selection=[]
    def devfit(name,mode,p,spec,algo='lgb'):
        key=(mode,bool(p),tuple(spec),algo)
        if key not in cache:cache[key]=name;fit(r,name,ft,p,mode,spec,algo)
        return cache[key]
    families={'compressed':('dynamic',ps),'direct':('direct',{}),'dynamic':('dynamic',{})};locked={}
    for name,(mode,p) in families.items():
        scores=[]
        for j,spec in enumerate(grid(a)):
            m=devfit(f'{name}_grid{j}',mode,p,spec);ap=primary_ap(r.q,m);scores.append(ap);selection.append(dict(family=name,model=m,rounds=spec[0],policy=spec[1],config=spec[2],development_full_ap=ap))
        require(np.isfinite(scores).any(),'No finite development AP');locked[name]=grid(a)[int(np.nanargmax(scores))]
    # Cat/XGB: same number of depth candidates, natural training; no historical subgroup tuning.
    for algo in ('cat','xgb'):
        specs=[(a.rounds,'natural',0),(a.rounds,'natural',1)] if not a.fixed_only else [(a.rounds,'natural',1 if ds=='Brain' else 0)]
        scores=[]
        for j,spec in enumerate(specs):
            m=devfit(f'{algo}_grid{j}','direct',{},spec,algo);ap=primary_ap(r.q,m);scores.append(ap);selection.append(dict(family=algo,model=m,rounds=spec[0],policy=spec[1],config=spec[2],development_full_ap=ap))
        require(np.isfinite(scores).any(),'No finite baseline AP');locked[algo]=specs[int(np.nanargmax(scores))]
    s=locked['compressed'];specs={
        'two_stage_compressed':('dynamic',True,s,'lgb'),
        'compressed_fixed_reference':('dynamic',True,(a.rounds,'sqrt',0),'lgb'),
        'compressed_no_interactions':('dynamic_ps_only',True,s,'lgb'),
        'two_stage_full':('full',True,s,'lgb'),
        'direct_matched':('direct',False,s,'lgb'),
        'direct_tuned':('direct',False,locked['direct'],'lgb'),
        'dynamic_matched':('dynamic',False,s,'lgb'),
        'dynamic_tuned':('dynamic',False,locked['dynamic'],'lgb'),
        'direct_cat':('direct',False,locked['cat'],'cat'),
        'direct_xgb':('direct',False,locked['xgb'],'xgb')}
    table(devout/'selection_grid.csv',selection);save_json(out/'locked_models.json',{'criterion':'full paired clear-state development AP; historical membership not used','stage1':'recurrent; 5-fold OOF by default; negative:positive 1 Brain / 5 PBMC','primary':'two_stage_compressed','models':specs})
    for name,(mode,uses,spec,algo) in specs.items():r.q[name]=r.q[devfit('cal_'+name,mode,ps if uses else {},spec,algo)].copy()
    # The model lock is committed before any reserved prediction/metric-based comparison.
    print('LOCKED',ds,a.seed,locked,flush=True)
    r.q.to_csv(devout/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    qdev=r.q[['clear','core','historical','y_true',*specs]].copy();del r;gc.collect()
    pout=out/'reserved';pout.mkdir();pf.out=pout;ps_test=stage1_score(pf,ps,ft,te,'reserved_scoring');np.savez_compressed(out/'stage1_recurrent_scores.npz',PS=ps_test['PS_recurrent'],split=d.split.astype(str))
    rr=ModelRun(d,sx,stat,dx,names,ft,te,n,a,pout,ds);rr.add('prior_recurrent',ps_test['PS_recurrent'][rr.score//len(d.cells)],dict(algorithm='catboost_prior',mode='prior_only'))
    done={}
    for name,(mode,uses,spec,algo) in specs.items():
        key=(mode,uses,tuple(spec),algo)
        if key not in done:done[key]=name;fit(rr,name,ft,ps_test if uses else {},mode,spec,algo,shap=name in ('two_stage_compressed','direct_matched'))
        else:
            original=next(x for x in rr.rows if x['model']==done[key]);info={k:v for k,v in original.items() if k not in ('model','auc','ap','fit_predict_seconds')};info['duplicate_of']=done[key];rr.add(name,rr.q[done[key]].to_numpy().copy(),info)
    pr_and_calibration(qdev,rr.q,['two_stage_compressed','direct_matched','direct_tuned','dynamic_matched','direct_cat','direct_xgb'],pout)
    finish(rr,[('two_stage_compressed',x) for x in ('direct_matched','direct_tuned','dynamic_matched','dynamic_tuned','two_stage_full','compressed_no_interactions','direct_cat','direct_xgb')]);del rr,qdev;gc.collect()
    # A fixed secondary endpoint. Train-only nonzero Q75; keep GMM-trained Stage 1 unchanged.
    # Scores and denominators are reported separately; no alternative endpoint selection.
    if not a.skip_q75:
        t,ta=threshold(d,ft);q75=np.array([z['nonzero_q75'] for z in ta]);od=out/'strong_signal_q75';od.mkdir();hi,cl=states(d.h,q75);tr=row_ids(d,ft,cl)
        if not np.isfinite(q75).all() or np.unique(hi.ravel()[tr]).size<2:
            save_json(od/'status.json',{'stage':'skipped','reason':'No eligible two-class training task at fixed Q75'})
        else:
            rq=ModelRun(d,sx,stat,dx,names,ft,te,n,a,od,ds);rq.t=q75;rq.high=hi;rq.clear=cl;rq.y=hi.astype(np.int8).ravel();rq.q['clear']=cl.ravel()[rq.score];rq.q['y_true']=np.where(rq.q.clear,rq.y[rq.score],np.nan);rq.q.drop(columns='cell_frequency',inplace=True);rq.models=[];table(od/'q75_thresholds.csv',[dict(cell=c,threshold=x) for c,x in zip(d.cells,q75)])
            for nm,mode,p in [('two_stage_compressed','dynamic',ps_test),('direct_matched','direct',{}),('dynamic_matched','dynamic',{})]:fit(rq,nm,ft,p,mode,s)
            finish(rq,[('two_stage_compressed','direct_matched'),('two_stage_compressed','dynamic_matched')]);save_json(od/'status.json',{'stage':'complete','endpoint':'observed zero versus > train nonzero Q75; GMM PS retained; not primary endpoint'});del rq;gc.collect()


def region_confirmation(d,sx,stat,dx,names,ncore,a,out,ds):
    """Confirm the fixed seed-42 expansion protocol on newly sampled reserved-region blocks."""
    out.mkdir(exist_ok=True);ids=np.arange(len(d.sites));ft=np.flatnonzero((d.split=='train')&(ids<ncore));te=np.flatnonzero(d.split=='reserved');isle=np.flatnonzero((d.split=='train')&(ids>=ncore)&(d.cpg_region=='island')&(np.isfinite(d.h).sum(1)>=3));outside=np.flatnonzero((d.split=='train')&(ids>=ncore)&(d.cpg_region!='island')&(np.isfinite(d.h).sum(1)>=1));fr=np.sort(np.r_[ft,isle,outside]);require(not set(d.g[fr])&set(d.g[te]),'Regional reserved overlap');require((ids[te]>=ncore).any(),'No new reserved-region sites')
    save_json(out/'locked_models.json',{'training':'fixed previous expansion recipe','lgb':[a.rounds,'sqrt',0],'note':'new reserved non-island sample; internal validation on same source tracks; original core and novel supervision differ in minimum measured types'})
    r=ModelRun(d,sx,stat,dx,names,ft,te,ncore,a,out,ds);pf=PriorFactory(d,sx,stat,ncore,a,out,ds);p0=pf.get(ft,te,ft,'core');p=pf.get(fr,te,ft,'expanded');s=(a.rounds,'sqrt',0)
    table(out/'training_cohorts.csv',[dict(cohort=nm,sites=len(z),rows=len(row_ids(d,z,r.clear)),blocks=len(np.unique(d.g[z]))) for nm,z in [('core',ft),('expanded',fr)]])
    fit(r,'core_compressed',ft,p0,'dynamic',s);fit(r,'core_direct',ft,{},'direct',s);fit(r,'regional_expanded_compressed',fr,p,'dynamic',s,shap=True);fit(r,'regional_expanded_direct',fr,{},'direct',s);fit(r,'regional_expanded_dynamic',fr,{},'dynamic',s)
    for alg in ('cat','xgb'):fit(r,'regional_direct_'+alg,fr,{},'direct',(a.rounds,'natural',1 if ds=='Brain' else 0),alg)
    for x in pf.audit:
        if x.get('fold')=='development_core_target':x['fold']='reserved_core_target'
    table(out/'prior_audit.csv',pf.audit);finish(r,[('regional_expanded_compressed',x) for x in ('core_compressed','regional_expanded_direct','regional_expanded_dynamic','regional_direct_cat','regional_direct_xgb')]+[('regional_expanded_direct','core_direct')])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--seeds',nargs='+',type=int,choices=[42,43,44],default=[42,43,44]);p.add_argument('--threads',type=int,default=4);p.add_argument('--folds',type=int,default=5);p.add_argument('--prior-iters',type=int,default=180);p.add_argument('--rounds',type=int,default=350);p.add_argument('--bootstrap',type=int,default=500);p.add_argument('--fixed-only',action='store_true');p.add_argument('--skip-q75',action='store_true');p.add_argument('--skip-region',action='store_true');p.add_argument('--region-holdout',type=int,default=8000);p.add_argument('--cache-dir');p.add_argument('--include-predictions',action='store_true');p.add_argument('--extra-island',type=int,default=60000);p.add_argument('--per-region',type=int,default=20000);p.add_argument('--min-mc-types',type=int,default=3)
    for x in ('pbmc-features','pbmc-wide','brain-fasta','pbmc-fasta','brain-gtf','pbmc-gtf','brain-wig-dir','pbmc-wig-dir','brain-cpg-islands','pbmc-cpg-islands'):p.add_argument('--'+x)
    a=p.parse_args();require(a.folds>=2 and min(a.threads,a.prior_iters,a.rounds,a.bootstrap)>0 and len(set(a.seeds))==len(a.seeds),'Invalid configuration');root=Path(a.root).resolve();cache=Path(a.cache_dir) if a.cache_dir else root/'revision_results/expansion_track_cache';cache=cache if cache.is_absolute() else root/cache;out=root/'revision_results/final_confirmation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);save_json(out/'settings.json',vars(a));status={};print('OUTPUT',out,flush=True)
    for ds in (['Brain','PBMC'] if a.dataset=='both' else [a.dataset]):
        for seed in a.seeds:
            ar=SimpleNamespace(**vars(a),seed=seed,score_reserved=True);region=(seed==42 and not a.skip_region);ar.extra_island=ar.extra_island if region else 0;ar.per_region=ar.per_region if region else 0;ar.region_holdout=ar.region_holdout if region else 0
            dest=out/ds/f'seed_{seed}';dest.mkdir(parents=True);key=f'{ds}/{seed}';s={};status[key]=s
            try:
                with threadpool_limits(limits=a.threads):
                    d=(load_pbmc if ds=='PBMC' else load_brain)(root,ar,dest);d.sites=d.sites.reset_index(drop=True);d.g=np.asarray(d.g).astype(str);d.split=np.asarray(d.split).astype(str);nc=len(d.sites);block_map(d);require(d.historical.any(),'Historical cohort missing; check archived source files');d.sites.assign(block=d.g,split=d.split,historical=d.historical).to_csv(dest/'core_split.csv.gz',index=False)
                    def path(v,default):
                        z=Path(v or default);return z if z.is_absolute() else root/z
                    fa=path(ar.brain_fasta if ds=='Brain' else ar.pbmc_fasta,'data/GRCm38.fa' if ds=='Brain' else 'data/hg38.fa');gtf=path(ar.brain_gtf if ds=='Brain' else ar.pbmc_gtf,'data/gencode.vM25.annotation.gtf' if ds=='Brain' else 'data/gencode.v49.annotation.gtf');cp=discover_cpg_islands(root,ds,ar.brain_cpg_islands if ds=='Brain' else ar.pbmc_cpg_islands);save_json(dest/'reference_assets.json',dict(fasta=fingerprint(fa),gtf=fingerprint(gtf) if gtf.is_file() else str(gtf),islands=fingerprint(cp)))
                    sites,extra,mc,hm,arr,islands=prepare_raw(root,ds,d,fa,cp,ar,dest,cache/ds);s['tracks']='complete';save_json(out/'status.json',status)
                    ld=dest/'core_confirmation';ld.mkdir();f=fasta_features(d.sites,fa,ld);cf,ca=cpg_island_features(d.sites,cp,ld);d.cpg_region=ca.cpg_region.to_numpy(object);require((d.cpg_region=='island').all(),'Core island mismatch');stat=d.sx.columns.tolist()+f.columns.tolist()+cf.columns.tolist();sx=np.concatenate([d.sx.to_numpy(np.float32),f.to_numpy(np.float32),cf.to_numpy(np.float32)],axis=1);require(len(stat)==len(set(stat)),'Duplicate static inputs');rc,rn=raw_context(mc[:nc]);dx=np.concatenate([d.dx,rc,arr[:nc]],axis=2);names=d.dynamic.copy()+rn+WINDOW_NAMES;core_confirmation(d,sx,stat,dx,names,ar,ld,ds);s['core']='complete';del f,cf,sx,dx,rc;gc.collect();save_json(out/'status.json',status)
                    if region:
                        ed=dest/'regional_confirmation';ed.mkdir();require(gtf.is_file(),f'Missing GTF {gtf}');sx,stat,reg,multi=common_static(sites,fa,gtf,islands,ed);require(np.array_equal(reg[nc:],extra.region.to_numpy()),'Novel region mismatch');del multi
                        h=np.where(np.isfinite(mc),hm,np.nan);h[:nc]=d.h;ok=np.isfinite(mc);ok[:nc]=d.input_ok;dc=SimpleNamespace(sites=sites,cells=d.cells,g=np.r_[d.g,extra.block.astype(str).to_numpy()],split=np.r_[d.split,extra.split.astype(str).to_numpy()],historical=np.r_[d.historical,np.zeros(len(extra),bool)],center=mc,h=h,input_ok=ok,cpg_region=reg);del d,hm;gc.collect();dx,names=common_dynamic(mc,arr);del arr;region_confirmation(dc,sx,stat,dx,names,nc,ar,ed,ds);s['regional']='complete';del dc,dx,sx,mc;gc.collect()
                    else:del d,mc,hm,arr;gc.collect()
                s['stage']='complete'
            except Exception as e:s['stage']='blocked';s['error']=str(e);(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',key,str(e),flush=True);gc.collect()
            finally:save_json(out/'status.json',status)
    rows=[]
    for ds in ('Brain','PBMC'):
        for seed in a.seeds:
            for task,rel in [('primary','core_confirmation/reserved'),('strong_signal_q75','core_confirmation/strong_signal_q75'),('region','regional_confirmation')]:
                f=out/ds/f'seed_{seed}'/rel/'metrics.csv'
                if f.is_file():rows.append(pd.read_csv(f).assign(dataset=ds,seed=seed,task=task))
    if rows:
        df=pd.concat(rows,ignore_index=True);df.to_csv(out/'metrics_all_seeds.csv',index=False);df.groupby(['dataset','task','cohort','cell','model'],dropna=False).agg(n_seeds=('seed','nunique'),auc_mean=('auc','mean'),auc_sd=('auc','std'),ap_mean=('ap','mean'),ap_sd=('ap','std'),prevalence_mean=('prevalence','mean'),ap_lift_mean=('ap_lift','mean')).reset_index().to_csv(out/'summary.csv',index=False)
    zp=out/'final_confirmation_summary.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=zp and (a.include_predictions or not f.name.endswith('_predictions.csv.gz')) and f.suffix!='.npz':z.write(f,f.relative_to(out))
    print('RETURN:',zp,flush=True)
    if any(x.get('stage')!='complete' for x in status.values()):raise SystemExit(2)

if __name__=='__main__':main()
