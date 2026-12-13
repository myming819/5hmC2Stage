"""Audit GEO dyads and run targeted development-only comparisons with frozen settings."""
import argparse, gc, sys, traceback, zipfile
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import brier_score_loss, log_loss
from run_wig_next_round import (load_brain,load_pbmc,threshold,states,diagnostics,make_prior,train_row,row_matrix,summarize,metric,save_json,table,require)
from wig_features import discover_cpg_islands,cpg_island_features
from bio_features import fasta_features
from dyad_audit import run_audit
from fastmetric import FastMetric


def raw_context(center):
    ok=np.isfinite(center);n=ok.sum(1);x=np.where(ok,center,0);mu=np.divide(x.sum(1),n,out=np.full(len(n),np.nan),where=n>0)
    var=np.divide(((np.where(ok,center-mu[:,None],0))**2).sum(1),n,out=np.full(len(n),np.nan),where=n>0)
    sd=np.sqrt(var);z=np.divide(center-mu[:,None],sd[:,None],out=np.zeros_like(center),where=sd[:,None]>0);z[~ok]=np.nan
    repeat=lambda v:np.broadcast_to(v[:,None],center.shape)
    return np.stack([center,repeat(mu),repeat(sd),center-mu[:,None],z,repeat(n)],axis=2).astype(np.float32),['raw_dyad_mc','raw_site_mean','raw_site_sd','raw_site_delta','raw_site_z','raw_site_n_cells']


def paired(q,models,out,seed,nboot):
    rows=[]
    for cohort,v in [('all',q[q.clear]),('historical',q[q.clear&q.historical]),('other',q[q.clear&~q.historical])]:
        if v.y_true.nunique()!=2:continue
        y=v.y_true.to_numpy(int);code,bs=pd.factorize(v.block,sort=True);nb=len(bs);cal=[FastMetric(y,v[m].to_numpy()) for m in models];point=np.array([x.calc(np.ones(len(v))) for x in cal]);rng=np.random.default_rng(seed);sim=np.empty((nboot,len(models),2))
        for b in range(nboot):
            w=np.bincount(rng.integers(nb,size=nb),minlength=nb)[code];sim[b]=[x.calc(w) for x in cal]
        for i,left in enumerate(models):
            if left not in ('two_stage_extended','two_stage_compressed','two_stage_no_wig','raw_two_stage','learning_two_25','learning_two_50','two_stage_multi'):continue
            for j,right in enumerate(models):
                if i==j or right=='cell_frequency':continue
                for k,m in enumerate(['auc','ap']):
                    a=sim[:,i,k]-sim[:,j,k];a=a[np.isfinite(a)];lo,hi=np.quantile(a,[.025,.975]) if len(a) else (np.nan,np.nan)
                    rows.append(dict(cohort=cohort,left=left,right=right,metric=m,delta=point[i,k]-point[j,k],ci_low=lo,ci_high=hi,draws=len(a),blocks=nb))
    table(out/'paired_development_intervals.csv',rows)


def experiment(d,sx,stat,base,names,raw,rawnames,a,out,dataset,raw_task=False):
    out.mkdir(exist_ok=True);fit=np.flatnonzero(d.split=='train');val=np.flatnonzero(d.split=='val');k=len(d.cells)
    require(not set(d.g[fit])&set(d.g[val]),'Train/development blocks overlap');t,au=threshold(d,fit);diagnostics(d,fit,val,t,au,out)
    h,c=states(d.h,t);y=h.astype(np.int8).ravel();clear=c.ravel();tr=(fit[:,None]*k+np.arange(k)).ravel();tr=tr[clear[tr]&d.input_ok.ravel()[tr]];score=(val[:,None]*k+np.arange(k)).ravel();score=score[d.input_ok.ravel()[score]];require(np.unique(y[tr]).size==2 and np.unique(y[score[clear[score]]]).size==2,'Missing classes');sid,ct=np.divmod(score,k)
    q=d.sites.iloc[sid][['chrom','pos_based']].reset_index(drop=True).assign(sid=sid,cell_type=np.asarray(d.cells)[ct],block=d.g[sid],clear=clear[score],y_true=np.where(clear[score],y[score],np.nan),signal=d.h[sid,ct],center_mc=d.center[sid,ct],historical=d.historical[sid],available_cells=np.isfinite(d.center).sum(1)[sid]);q['cell_frequency']=np.array([y[tr[tr%k==j]].mean() if (tr%k==j).any() else y[tr].mean() for j in range(k)])[ct];q['cpg_region']=d.cpg_region[sid]
    d._static_names=stat;dx=np.concatenate([base,raw],axis=2);ns=names+rawnames;cache={};fc={};audit=[];imp=[];records=[];shap_rows=[];models=['cell_frequency'];ratio='1' if dataset=='Brain' else '5';policy='sqrt';config=0
    def prior(ft,tag,kind='recurrent'):
        if kind=='multi':return {'PS_any':make_prior(d,sx,ft,val,'any','weighted',a,tag,out,cache,fc,audit,imp),'PS_fraction':make_prior(d,sx,ft,val,'fraction','natural',a,tag,out,cache,fc,audit,imp)}
        return {'PS_recurrent':make_prior(d,sx,ft,val,'recurrent',ratio,a,tag,out,cache,fc,audit,imp)}
    def run(name,ft,rows,dmat,dnames,mode,p,algo='lgb',pol=policy,cfg=config):
        print('MODEL',dataset,out.name,name,flush=True);pred,m,cols,ntrain=train_row(d,sx,dmat,dnames,ft,rows,score,y,mode,p,algo,pol,cfg,a);q[name]=pred;models.append(name);z=clear[score];records.append(dict(model=name,algorithm=algo,mode=mode,policy=pol,config=cfg,train_rows=ntrain,train_blocks=len(np.unique(d.g[ft])),row_feature_count=len(cols),**metric(y[score[z]],pred[z])));table(out/'model_trials.csv',records)
        if name in ('direct_matched','two_stage_extended','two_stage_compressed','raw_direct','raw_two_stage'):
            sel=np.random.default_rng(a.seed).choice(len(score),min(3000,len(score)),replace=False);X,_=row_matrix(d,sx,dmat,dnames,ft,score[sel],mode,p);v=m.booster_.predict(X,pred_contrib=True)[:,:-1]
            for cell,ii in [('ALL',np.arange(len(sel))),*[(c,np.flatnonzero(ct[sel]==j)) for j,c in enumerate(d.cells)]]:
                if len(ii):shap_rows.extend(dict(model=name,cell=cell,feature=f,mean_abs_shap=float(vv),n=len(ii)) for f,vv in zip(cols,np.mean(abs(v[ii]),axis=0)))
            table(out/'shap.csv',shap_rows);del X,v
        del m;gc.collect()
    ps=prior(fit,'full');q['prior_recurrent']=ps['PS_recurrent'][sid];models.append('prior_recurrent')
    if raw_task:
        run('raw_direct_center',fit,tr,base,names,'direct',{});run('raw_dynamic',fit,tr,dx,ns,'dynamic',{});run('raw_direct',fit,tr,dx,ns,'direct',{});run('raw_two_stage',fit,tr,dx,ns,'full',ps);run('raw_compressed',fit,tr,dx,ns,'dynamic',ps)
    else:
        run('direct_no_wig',fit,tr,base,names,'direct',{});run('two_stage_no_wig',fit,tr,base,names,'full',ps);run('dynamic_no_wig',fit,tr,base,names,'dynamic',{})
        # Raw center + relative context without regional windows, isolated from full WIG features.
        nctx=sum(x.startswith('raw_') for x in rawnames);center_dx=np.concatenate([base,raw[:,:,:nctx]],axis=2);center_ns=names+rawnames[:nctx]
        run('direct_raw_center',fit,tr,center_dx,center_ns,'direct',{});run('two_stage_raw_center',fit,tr,center_dx,center_ns,'full',ps);del center_dx;gc.collect()
        run('dynamic_extended',fit,tr,dx,ns,'dynamic',{});run('direct_matched',fit,tr,dx,ns,'direct',{});run('two_stage_extended',fit,tr,dx,ns,'full',ps)
        # Actual compressed model: dynamic mode excludes ALL static columns, PS interactions retained.
        run('two_stage_compressed',fit,tr,dx,ns,'dynamic',ps);run('ps_only_matched',fit,tr,dx,ns,'ps_only',ps)
        try:run('two_stage_multi',fit,tr,dx,ns,'full',prior(fit,'multi','multi'))
        except ValueError as e:(out/'multi_skip.txt').write_text(str(e),encoding='utf8')
        if not a.quick:
            for algo,cfg in [('cat',1 if dataset=='Brain' else 0),('xgb',1 if dataset=='Brain' else 0)]:run('direct_'+algo,fit,tr,dx,ns,'direct',{},algo,'natural',cfg)
            blocks=np.random.default_rng(a.seed+1400).permutation(np.unique(d.g[fit]))
            for frac in (.25,.5):
                ft=fit[np.isin(d.g[fit],blocks[:max(a.folds,int(len(blocks)*frac))])];rows=(ft[:,None]*k+np.arange(k)).ravel();rows=rows[clear[rows]&d.input_ok.ravel()[rows]];p=prior(ft,f'frac_{frac}');suffix=str(int(frac*100));run('learning_direct_'+suffix,ft,rows,dx,ns,'direct',{});run('learning_two_'+suffix,ft,rows,dx,ns,'full',p)
    q.to_csv(out/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});summarize(q,models,out,dataset);paired(q,models,out,a.seed,a.bootstrap)
    z=q[q.clear];table(out/'uncalibrated_scores.csv',[dict(model=m,n=len(z),brier=brier_score_loss(z.y_true,z[m]),logloss=log_loss(z.y_true,np.clip(z[m],1e-7,1-1e-7),labels=[0,1])) for m in models]);return records


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--folds',type=int,default=3);p.add_argument('--prior-iters',type=int,default=180);p.add_argument('--rounds',type=int,default=350);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--audit-only',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--skip-raw-endpoint',action='store_true')
    for key in ('pbmc-features','pbmc-wide','brain-fasta','pbmc-fasta','brain-wig-dir','pbmc-wig-dir','brain-cpg-islands','pbmc-cpg-islands'):p.add_argument('--'+key)
    a=p.parse_args();require(a.folds>=2 and min(a.threads,a.prior_iters,a.rounds,a.bootstrap)>0,'Invalid parameters');root=Path(a.root).resolve();out=root/'revision_results/dyad_final_development'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);save_json(out/'settings.json',vars(a));status={};print('OUTPUT',out,flush=True)
    for ds in (['PBMC','Brain'] if a.dataset=='both' else [a.dataset]):
        dest=out/ds;dest.mkdir();s={};status[ds]=s
        try:
            with threadpool_limits(limits=a.threads):
                d=(load_pbmc if ds=='PBMC' else load_brain)(root,a,dest);d.sites=d.sites.reset_index(drop=True);d.sites.assign(split=d.split,block=d.g).to_csv(dest/'split.csv.gz',index=False)
                fa=Path((a.brain_fasta if ds=='Brain' else a.pbmc_fasta) or ('data/GRCm38.fa' if ds=='Brain' else 'data/hg38.fa'));fa=fa if fa.is_absolute() else root/fa
                cp=discover_cpg_islands(root,ds,a.brain_cpg_islands if ds=='Brain' else a.pbmc_cpg_islands);cf,ca=cpg_island_features(d.sites,cp,dest);d.cpg_region=ca.cpg_region.to_numpy(object)
                pd.DataFrame({'split':d.split,'region':d.cpg_region}).value_counts().rename('sites').reset_index().to_csv(dest/'island_cohort_counts.csv',index=False)
                arr,wn,mc,hm,ok,qc=run_audit(root,ds,d,dest,fa,a.brain_wig_dir if ds=='Brain' else a.pbmc_wig_dir);s.update(native_gate=ok,legacy_reconciled={m:all(q['reconciled'] for q in qc if q['modality']==m) for m in ('5mC','5hmC')},n_tracks=len(qc));save_json(out/'status.json',status)
                if a.audit_only or not ok['5mC'] or not ok['5hmC']:
                    s['stage']='audit_complete' if a.audit_only else 'blocked_native_track_gate';continue
                # Legacy target is frozen; independently verified raw 5mC is added only as a new input.
                # If reconciliation fails, legacy-endpoint models are explicitly exploratory.
                f=fasta_features(d.sites,fa,dest);stat=d.sx.columns.tolist()+f.columns.tolist()+cf.columns.tolist();sx=np.concatenate([d.sx.to_numpy(np.float32),f.to_numpy(np.float32),cf.to_numpy(np.float32)],axis=1);require(len(stat)==len(set(stat)),'Duplicate static feature names');raw,rn=raw_context(mc)
                w=np.concatenate([raw,arr],axis=2);names=rn+wn;fit=np.flatnonzero(d.split=='train');qcrows=[]
                for j,cell in enumerate(d.cells):
                    for i,name in enumerate(names):
                        x=w[fit,j,i];v=x[np.isfinite(x)];qcrows.append(dict(cell=cell,feature=name,n=len(x),finite=len(v),zero=int((v==0).sum()),mean=float(v.mean()) if len(v) else np.nan,std=float(v.std()) if len(v) else np.nan))
                table(dest/'raw_feature_qc.csv',qcrows);table(dest/'feature_manifest_final.csv',[dict(feature=x,role='static') for x in stat]+[dict(feature=x,role='legacy_dynamic') for x in d.dynamic]+[dict(feature=x,role='raw_5mC_only') for x in names]);del raw;gc.collect()
                experiment(d,sx,stat,d.dx,d.dynamic.copy(),w,names,a,dest/'legacy_endpoint',ds);s['legacy_endpoint']='exploratory_complete' if not all(s['legacy_reconciled'].values()) else 'development_complete'
                del w;gc.collect()
                if not a.skip_raw_endpoint:
                    # Different target at the original candidate sites, using raw 5mC only for dynamic features.
                    dr=SimpleNamespace(**vars(d));dr.center=mc;dr.input_ok=np.isfinite(mc);dr.h=np.where(dr.input_ok,hm,np.nan);rawbase,rbnames=raw_context(mc);dr.dx=rawbase;dr.dynamic=rbnames;experiment(dr,sx,stat,rawbase,rbnames,arr,wn,a,dest/'raw_endpoint',ds,True);s['raw_endpoint']='development_complete_different_endpoint';del dr,rawbase
                s['stage']='complete';del d,arr,mc,hm,sx;gc.collect()
        except Exception as e:s['stage']='blocked';s['error']=str(e);(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',ds,str(e),flush=True);gc.collect()
        finally:save_json(out/'status.json',status)
    zp=out/'dyad_final_summary.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f!=zp and not f.name.endswith('.csv.gz'):z.write(f,f.relative_to(out))
    print('RETURN:',zp,flush=True);return int(any(s.get('stage','').startswith('blocked') for s in status.values()))
if __name__=='__main__':sys.exit(main())
