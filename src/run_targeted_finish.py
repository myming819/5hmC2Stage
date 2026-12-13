"""Targeted finishing round. All selection uses full paired development AP.
Previously inspected reserved blocks are repeated internal evaluation, not a blind test.
Historical cohort is reporting-only. All model families are reported.
"""
import argparse, gc, json, time, traceback, zipfile, os, hashlib, platform, threading, warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
from run_wig_next_round import (load_pbmc, load_brain, threshold, states, metric, require,
    save_json, table, row_matrix, class_rows, sample_binary)
from run_expansion_round import row_ids, make_q, targets, report, raw_context
from run_final_confirmation import pr_and_calibration
from expansion_data import prepare_raw, WINDOW_NAMES, block_map, fingerprint
from bio_features import fasta_features
from wig_features import discover_cpg_islands, cpg_island_features
from fastmetric import FastMetric


def q75_threshold(d,ft):
    t=np.array([np.quantile(v[v>0],.75) if (v>0).any() else np.nan for v in d.h[ft].T]);require(np.isfinite(t).all(),'Q75 threshold unavailable for one or more cell types');return t


def threshold_for(d,ft,endpoint):
    return threshold(d,ft)[0] if endpoint=='gmm' else q75_threshold(d,ft)


def prior_one(d,sx,ft,sc,endpoint,kind,ds,a,fold,tag,audit,importance,stat):
    require(not set(d.g[ft])&set(d.g[sc]),'Prior block overlap')
    t=threshold_for(d,ft,endpoint);ids,y=targets(d,ft,t,kind,len(d.sites));ratio='1' if ds=='Brain' else '5'
    npos=int(y.sum());nneg=len(y)-npos
    require(min(npos,nneg)>=2,f'{tag}: inadequate {kind} prior labels (positive={npos}, negative={nneg})')
    ids,y,w=sample_binary(ids,y,ratio,a.seed+100*fold)
    start=time.perf_counter();m=CatBoostClassifier(iterations=a.prior_iters,depth=6,learning_rate=.05,l2_leaf_reg=6,random_seed=a.seed+100*fold,thread_count=a.threads,verbose=False,allow_writing_files=False)
    m.fit(sx[ids],y,sample_weight=w);p=m.predict_proba(sx[sc])[:,1].astype(np.float32)
    audit.append(dict(tag=tag,endpoint=endpoint,kind=kind,fold=fold,eligible_positive=npos,eligible_negative=nneg,used=len(ids),fit_blocks=len(np.unique(d.g[ft])),score_sites=len(sc),thresholds=json.dumps(t.tolist()),fit_predict_seconds=time.perf_counter()-start,block_overlap=0))
    if fold==0:
        importance.extend(dict(tag=tag,feature=f,importance=float(v)) for f,v in zip(stat,m.get_feature_importance()))
    return p


def make_prior(d,sx,stat,ft,va,endpoint,kind,ds,a,audit,importance):
    tag=endpoint+'_'+kind;out=np.full(len(d.sites),np.nan,np.float32)
    for fold,(i,j) in enumerate(GroupKFold(n_splits=a.folds).split(ft,groups=d.g[ft]),1):
        print('PRIOR',ds,a.seed,tag,fold,flush=True)
        out[ft[j]]=prior_one(d,sx,ft[i],ft[j],endpoint,kind,ds,a,fold,tag,audit,importance,stat)
    out[va]=prior_one(d,sx,ft,va,endpoint,kind,ds,a,0,tag+'_dev',audit,importance,stat)
    require(np.isfinite(out[np.r_[ft,va]]).all(),'Incomplete OOF prior');return out


def grid(a,algo):
    # Eight configurations per full-feature algorithm. Same number of LGB configurations
    # for full, direct, dynamic and lite, not a claim of equal wall-clock search budgets.
    b=a.rounds
    specs=[(b,.05,31,80,5.,.8,'sqrt'),(2*b,.05,31,80,5.,.8,'sqrt'),(b,.05,63,40,1.,.8,'sqrt'),(b,.05,31,80,5.,.8,'natural'),(2*b,.025,15,80,10.,.9,'natural'),(2*b,.025,31,150,10.,.7,'sqrt'),(b,.05,15,150,10.,1.,'sqrt'),(2*b,.025,63,80,5.,.9,'natural')]
    result=[]
    for i,(n,lr,leaves,child,reg,frac,pol) in enumerate(specs):
        cfg=dict(rounds=int(n),lr=lr,policy=pol,reg=reg,frac=frac,leaves=leaves,child=child,depth=[6,6,8,6,4,5,4,8][i] if algo=='cat' else [4,4,6,4,3,5,3,6][i]);result.append(cfg)
    return result[:2] if a.quick else result


def estimator(algo,c,a):
    if algo=='lgb':return lgb.LGBMClassifier(n_estimators=c['rounds'],learning_rate=c['lr'],num_leaves=c['leaves'],min_child_samples=c['child'],reg_lambda=c['reg'],colsample_bytree=c['frac'],subsample=.8,subsample_freq=1,n_jobs=a.threads,random_state=a.seed,verbosity=-1)
    if algo=='cat':return CatBoostClassifier(iterations=c['rounds'],learning_rate=c['lr'],depth=c['depth'],l2_leaf_reg=c['reg'],rsm=c['frac'],thread_count=a.threads,random_seed=a.seed,verbose=False,allow_writing_files=False)
    return XGBClassifier(n_estimators=c['rounds'],learning_rate=c['lr'],max_depth=c['depth'],reg_lambda=c['reg'],colsample_bytree=c['frac'],subsample=.8,tree_method='hist',n_jobs=a.threads,random_state=a.seed,eval_metric='logloss')


def probability(p):return np.clip(np.asarray(p,float),1e-6,1-1e-6)


class Task:
    def __init__(self,d,sx,stat,dx,names,ft,va,te,t,ps,a,out,endpoint):
        self.d,self.sx,self.stat,self.dx,self.names,self.ft,self.va,self.te,self.ps,self.a,self.out=d,sx,stat,dx,names,ft,va,te,ps,a,out
        self.endpoint=endpoint;self.high,self.clear=states(d.h,t);self.y=self.high.astype(np.int8).ravel();self.tr=row_ids(d,ft,self.clear);self.dv=row_ids(d,va);self.tv=row_ids(d,te);self.dev=make_q(d,self.dv,self.high,self.clear,len(d.sites));self.test=None
        self.models={};self.trials=[];self.times=[];self.blends=[];self.skip=[];self.features=[]
        self.t=t;table(out/'thresholds.csv',[dict(cell=c,threshold=v) for c,v in zip(d.cells,t)])
    def matrix(self,ids,mode,keys,sub):
        self.d._static_names=self.stat if sub is None else [self.stat[i] for i in sub];sx=self.sx if sub is None else self.sx[:,sub]
        return row_matrix(self.d,sx,self.dx,self.names,self.ft,ids,mode,{k:self.ps[k] for k in keys})
    def search(self,name,mode,keys=(),algo='lgb',specs=None,sub=None):
        specs=grid(self.a,algo) if specs is None else specs;best=-np.inf;chosen=None
        start=time.perf_counter();A,cols=self.matrix(self.tr,mode,keys,sub);B,_=self.matrix(self.dv,mode,keys,sub);build=time.perf_counter()-start
        for j,c in enumerate(specs):
            print('MODEL',self.endpoint,name,j+1,'/',len(specs),'features',len(cols),flush=True)
            ids,yy,w=class_rows(self.tr,self.y,c['policy'],self.a.seed,len(self.d.cells));require(np.array_equal(ids,self.tr),'Unexpected row sampling in fixed grid')
            m=estimator(algo,c,self.a);s=time.perf_counter();m.fit(A,yy,sample_weight=w);elapsed=time.perf_counter()-s
            s=time.perf_counter();p=m.predict_proba(B)[:,1];prtime=time.perf_counter()-s;v=self.dev.clear.to_numpy();z=metric(self.dev.y_true.to_numpy()[v],p[v]);score=z['ap']
            self.trials.append(dict(family=name,trial=j,algorithm=algo,config=json.dumps(c),features=len(cols),train_rows=len(ids),dev_auc=z['auc'],dev_ap=score,fit_seconds=elapsed,dev_predict_seconds=prtime,matrix_build_seconds=build));table(self.out/'development_grid.csv',self.trials)
            if np.isfinite(score) and score>best:
                best=score;chosen=dict(model=m,mode=mode,keys=tuple(keys),algo=algo,config=c,sub=sub,cols=cols,fit_seconds=elapsed,dev_predict_seconds=prtime,matrix_build_seconds=build,dev_ap=score);self.dev[name]=p.astype(np.float32)
            else:del m
        require(chosen is not None,f'No valid development trial: {name}');self.models[name]=chosen;self.features.extend(dict(model=name,feature=f) for f in cols);del A,B;gc.collect();return chosen['config']
    def importance(self,name):
        m=self.models[name]['model'];return np.asarray(m.feature_importances_)[:len(self.stat)]
    def add_blends(self,kind,left,right,weights,prior=False):
        if left not in self.dev or right not in self.dev:return
        best=-np.inf;sel=None;v=self.dev.clear.to_numpy();y=self.dev.y_true.to_numpy()[v]
        for w in weights:
            p=self.blend(self.dev,left,right,w,prior);res=metric(y,p[v]);self.trials.append(dict(family=kind,trial=str(w),algorithm='fixed_score_fusion',config=json.dumps(dict(left=left,right=right,w=w,prior=prior)),dev_auc=res['auc'],dev_ap=res['ap']))
            if res['ap']>best:best=res['ap'];sel=w;self.dev[kind]=p.astype(np.float32)
        self.blends.append(dict(name=kind,left=left,right=right,w=sel,prior=prior));table(self.out/'development_grid.csv',self.trials)
    def blend(self,q,left,right,w,prior):
        if prior:
            # PS is sampled-class score, not a calibrated posterior; center on OOF train median.
            center=float(np.median(logit(probability(self.ps[right][self.ft]))));return expit(logit(probability(q[left]))+w*(logit(probability(q[right]))-center))
        return w*q[left].to_numpy()+(1-w)*q[right].to_numpy()
    def lock(self):
        all_names=list(self.models)+[x['name'] for x in self.blends];v=self.dev.clear.to_numpy();scores={n:metric(self.dev.y_true.to_numpy()[v],self.dev[n].to_numpy()[v])['ap'] for n in all_names}
        candidates=[n for n in all_names if n.startswith(('full','lite','bypass','q75','fused','ensemble')) and not n.startswith('full_fixed')];best=max(candidates,key=lambda n:scores[n]);self.best=best
        save_json(self.out/'locked_models.json',dict(endpoint=self.endpoint,criterion='all clear paired development AP; historical membership not used',primary_candidate=best,prespecified_reference='full_tuned' if self.endpoint=='gmm' else 'q75_full_gmm',models={n:{k:v for k,v in x.items() if k not in ('model','cols')} for n,x in self.models.items()},blends=self.blends,development_ap=scores))
        self.dev.to_csv(self.out/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});table(self.out/'feature_manifest.csv',self.features)
    def evaluate(self):
        require((self.out/'locked_models.json').is_file(),'Must lock before reserved scoring');self.test=make_q(self.d,self.tv,self.high,self.clear,len(self.d.sites));k=len(self.d.cells);ct=self.tv%k
        self.test['cell_frequency']=np.array([self.y[self.tr[self.tr%k==j]].mean() if (self.tr%k==j).any() else self.y[self.tr].mean() for j in range(k)])[ct]
        for key,p in self.ps.items():self.test[key]=p[self.tv//k]
        shap=[]
        for name,x in self.models.items():
            start=time.perf_counter();pred=[]
            for i in range(0,len(self.tv),50000):
                B,_=self.matrix(self.tv[i:i+50000],x['mode'],x['keys'],x['sub']);pred.append(x['model'].predict_proba(B)[:,1]);del B
            self.test[name]=np.concatenate(pred).astype(np.float32);self.times.append(dict(model=name,algorithm=x['algo'],input_features=len(x['cols']),stage2_fit_seconds=x['fit_seconds'],development_predict_seconds=x['dev_predict_seconds'],matrix_build_seconds=x['matrix_build_seconds'],reserved_matrix_and_predict_seconds=time.perf_counter()-start,train_rows=len(self.tr),reserved_input_rows=len(self.tv)))
            if x['algo']=='lgb' and name in {self.best,'full_tuned','lite_tuned','direct_tuned','q75_full_gmm','q75_full_specific','q75_lite_specific'}:
                ids=np.random.default_rng(self.a.seed).choice(len(self.tv),min(2000,len(self.tv)),replace=False);B,_=self.matrix(self.tv[ids],x['mode'],x['keys'],x['sub']);v=x['model'].booster_.predict(B,pred_contrib=True)[:,:-1];shap.extend(dict(model=name,feature=f,mean_abs_shap=float(z)) for f,z in zip(x['cols'],np.abs(v).mean(0)));del B,v
        for b in self.blends:self.test[b['name']]=self.blend(self.test,b['left'],b['right'],b['w'],b['prior'])
        self.test['selected_two_stage']=self.test[self.best];self.dev['selected_two_stage']=self.dev[self.best];table(self.out/'timing.csv',self.times);table(self.out/'shap.csv',shap);table(self.out/'skipped_tasks.csv',self.skip)
        models=['cell_frequency',*self.ps,*self.models,*[x['name'] for x in self.blends],'selected_two_stage'];ref='full_tuned' if self.endpoint=='gmm' else 'q75_full_gmm';base=[n for n in ('direct_tuned','direct_matched','dynamic_tuned','direct_cat','direct_xgb','lite_tuned','dynamic_matched','q75_lite_gmm','q75_full_specific','q75_lite_specific','q75_full_any','q75_lite_any','q75_full_dual','q75_lite_dual') if n in models];contrasts=list(dict.fromkeys([(left,right) for left in (ref,'selected_two_stage') for right in base if left!=right]))
        self.test.to_csv(self.out/'reserved_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});report(self.test,models,contrasts,self.out,self.a);(self.out/'paired_development_intervals.csv').rename(self.out/'paired_reserved_intervals.csv')
        cmodels=[x for x in (ref,'selected_two_stage','direct_tuned','direct_matched','dynamic_tuned','direct_cat','direct_xgb','lite_tuned','q75_lite_gmm','q75_full_specific','q75_lite_specific') if x in self.dev];pr_and_calibration(self.dev,self.test,cmodels,self.out)
        # Save calibration columns separately, preserving the original raw-score predictions.
        calcols=[x for x in self.test if x.endswith('_calibrated')]
        if calcols:self.test[['chrom','pos_based','cell_type',*calcols]].to_csv(self.out/'calibrated_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
        return models


def support_values(d,dx,names,ft):
    """Three equally weighted input-only scores; training empirical CDFs, no hmc usage."""
    k=len(d.cells);train=row_ids(d,ft);parts=[np.broadcast_to(np.isfinite(dx[:,:,names.index('raw_dyad_mc')]).sum(1)[:,None]/k,d.center.shape).ravel()]
    for n in ('wig5mc_500_n_dyads','wig5mc_2000_n_dyads'):
        v=dx[:,:,names.index(n)].ravel();ref=np.sort(v[train][np.isfinite(v[train])]);require(len(ref)>0,'Missing raw neighborhood coverage');parts.append(np.where(np.isfinite(v),np.searchsorted(ref,v,side='right')/len(ref),0.))
    return np.mean(parts,axis=0)


def support_report(task,models,support):
    q=task.test.copy();v=q[q.clear].copy();v['support']=support[task.tv][q.clear.to_numpy()];ref=support[row_ids(task.d,task.ft)];rows=[];edges=[]
    for frac in (1.,.8,.6,.4,.2,.1):
        cut=float(np.quantile(ref,1-frac)) if frac<1 else -1.;edges.append(dict(target_train_retention=frac,threshold=cut,actual_train_retention=float((ref>=cut).mean())))
        w=v[v.support>=cut];den=len(v)
        for m in models:
            z=metric(w.y_true,w[m]);rows.append(dict(model=m,target_train_retention=frac,threshold=cut,n=len(w),positive=int(w.y_true.sum()),prevalence=w.y_true.mean(),retained_fraction=len(w)/den,positive_retained=w.y_true.sum()/max(1,v.y_true.sum()),**z))
    table(task.out/'input_support_thresholds.csv',edges);table(task.out/'input_support_performance.csv',rows)
    # Fixed quantiles are descriptive, no best-subset selection. Ties can alter actual retention.


def prevalence_report(task,models):
    rows=[];q=task.test[task.test.clear];rng=np.random.default_rng(task.a.seed+760)
    for cohort,v in [('core',q),('historical',q[q.historical]),('other_core',q[~q.historical])]:
        y=v.y_true.to_numpy(int);p=y.mean() if len(y) else 0
        if not 0<p<1:continue
        f={m:FastMetric(y,v[m].to_numpy()) for m in models};pp=np.flatnonzero(y==1);nn=np.flatnonzero(y==0)
        for prev in (.05,.12,.5):
            w=np.where(y==1,prev/p,(1-prev)/(1-p));
            for m in models:
                auc,ap=f[m].calc(w);rows.append(dict(cohort=cohort,model=m,method='prevalence_standardized_weighted',target_prevalence=prev,original_prevalence=p,n=len(y),replicate=0,auc=auc,ap=ap))
        for rep in range(task.a.resample):
            n=min(len(pp),len(nn));ii=np.r_[rng.choice(pp,n,False),rng.choice(nn,n,False)]
            for m in models:
                z=metric(y[ii],v[m].to_numpy()[ii]);rows.append(dict(cohort=cohort,model=m,method='random_balanced_1to1',target_prevalence=.5,original_prevalence=p,n=2*n,replicate=rep+1,**z))
    table(task.out/'prevalence_sensitivity.csv',rows)


def biology_report(d,sx,stat,ft,te,ps,prior_defs,out):
    rows=[];sites=[];feature_rows=[];corr=[]
    for key,p in ps.items():
        endpoint,kind=prior_defs[key];t=threshold_for(d,ft,endpoint);ev,y=targets(d,te,t,kind,len(d.sites));sites.append(dict(prior=key,endpoint=endpoint,kind=kind,n=len(ev),positive=int(y.sum()),prevalence=y.mean() if len(y) else np.nan,**metric(y,p[ev])))
        h=d.h[te];high,_=states(h,t);n=np.isfinite(h).sum(1);frac=np.divide(high.sum(1),n,out=np.full(len(te),np.nan),where=n>0);edges=np.quantile(p[ft],np.arange(1,10)/10);bins=np.searchsorted(edges,p[te],side='right')+1
        table(out/(key+'_decile_cutpoints.csv'),[dict(boundary=j+1,score=v) for j,v in enumerate(edges)])
        for b in range(1,11):
            z=bins==b;v=te[z];rows.append(dict(prior=key,decile=b,n=len(v),mean_ps=float(p[v].mean()) if len(v) else np.nan,mean_observed_high_fraction=float(np.nanmean(frac[z])) if len(v) else np.nan,mean_high_types=float(high[z].sum(1).mean()) if len(v) else np.nan,mean_observed_types=float(n[z].mean()) if len(v) else np.nan))
            if not len(v):continue
            for j,name in enumerate(stat):
                if name.startswith(('seq_','cpg_','BIO_','TF_','motif_','Motif_','MA')) or 'motif' in name.lower() or 'tss' in name.lower():
                    x=sx[v,j];ok=np.isfinite(x);feature_rows.append(dict(prior=key,decile=b,feature=name,n=int(ok.sum()),mean=float(x[ok].mean()) if ok.any() else np.nan))
        for other,p2 in ps.items():
            if key<other:corr.append(dict(left=key,right=other,n=len(te),spearman=spearmanr(p[te],p2[te]).statistic))
    table(out/'stage1_site_metrics.csv',sites);table(out/'stage1_deciles.csv',rows);table(out/'stage1_decile_features.csv',feature_rows);table(out/'stage1_score_correlation.csv',corr)
    # Distinguish observed pair population from clear-state classification population.
    bio=[]
    for cohort,ids in [('core',te),('historical',te[d.historical[te]]),('other_core',te[~d.historical[te]])]:
        for j,c in enumerate(d.cells):
            h=d.h[ids,j];mc=d.center[ids,j];paired=np.isfinite(h)&np.isfinite(mc)&d.input_ok[ids,j];h=h[paired];mc=mc[paired];p=h[h>0]
            bio.append(dict(cohort=cohort,cell=c,n=len(h),zero_hmc_fraction=(h==0).mean() if len(h) else np.nan,zero_mc_fraction=(mc==0).mean() if len(mc) else np.nan,hmc_nonzero_median=np.median(p) if len(p) else np.nan,hmc_nonzero_q75=np.quantile(p,.75) if len(p) else np.nan,mc_hmc_spearman=spearmanr(mc,h).statistic if len(h)>2 else np.nan))
    table(out/'historical_cohort_biology.csv',bio)


def all_observed_report(task,models):
    q=task.test.copy();q=q[np.isfinite(q.signal)].copy();q['clear']=True;q['y_true']=(q.signal.to_numpy()>np.array([task.t[task.d.cells.index(c)] for c in q.cell_type])).astype(int);out=task.out/'all_observed_non_q75_negative';out.mkdir();report(q,models,[('selected_two_stage',m) for m in ('direct_tuned','direct_cat','direct_xgb','dynamic_tuned') if m in models],out,task.a);(out/'paired_development_intervals.csv').rename(out/'paired_reserved_intervals.csv')
    q[['chrom','pos_based','cell_type','block','y_true']].to_csv(out/'evaluation_labels.csv.gz',index=False);save_json(out/'endpoint.json',{'note':'Same fixed clear-state-trained scores; all observed <= Q75 treated as negative; no refitting, no missing-as-negative.'})


def cost_report(task,audit,defs):
    rows=[];by={x['model']:x for x in task.times};bl={x['name']:x for x in task.blends}
    def parts(name):
        if name in task.models:return {name},set(task.models[name]['keys'])
        if name in task.ps:return set(),{name}
        if name in bl:
            a,b=parts(bl[name]['left']);c,d=parts(bl[name]['right']);return a|c,b|d
        return set(),set()
    for name in [*task.models,*bl,'selected_two_stage']:
        actual=task.best if name=='selected_two_stage' else name;mods,keys=parts(actual);prior_fit=prior_rescore=0.
        for key in keys:
            endpoint,kind=defs[key];tag=endpoint+'_'+kind
            prior_fit+=sum(x['fit_predict_seconds'] for x in audit if x['tag'] in (tag,tag+'_dev'))
            prior_rescore+=sum(x['fit_predict_seconds'] for x in audit if x['tag']==key+'_reserved')
        fit=sum(by[x]['stage2_fit_seconds'] for x in mods);dev=sum(by[x]['development_predict_seconds'] for x in mods);build=sum(by[x]['matrix_build_seconds'] for x in mods);pred=sum(by[x]['reserved_matrix_and_predict_seconds'] for x in mods)
        rows.append(dict(model=name,component_models=';'.join(sorted(mods)),prior_keys=';'.join(sorted(keys)),stage1_oof_and_dev_fit_predict_seconds=prior_fit,stage1_reserved_refit_predict_seconds=prior_rescore,stage2_fit_seconds=fit,stage2_dev_predict_seconds=dev,stage2_matrix_build_seconds=build,stage2_reserved_matrix_and_predict_seconds=pred,measured_component_sum_seconds=prior_fit+prior_rescore+fit+dev+build+pred,note='Component sum; shared preprocessing, search cost, blend arithmetic and reporting excluded; reserved prior is refitted for lock discipline.'))
    table(task.out/'pipeline_component_cost.csv',rows)


class RSSMonitor:
    """Optional sampled process RSS, not exact peak and not per-model RSS."""
    def __init__(self):self.stop=threading.Event();self.peak=None;self.worker=None
    def start(self):
        try:import psutil
        except ImportError:return
        proc=psutil.Process(os.getpid())
        def loop():
            while not self.stop.is_set():
                try:
                    v=proc.memory_info().rss;self.peak=v if self.peak is None else max(self.peak,v)
                except Exception:break
                self.stop.wait(.25)
        self.worker=threading.Thread(target=loop,daemon=True);self.worker.start()
    def finish(self):
        self.stop.set()
        if self.worker is not None:self.worker.join(timeout=2)
        return None if self.peak is None else self.peak/(1024**2)


def core(d,sx,stat,dx,names,a,out,ds):
    ft=np.flatnonzero(d.split=='train');va=np.flatnonzero(d.split=='val');te=np.flatnonzero(d.split=='reserved');require(min(len(ft),len(va),len(te))>0,'Empty partition')
    for x in (ft,va,te):require(len(np.unique(d.g[x]))>0 and not set(d.g[x])&set(d.g[np.setdiff1d(np.arange(len(d.sites)),x)]),'Partition block overlap')
    audit=[];imp=[];defs={'PS_gmm':('gmm','recurrent')};ps={'PS_gmm':make_prior(d,sx,stat,ft,va,'gmm','recurrent',ds,a,audit,imp)};skip=[]
    table(out/'prior_audit.csv',audit);table(out/'prior_importance.csv',imp)
    if not a.skip_q75:
        for kind in ('recurrent','any'):
            key='PS_q75_'+kind
            try:ps[key]=make_prior(d,sx,stat,ft,va,'q75',kind,ds,a,audit,imp);defs[key]=('q75',kind)
            except ValueError as e:
                if 'inadequate' not in str(e):raise
                skip.append(dict(task=key,reason=str(e)))
            table(out/'prior_audit.csv',audit);table(out/'prior_importance.csv',imp)
    table(out/'prior_skipped.csv',skip);sup=support_values(d,dx,names,ft)
    od=out/'gmm';od.mkdir();g=Task(d,sx,stat,dx,names,ft,va,te,threshold_for(d,ft,'gmm'),{'PS_gmm':ps['PS_gmm']},a,od,'gmm');g.dev['PS_gmm']=ps['PS_gmm'][g.dv//len(d.cells)]
    cfg=g.search('full_tuned','full',('PS_gmm',));g.search('direct_tuned','direct');g.search('dynamic_tuned','dynamic');lc=g.search('lite_tuned','dynamic',('PS_gmm',));g.search('direct_cat','direct',algo='cat');g.search('direct_xgb','direct',algo='xgb');g.search('direct_matched','direct',specs=[cfg]);g.search('dynamic_matched','dynamic',specs=[cfg]);g.search('full_fixed','full',('PS_gmm',),specs=grid(a,'lgb')[:1]);g.search('lite_no_interactions','dynamic_ps_only',('PS_gmm',),specs=[lc]);
    # Select bypass features from the training-fitted direct model, with dev-selected hyperparameters.
    ix=np.argsort(-g.importance('direct_tuned'),kind='stable');table(od/'static_bypass_ranking.csv',[dict(rank=i+1,feature=stat[j]) for i,j in enumerate(ix)])
    for n in (8,16,32):
        if n<len(stat):g.search('bypass_'+str(n),'full',('PS_gmm',),specs=[lc],sub=ix[:n].tolist())
    g.add_blends('fused_dynamic_prior','dynamic_tuned','PS_gmm',[.1,.25,.5,1.],True);g.add_blends('ensemble_full_lite','full_tuned','lite_tuned',[.25,.5,.75]);g.add_blends('direct_ensemble_control','direct_tuned','dynamic_tuned',[.25,.5,.75]);g.lock()
    # Build Q75 models and lock all endpoints before any reserved model scores are generated.
    q=None
    if not a.skip_q75:
        od=out/'q75';od.mkdir();q=Task(d,sx,stat,dx,names,ft,va,te,q75_threshold(d,ft),ps.copy(),a,od,'q75');qgrid=grid(a,'lgb')[:4]
        qcfg=q.search('q75_full_gmm','full',('PS_gmm',),specs=qgrid);q.search('q75_lite_gmm','dynamic',('PS_gmm',),specs=qgrid);q.search('direct_tuned','direct',specs=qgrid);q.search('dynamic_tuned','dynamic',specs=qgrid);q.search('direct_cat','direct',algo='cat',specs=grid(a,'cat')[:4]);q.search('direct_xgb','direct',algo='xgb',specs=grid(a,'xgb')[:4]);q.search('direct_matched','direct',specs=[qcfg]);
        for key in ('PS_q75_recurrent','PS_q75_any'):
            if key not in ps:continue
            suffix='specific' if key.endswith('recurrent') else 'any';q.search('q75_full_'+suffix,'full',(key,),specs=qgrid);q.search('q75_lite_'+suffix,'dynamic',(key,),specs=qgrid)
        key='PS_q75_recurrent' if 'PS_q75_recurrent' in ps else 'PS_q75_any'
        if key in ps:q.search('q75_full_dual','full',('PS_gmm',key),specs=qgrid);q.search('q75_lite_dual','dynamic',('PS_gmm',key),specs=qgrid)
        q.lock()
    for key,(endpoint,kind) in defs.items():ps[key][te]=prior_one(d,sx,ft,te,endpoint,kind,ds,a,0,key+'_reserved',audit,imp,stat)
    table(out/'prior_audit.csv',audit);table(out/'prior_importance.csv',imp);biology_report(d,sx,stat,ft,te,ps,defs,out)
    # Arrays are shared between the task copies; reserved predictions now available.
    gm=g.evaluate();cost_report(g,audit,defs);models=['full_tuned','selected_two_stage','lite_tuned','direct_tuned','direct_matched','dynamic_tuned','direct_cat','direct_xgb'];support_report(g,models,sup);prevalence_report(g,models);del g;gc.collect()
    if q is not None:
        qm=q.evaluate();cost_report(q,audit,defs);m=[x for x in ('q75_full_gmm','q75_lite_gmm','q75_full_specific','q75_lite_specific','q75_full_any','q75_lite_any','q75_full_dual','q75_lite_dual','selected_two_stage','direct_tuned','direct_matched','dynamic_tuned','direct_cat','direct_xgb') if x in qm];support_report(q,m,sup);all_observed_report(q,m);del q;gc.collect()
    save_json(out/'stage_complete.json',{'gmm':'complete','q75':'skipped' if a.skip_q75 else 'complete','note':'Repeated internal evaluation; all results retained.'})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--seeds',nargs='+',type=int,choices=[42,43,44],default=[42,43,44]);p.add_argument('--threads',type=int,default=4);p.add_argument('--folds',type=int,default=5);p.add_argument('--prior-iters',type=int,default=180);p.add_argument('--rounds',type=int,default=350);p.add_argument('--bootstrap',type=int,default=500);p.add_argument('--resample',type=int,default=20);p.add_argument('--cache-dir');p.add_argument('--skip-q75',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--include-predictions',action='store_true');p.add_argument('--resume-dir',help='Existing output directory from this script; same arguments required; skips completed dataset/seed')
    for x in ('pbmc-features','pbmc-wide','brain-fasta','pbmc-fasta','brain-gtf','pbmc-gtf','brain-wig-dir','pbmc-wig-dir','brain-cpg-islands','pbmc-cpg-islands'):p.add_argument('--'+x)
    a=p.parse_args();require(a.folds>=2 and min(a.threads,a.prior_iters,a.rounds,a.bootstrap,a.resample)>0 and len(set(a.seeds))==len(a.seeds),'Invalid config');root=Path(a.root).resolve();cache=Path(a.cache_dir or root/'revision_results/expansion_track_cache');cache=cache if cache.is_absolute() else root/cache
    settings={k:v for k,v in vars(a).items() if k!='resume_dir'};settings['root']=str(root);settings['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out=Path(a.resume_dir).resolve() if a.resume_dir else root/'revision_results/targeted_finish'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');status={}
    if a.resume_dir:
        require(json.loads((out/'settings.json').read_text(encoding='utf8'))==settings,'Resume settings or script differ');status=json.loads((out/'status.json').read_text(encoding='utf8'))
    else:out.mkdir(parents=True);save_json(out/'settings.json',settings)
    print('OUTPUT',out,flush=True);save_json(out/'environment.json',dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,lightgbm=lgb.__version__))
    for ds in (['Brain','PBMC'] if a.dataset=='both' else [a.dataset]):
        for seed in a.seeds:
            key=f'{ds}/{seed}';dest=out/ds/f'seed_{seed}'
            if status.get(key,{}).get('stage')=='complete' and (dest/'stage_complete.json').is_file():print('RESUME COMPLETE',key,flush=True);continue
            if dest.exists():dest.rename(dest.with_name(dest.name+'_failed_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
            dest.mkdir(parents=True);ar=SimpleNamespace(**vars(a),seed=seed,score_reserved=True,extra_island=0,per_region=0,region_holdout=0,min_mc_types=3);s={'stage':'running'};status[key]=s;save_json(out/'status.json',status);start=time.perf_counter();rss=RSSMonitor();rss.start()
            try:
                with threadpool_limits(limits=a.threads):
                    d=(load_brain if ds=='Brain' else load_pbmc)(root,ar,dest);d.sites=d.sites.reset_index(drop=True);d.g=np.asarray(d.g).astype(str);d.split=np.asarray(d.split).astype(str);nc=len(d.sites);block_map(d);require(d.historical.any(),'Historical cohort missing');d.sites.assign(block=d.g,split=d.split,historical=d.historical).to_csv(dest/'core_split.csv.gz',index=False)
                    def path(v,default):
                        z=Path(v or default);return z if z.is_absolute() else root/z
                    fa=path(ar.brain_fasta if ds=='Brain' else ar.pbmc_fasta,'data/GRCm38.fa' if ds=='Brain' else 'data/hg38.fa');cp=discover_cpg_islands(root,ds,ar.brain_cpg_islands if ds=='Brain' else ar.pbmc_cpg_islands);save_json(dest/'reference_assets.json',dict(fasta=fingerprint(fa),islands=fingerprint(cp)))
                    sites,extra,mc,hm,arr,islands=prepare_raw(root,ds,d,fa,cp,ar,dest,cache/ds);require(len(extra)==0,'Unexpected expansion');f=fasta_features(d.sites,fa,dest);cf,ca=cpg_island_features(d.sites,cp,dest);d.cpg_region=ca.cpg_region.to_numpy(object);require((d.cpg_region=='island').all(),'Core island mismatch');stat=d.sx.columns.tolist()+f.columns.tolist()+cf.columns.tolist();require(len(stat)==len(set(stat)),'Duplicate static inputs');sx=np.concatenate([d.sx.to_numpy(np.float32),f.to_numpy(np.float32),cf.to_numpy(np.float32)],axis=1);rc,rn=raw_context(mc[:nc]);dx=np.concatenate([d.dx,rc,arr[:nc]],axis=2);names=d.dynamic.copy()+rn+WINDOW_NAMES;del f,cf,rc,mc,hm,arr,sites,extra,islands;gc.collect();s['preprocess_seconds']=time.perf_counter()-start;core(d,sx,stat,dx,names,ar,dest,ds);del d,sx,dx;gc.collect()
                s['stage']='complete'
            except Exception as e:s['stage']='blocked';s['error']=str(e);(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',key,str(e),flush=True);gc.collect()
            finally:s['total_wall_seconds']=time.perf_counter()-start;s['sampled_process_peak_rss_MiB']=rss.finish();save_json(out/'status.json',status)
    rows=[];top=[];interval=[];timing=[];selected=[]
    for ds in ('Brain','PBMC'):
        for seed in a.seeds:
            for task,rel in [('gmm','gmm'),('q75','q75'),('q75_all_observed','q75/all_observed_non_q75_negative')]:
                folder=out/ds/f'seed_{seed}'/rel
                for name,dst in [('metrics.csv',rows),('topk.csv',top),('paired_reserved_intervals.csv',interval),('timing.csv',timing)]:
                    f=folder/name
                    if f.is_file() and f.stat().st_size>1:dst.append(pd.read_csv(f).assign(dataset=ds,seed=seed,task=task))
                f=folder/'locked_models.json'
                if f.is_file():z=json.loads(f.read_text(encoding='utf8'));selected.append(dict(dataset=ds,seed=seed,task=task,selected=z['primary_candidate'],reference=z['prespecified_reference']))
    for name,dst in [('metrics_all_seeds',rows),('topk_all_seeds',top),('paired_all_seeds',interval),('timing_all_seeds',timing)]:
        if dst:pd.concat(dst,ignore_index=True).to_csv(out/(name+'.csv'),index=False)
    if rows:
        df=pd.concat(rows,ignore_index=True);df.groupby(['dataset','task','cohort','cell','model'],dropna=False).agg(n_seeds=('seed','nunique'),auc_mean=('auc','mean'),auc_sd=('auc','std'),ap_mean=('ap','mean'),ap_sd=('ap','std'),prevalence_mean=('prevalence','mean'),ap_lift_mean=('ap_lift','mean')).reset_index().to_csv(out/'summary.csv',index=False)
    if rows:
        sm=pd.read_csv(out/'summary.csv');pooled=sm[sm.cell=='ALL'].copy();pooled.to_csv(out/'publication_all_models.csv',index=False)
        mech=['PS_gmm','dynamic_matched','direct_matched','full_tuned','lite_tuned']
        pooled[(pooled.task=='gmm')&pooled.model.isin(mech)].to_csv(out/'publication_mechanism_table.csv',index=False)
        pooled[pooled.task.str.startswith('q75')].to_csv(out/'publication_strong_signal_table.csv',index=False)
    if top:
        pd.concat(top,ignore_index=True).groupby(['dataset','task','cohort','model','fraction'],dropna=False).agg(n_seeds=('seed','nunique'),precision_mean=('precision','mean'),precision_sd=('precision','std'),recall_mean=('recall','mean'),lift_mean=('lift','mean')).reset_index().to_csv(out/'topk_summary.csv',index=False)
    table(out/'selected_models_by_seed.csv',selected);zp=out/'targeted_finish_summary.zip' 
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=zp and not any('_failed_' in x for x in f.relative_to(out).parts) and (a.include_predictions or not f.name.endswith('_predictions.csv.gz')):z.write(f,f.relative_to(out))
    print('RETURN:',zp,flush=True)
    if any(s.get('stage')!='complete' for s in status.values()):raise SystemExit(2)

if __name__=='__main__':main()
