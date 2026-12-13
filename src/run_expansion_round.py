"""5hmC2Stage last development round: fixed core endpoint, expanded supervision, region supplement.
All model selection is development-only. Original reserved blocks are never used for fitting/scoring.
"""
import argparse, gc, sys, traceback, zipfile, time
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from catboost import CatBoostClassifier, CatBoostRegressor
import lightgbm as lgb
from run_wig_next_round import (load_brain,load_pbmc,threshold,states,sample_binary,metric,
    row_matrix,train_row,require,save_json,table)
from run_dyad_final import raw_context
from bio_features import fasta_features
from wig_features import discover_cpg_islands,cpg_island_features
from expansion_data import prepare_raw,common_static,REGIONS,WINDOW_NAMES,block_map,fingerprint
from fastmetric import FastMetric


def row_ids(d,sites,clear=None):
    k=len(d.cells);ids=(sites[:,None]*k+np.arange(k)).ravel();ok=d.input_ok.ravel()[ids]
    if clear is not None:ok &= clear.ravel()[ids]
    return ids[ok]


def targets(d,fit,t,kind,ncore):
    h,_=states(d.h[fit],t);n=np.isfinite(d.h[fit]).sum(1);p=h.sum(1);eligible=n>=np.where(fit<ncore,5,3)
    if kind=='recurrent':
        y=np.where(p==0,0,np.where(p>=.3*n,1,-1));eligible &= y>=0
    elif kind=='any':y=(p>0).astype(int)
    elif kind=='fraction':y=np.divide(p,n,out=np.zeros(len(n)),where=n>0)
    else:raise ValueError(kind)
    return fit[eligible],y[eligible]


class PriorFactory:
    def __init__(self,d,sx,names,ncore,a,out,ds):
        self.d,self.sx,self.names,self.ncore,self.a,self.out,self.ds=d,sx,names,ncore,a,out,ds
        self.audit=[];self.importance=[];self.cache={}
    def train_predict(self,fit,score,ref,kind,ratio,tag,fold):
        d,a=self.d,self.a;require(not set(d.g[fit])&set(d.g[score]),'OOF prior group overlap')
        require(len(ref)>0 and set(d.g[ref])<=set(d.g[fit]),'Fold threshold reference outside fitting blocks')
        t,_=threshold(d,ref);ids,y=targets(d,fit,t,kind,self.ncore);eligible=len(ids);npositive=int((y>0).sum());w=None;reg=kind=='fraction'
        require(eligible>=6,f'Insufficient {kind} site supervision: {eligible}')
        if not reg:ids,y,w=sample_binary(ids,y,ratio,a.seed+100*fold)
        kw=dict(iterations=a.prior_iters,depth=6,learning_rate=.05,l2_leaf_reg=6,random_seed=a.seed+100*fold,thread_count=a.threads,verbose=False,allow_writing_files=False)
        m=CatBoostRegressor(loss_function='RMSE',**kw) if reg else CatBoostClassifier(loss_function='Logloss',**kw)
        ts=time.perf_counter();m.fit(self.sx[ids],y,sample_weight=w);pred=m.predict(self.sx[score]) if reg else m.predict_proba(self.sx[score])[:,1];pred=np.clip(pred,0,1).astype(np.float32)
        self.audit.append(dict(tag=tag,kind=kind,ratio=ratio,fold=fold,eligible=eligible,eligible_positive_or_nonzero=npositive,used=len(ids),used_core=int((ids<self.ncore).sum()),used_extra=int((ids>=self.ncore).sum()),fit_blocks=len(np.unique(d.g[fit])),score_sites=len(score),threshold_ref_sites=len(ref),block_overlap=0,fit_predict_seconds=time.perf_counter()-ts))
        if fold==0:
            self.importance.extend(dict(tag=tag,kind=kind,feature=x,importance=float(v)) for x,v in zip(self.names,m.get_feature_importance()))
            # Only original core development targets are used for comparable Stage 1 metrics.
            ev,yy=targets(d,score[score<self.ncore],t,kind,self.ncore);idx=pd.Index(score).get_indexer(ev);p=pred[idx]
            res=dict(tag=tag,kind=kind,ratio=ratio,fold='development_core_target',target_n=len(ev),target_positive_or_nonzero=int((yy>0).sum()))
            if reg:res.update(mae=float(np.mean(abs(p-yy))) if len(p) else np.nan,rho=spearmanr(yy,p).statistic if len(p)>2 else np.nan)
            else:res.update(**metric(yy,p))
            self.audit.append(res)
        del m;table(self.out/'prior_audit.csv',self.audit);table(self.out/'prior_importance.csv',self.importance);return pred
    def get(self,fit,score,ref,tag,multi=False):
        # fit includes every site for which training PS will be requested (eligible or not).
        d,a=self.d,self.a;fit=np.asarray(fit,int);score=np.asarray(score,int);ref=np.asarray(ref,int)
        require(np.isin(ref,fit).all() and not set(d.g[fit])&set(d.g[score]),'Invalid prior fit/score partitions')
        specs=[('any','weighted'),('fraction','natural')] if multi else [('recurrent','1' if self.ds=='Brain' else '5')];result={}
        for kind,ratio in specs:
            key=(tag,kind)
            if key in self.cache:result['PS_'+kind]=self.cache[key];continue
            ps=np.full(len(d.sites),np.nan,np.float32)
            for fold,(i,j) in enumerate(GroupKFold(n_splits=a.folds).split(fit,groups=d.g[fit]),1):
                ft,held=fit[i],fit[j];rf=ref[~np.isin(d.g[ref],d.g[held])]
                print('PRIOR',self.ds,tag,kind,fold,'fit',len(ft),'held',len(held),flush=True)
                ps[held]=self.train_predict(ft,held,rf,kind,ratio,tag,fold)
            ps[score]=self.train_predict(fit,score,ref,kind,ratio,tag,0)
            require(np.isfinite(ps[np.r_[fit,score]]).all(),'Incomplete OOF PS')
            self.cache[key]=ps;result['PS_'+kind]=ps
        return result


def make_q(d,score,high,clear,core_n):
    k=len(d.cells);sid,ct=np.divmod(score,k);q=d.sites.iloc[sid][['chrom','pos_based']].reset_index(drop=True)
    return q.assign(sid=sid,cell_type=np.asarray(d.cells)[ct],block=d.g[sid],clear=clear.ravel()[score],y_true=np.where(clear.ravel()[score],high.ravel()[score].astype(int),np.nan),signal=d.h[sid,ct],center_mc=d.center[sid,ct],core=sid<core_n,historical=d.historical[sid],region=d.cpg_region[sid])


def within_z(x,sid):
    _,idx=np.unique(sid,return_inverse=True);n=np.bincount(idx);mu=np.bincount(idx,weights=x)/n;v=np.bincount(idx,weights=(x-mu[idx])**2)/n;sd=np.sqrt(v[idx]);return np.clip(np.divide(x-mu[idx],sd,out=np.zeros_like(x,dtype=float),where=sd>1e-8),-3,3)


class ModelRun:
    def __init__(self,d,sx,stat,dx,names,fit,val,ncore,a,out,ds):
        self.d,self.sx,self.stat,self.dx,self.names,self.fit,self.val,self.a,self.out,self.ds=d,sx,stat,dx,names,fit,val,a,out,ds
        self.t,self.ta=threshold(d,fit);self.high,self.clear=states(d.h,self.t);self.y=self.high.astype(np.int8).ravel();self.score=row_ids(d,val);self.q=make_q(d,self.score,self.high,self.clear,ncore);self.ncore=ncore;self.rows=[];self.models=[];self.shap=[];self.skips=[]
        table(out/'gmm_thresholds_core_train.csv',self.ta)
        tr=row_ids(d,fit,self.clear);k=len(d.cells);ct=self.score%k;self.q['cell_frequency']=np.array([self.y[tr[tr%k==j]].mean() if (tr%k==j).any() else self.y[tr].mean() for j in range(k)])[ct];self.models.append('cell_frequency')
    def add(self,name,p,info):
        require(len(p)==len(self.q) and np.isfinite(p).all(),f'Invalid score {name}')
        self.q[name]=p;self.models.append(name);v=self.q[self.q.clear&self.q.core];self.rows.append(dict(model=name,**info,**metric(v.y_true,v[name])));table(self.out/'model_trials.csv',self.rows)
    def fit_model(self,name,ft,ps,mode='direct',algo='lgb',policy='sqrt',config=0,subset=None,train_threshold=None,shap=False):
        print('MODEL',self.ds,self.out.name,name,flush=True);d,a=self.d,self.a;d._static_names=self.stat if subset is None else [self.stat[i] for i in subset];sx=self.sx if subset is None else self.sx[:,subset];require(not set(d.g[ft])&set(d.g[self.val]),'Stage 2 train/dev block overlap')
        high,clear=(self.high,self.clear) if train_threshold is None else states(d.h,train_threshold);y=high.astype(np.int8).ravel();tr=row_ids(d,ft,clear);require(len(np.unique(y[tr]))==2,'Missing Stage 2 classes');ts=time.perf_counter()
        p,m,cols,n=train_row(d,sx,self.dx,self.names,ft,tr,self.score,y,mode,ps,algo,policy,config,a)
        self.add(name,p,dict(algorithm=algo,mode=mode,policy=policy,config=config,train_rows=n,train_sites=len(ft),train_blocks=len(np.unique(d.g[ft])),extra_train_sites=int((ft>=self.ncore).sum()),input_features=len(cols),fit_predict_seconds=time.perf_counter()-ts,stage2_label_threshold='subset_train' if train_threshold is not None else 'fixed_core_train'))
        if shap and algo=='lgb':
            ids=np.flatnonzero(self.q.core.to_numpy());ids=np.random.default_rng(a.seed).choice(ids,min(3000,len(ids)),replace=False);X,_=row_matrix(d,sx,self.dx,self.names,ft,self.score[ids],mode,ps);values=m.booster_.predict(X,pred_contrib=True)[:,:-1];ct=self.score[ids]%len(d.cells)
            for c,ii in [('ALL',np.arange(len(ids))),*[(c,np.flatnonzero(ct==j)) for j,c in enumerate(d.cells)]]:
                if len(ii):self.shap.extend(dict(model=name,cell=c,feature=f,mean_abs_shap=float(v),n=len(ii)) for f,v in zip(cols,abs(values[ii]).mean(0)))
            table(self.out/'shap.csv',self.shap);del X,values
        del m;gc.collect();return p
    def ranking(self,name,ft,ps,mode,base):
        print('RANK',self.ds,self.out.name,name,flush=True);d,a=self.d,self.a;k=len(d.cells);tr=row_ids(d,ft,self.clear);sid=tr//k
        pos=np.bincount(sid,weights=self.y[tr],minlength=len(d.sites));n=np.bincount(sid,minlength=len(d.sites));tr=tr[(pos[sid]>0)&(pos[sid]<n[sid])];tr=np.sort(tr);sid=tr//k
        if len(np.unique(sid))<20:
            self.skips.append(dict(task=name,reason='fewer than 20 mixed training sites'));table(self.out/'skipped_tasks.csv',self.skips);return
        require(not set(d.g[ft])&set(d.g[self.val]),'Rank train/dev block overlap');d._static_names=self.stat
        X,cols=row_matrix(d,self.sx,self.dx,self.names,ft,tr,mode,ps);_,group=np.unique(sid,return_counts=True)
        m=lgb.LGBMRanker(objective='lambdarank',label_gain=[0,1],n_estimators=a.rounds,learning_rate=.05,num_leaves=31,min_child_samples=80,reg_lambda=5.,colsample_bytree=.8,subsample=.8,subsample_freq=1,n_jobs=a.threads,random_state=a.seed,verbosity=-1)
        ts=time.perf_counter();m.fit(X,self.y[tr],group=group);del X
        B,_=row_matrix(d,self.sx,self.dx,self.names,ft,self.score,mode,ps);raw=m.predict(B);del B,m;z=within_z(raw,self.score//k);p=expit(raw);self.add(name,p,dict(algorithm='lambdarank',mode=mode,train_rows=len(tr),train_sites=len(group),input_features=len(cols),fit_predict_seconds=time.perf_counter()-ts,score_semantics='monotone_rank_score_not_probability'))
        for w in (.25,.5):self.add(base+'_rankblend_'+str(w).replace('.','p'),expit(logit(np.clip(self.q[base].to_numpy(),1e-6,1-1e-6))+w*z),dict(algorithm='fixed_logit_plus_within_site_rank',mode=mode,rank_weight=w,score_semantics='ranking_only'))
        gc.collect()
    def finish(self,contrasts):
        self.q.to_csv(self.out/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});report(self.q,self.models,contrasts,self.out,self.a)


def pairs_frame(v,models):
    keys=['sid','block'];h=v[v.y_true==1][keys+models];l=v[v.y_true==0][['sid']+models];return h.merge(l,on='sid',suffixes=('_h','_l'))


def report(q,models,contrasts,out,a):
    q=q[q.clear].copy();rows=[];top=[];within=[];reg=[];intervals=[];cell_delta=[]
    cohorts={'core':q[q.core],'historical':q[q.core&q.historical],'other_core':q[q.core&~q.historical]}
    novel=q[~q.core]
    for r in REGIONS[1:]:
        if (novel.region==r).any():cohorts[r]=novel[novel.region==r]
    if len(novel):cohorts['non_island']=novel
    contrasts=[(x,y) for x,y in contrasts if x in models and y in models]
    for cohort,v in cohorts.items():
        if not len(v):continue
        for cell,w in [('ALL',v),*v.groupby('cell_type',sort=False)]:
            y=w.y_true.to_numpy(int);prev=y.mean()
            for m in models:
                p=w[m].to_numpy();res=metric(y,p);rows.append(dict(cohort=cohort,cell=cell,model=m,n=len(y),positive=int(y.sum()),prevalence=prev,ap_lift=res['ap']/prev if prev else np.nan,**res))
                if cell=='ALL':
                    order=np.argsort(-p,kind='stable')
                    for f in (.01,.05,.1):
                        k=max(1,int(np.ceil(f*len(y))));cut=p[order[k-1]];gt=p>cut;tie=p==cut;hits=y[gt].sum()+(k-gt.sum())*y[tie].mean();top.append(dict(cohort=cohort,model=m,fraction=f,k=k,precision=hits/k,recall=hits/y.sum() if y.sum() else np.nan,lift=hits/k/prev if prev else np.nan))
        pair=pairs_frame(v,models);pr={}
        for m in models:
            diff=pair[m+'_h'].to_numpy()-pair[m+'_l'].to_numpy();z=(diff>0)+.5*(diff==0);pr[m]=z;within.append(dict(cohort=cohort,model=m,pairs=len(z),mixed_sites=pair.sid.nunique(),concordance=z.mean() if len(z) else np.nan))
        # Region-level high-state fraction, per cell x non-overlapping genomic window; no reconstruction claim.
        for bp in (1000,5000,10000):
            w=v.assign(window=(v.pos_based-1)//bp);g=w.groupby(['chrom','window','cell_type']);z=g[['y_true','signal']+models].mean();z['n']=g.size();z=z[z.n>=3]
            for c,ww in [('ALL',z),*z.groupby(level='cell_type')]:
                for m in models:reg.append(dict(cohort=cohort,cell=c,window_bp=bp,model=m,windows=len(ww),rho_high_fraction=spearmanr(ww.y_true,ww[m]).statistic if len(ww)>2 else np.nan,rho_continuous_reference=spearmanr(ww.signal,ww[m]).statistic if len(ww)>2 else np.nan))
        # Prespecified contrasts only, shared block resamples, pooled core and supplementary pooled non-island.
        if cohort not in ('core','historical','non_island') or not contrasts or v.y_true.nunique()!=2:continue
        used=list(dict.fromkeys(x for c in contrasts for x in c));y=v.y_true.to_numpy(int);block,levels=pd.factorize(v.block,sort=True);nb=len(levels);cal={m:FastMetric(y,v[m].to_numpy()) for m in used};point={m:cal[m].calc(np.ones(len(y))) for m in used};sim=np.empty((a.bootstrap,len(used),3));rng=np.random.default_rng(a.seed+412)
        pblocks=pd.Index(levels).get_indexer(pair.block);pairn=np.bincount(pblocks,minlength=nb) if len(pair) else np.zeros(nb);psum={m:np.bincount(pblocks,weights=pr[m],minlength=nb) if len(pair) else np.zeros(nb) for m in used}
        for b in range(a.bootstrap):
            bw=np.bincount(rng.integers(nb,size=nb),minlength=nb);w=bw[block];pn=np.dot(bw,pairn)
            for j,m in enumerate(used):sim[b,j,:2]=cal[m].calc(w);sim[b,j,2]=np.dot(bw,psum[m])/pn if pn else np.nan
        for x,y in contrasts:
            for k,met in enumerate(('auc','ap','within_site')):
                diff=sim[:,used.index(x),k]-sim[:,used.index(y),k];diff=diff[np.isfinite(diff)];lo,hi=np.quantile(diff,[.025,.975]) if len(diff) else (np.nan,np.nan);delta=point[x][k]-point[y][k] if k<2 else (pr[x].mean()-pr[y].mean() if len(pair) else np.nan);intervals.append(dict(cohort=cohort,left=x,right=y,metric=met,delta=delta,ci_low=lo,ci_high=hi,draws=len(diff),blocks=nb))
        del cal,sim,pr,pair;gc.collect()
    mt=pd.DataFrame(rows);mt.to_csv(out/'metrics.csv',index=False);table(out/'topk.csv',top);table(out/'within_site.csv',within);table(out/'regional_metrics.csv',reg);table(out/'paired_development_intervals.csv',intervals)
    mt[mt.cell!='ALL'].groupby(['cohort','model'])[['auc','ap','ap_lift']].mean().reset_index().to_csv(out/'macro_metrics.csv',index=False)
    for met in ('auc','ap'):
        w=mt.pivot_table(index=['cohort','cell'],columns='model',values=met)
        for x,y in contrasts:
            if x in w and y in w:cell_delta.extend(dict(cohort=c,cell=ct,metric=met,left=x,right=y,delta=v) for (c,ct),v in (w[x]-w[y]).items())
    table(out/'per_cell_deltas.csv',cell_delta)


def legacy_experiment(d,sx,stat,dx,names,a,out,ds):
    out.mkdir(exist_ok=True);n=len(d.sites);ft=np.flatnonzero(d.split=='train');va=np.flatnonzero(d.split=='val');r=ModelRun(d,sx,stat,dx,names,ft,va,n,a,out,ds);pf=PriorFactory(d,sx,stat,n,a,out,ds);ps=pf.get(ft,va,ft,'full_recurrent');pm=pf.get(ft,va,ft,'full_multi',True)
    r.fit_model('direct_matched',ft,{},shap=True);r.fit_model('dynamic_extended',ft,{},'dynamic');r.fit_model('two_stage_extended',ft,ps,'full');r.fit_model('two_stage_compressed',ft,ps,'dynamic',shap=True);r.fit_model('multi_compressed',ft,pm,'dynamic');r.fit_model('compressed_no_interactions',ft,ps,'dynamic_ps_only')
    # Limited static bypass: fixed low-dimensional biological summary, no development-label feature selection.
    sub=[i for i,x in enumerate(stat) if x.startswith(('seq_500_','seq_1000_','cpg_region_','BIO_')) and not x.startswith('BIO_kmer')]
    # Cap on predeclared names/order, not supervised feature importance.
    sub=sub[:24]
    if sub:r.fit_model('partial_static_two_stage',ft,ps,'full',subset=sub);table(out/'partial_static_features.csv',[dict(feature=stat[i]) for i in sub])
    if not a.quick:
        r.fit_model('direct_cat',ft,{},algo='cat',policy='natural',config=1 if ds=='Brain' else 0);r.fit_model('direct_xgb',ft,{},algo='xgb',policy='natural',config=1 if ds=='Brain' else 0)
    r.ranking('direct_rank',ft,{},'direct','direct_matched');r.ranking('compressed_rank',ft,ps,'dynamic','two_stage_compressed')
    contrasts=[('two_stage_compressed',x) for x in ('direct_matched','dynamic_extended','two_stage_extended','direct_cat','direct_xgb')]+[('multi_compressed','two_stage_compressed'),('two_stage_compressed','compressed_no_interactions'),('partial_static_two_stage','two_stage_compressed'),('compressed_rank','direct_rank'),('two_stage_compressed_rankblend_0p25','two_stage_compressed'),('two_stage_compressed_rankblend_0p25','direct_matched_rankblend_0p25'),('two_stage_compressed_rankblend_0p25','cell_frequency')]
    # Nested block subsets. Fit their own thresholds for training, keep core development labels fixed.
    blocks=np.random.default_rng(a.seed+1400).permutation(np.unique(d.g[ft]));learn=[]
    for frac in (.25,.5):
        f=ft[np.isin(d.g[ft],blocks[:max(a.folds,int(len(blocks)*frac))])];tag=str(int(frac*100));t,_=threshold(d,f);p=pf.get(f,va,f,'learn_'+tag)
        for name,mode,pp in [('direct','direct',{}),('dynamic','dynamic',{}),('compressed','dynamic',p)]:r.fit_model('learn_'+name+'_'+tag,f,pp,mode,train_threshold=t)
        contrasts += [('learn_compressed_'+tag,'learn_direct_'+tag),('learn_compressed_'+tag,'learn_dynamic_'+tag)]
    for frac,mp in [(25,['learn_direct_25','learn_dynamic_25','learn_compressed_25']),(50,['learn_direct_50','learn_dynamic_50','learn_compressed_50']),(100,['direct_matched','dynamic_extended','two_stage_compressed'])]:
        for kind,m in zip(('direct','dynamic','compressed'),mp):learn.extend(dict(fraction=frac,kind=kind,**x) for x in r.rows if x['model']==m)
    table(out/'learning_curve.csv',learn);r.finish(contrasts)


def common_experiment(d,sx,stat,dx,names,ncore,a,out,ds):
    out.mkdir(exist_ok=True);allids=np.arange(len(d.sites));fit=np.flatnonzero((d.split=='train')&(allids<ncore));val=np.flatnonzero(d.split=='val');isle=np.flatnonzero((d.split=='train')&(allids>=ncore)&(d.cpg_region=='island')&(np.isfinite(d.h).sum(1)>=3));outside=np.flatnonzero((d.split=='train')&(d.cpg_region!='island')&(allids>=ncore)&(np.isfinite(d.h).sum(1)>=1));fx=np.sort(np.r_[fit,isle]);fr=np.sort(np.r_[fx,outside]);r=ModelRun(d,sx,stat,dx,names,fit,val,ncore,a,out,ds);pf=PriorFactory(d,sx,stat,ncore,a,out,ds)
    table(out/'training_cohorts.csv',[dict(cohort=x,sites=len(f),core_sites=int((f<ncore).sum()),blocks=len(np.unique(d.g[f])),clear_rows=len(row_ids(d,f,r.clear))) for x,f in [('core',fit),('island_extension',isle),('expanded_island',fx),('non_island_extension',outside),('expanded_all',fr)]])
    # No outcome-based selection of novel validation coordinates; record all attrition before clear-state metrics.
    attr=[]
    for (part,region,cohort),ids in pd.DataFrame(dict(split=d.split,region=d.cpg_region,cohort=np.where(allids<ncore,'core','novel'))).groupby(['split','region','cohort']).groups.items():
        if part=='reserved':continue
        ids=np.asarray(ids);h=d.h[ids];mc=d.center[ids];hi,cl=states(h,r.t)
        for j,c in enumerate(d.cells):
            paired=np.isfinite(h[:,j])&d.input_ok[ids,j];valid=paired&np.isfinite(mc[:,j]);clj=cl[:,j]&paired;attr.append(dict(split=part,region=region,cohort=cohort,cell=c,sites=len(ids),mc_observed=int(np.isfinite(mc[:,j]).sum()),paired_observed=int(paired.sum()),clear=int(clj.sum()),positive=int((hi[:,j]&paired).sum()),zero_hmc=int((paired&(h[:,j]==0)).sum()),mc_hmc_spearman=spearmanr(mc[valid,j],h[valid,j]).statistic if valid.sum()>2 else np.nan))
    table(out/'cohort_attrition_and_biology.csv',attr)
    p=pf.get(fit,val,fit,'core');r.fit_model('core_direct',fit,{});r.fit_model('core_dynamic',fit,{},'dynamic');r.fit_model('core_compressed',fit,p,'dynamic',shap=True)
    contrasts=[('core_compressed','core_direct'),('core_compressed','core_dynamic')]
    if len(isle):
        pe=pf.get(fx,val,fit,'island_expansion');r.fit_model('island_aux_compressed',fit,pe,'dynamic');r.fit_model('island_expanded_direct',fx,{});r.fit_model('island_expanded_dynamic',fx,{},'dynamic');r.fit_model('island_expanded_compressed',fx,pe,'dynamic');contrasts += [('island_aux_compressed','core_compressed'),('island_expanded_compressed','island_expanded_direct'),('island_expanded_compressed','island_expanded_dynamic'),('island_expanded_compressed','island_aux_compressed'),('island_expanded_direct','core_direct')]
    if len(outside):
        pr=pf.get(fr,val,fit,'regional_expansion');r.fit_model('regional_expanded_direct',fr,{});r.fit_model('regional_expanded_dynamic',fr,{},'dynamic');r.fit_model('regional_expanded_compressed',fr,pr,'dynamic',shap=True);contrasts += [('regional_expanded_compressed','regional_expanded_direct'),('regional_expanded_compressed','regional_expanded_dynamic'),('regional_expanded_compressed','core_compressed'),('regional_expanded_direct','core_direct')]
        if not a.quick:r.fit_model('regional_direct_cat',fr,{},algo='cat',policy='natural',config=1 if ds=='Brain' else 0);r.fit_model('regional_direct_xgb',fr,{},algo='xgb',policy='natural',config=1 if ds=='Brain' else 0);contrasts += [('regional_expanded_compressed','regional_direct_cat'),('regional_expanded_compressed','regional_direct_xgb')]
    r.finish(contrasts)


def common_dynamic(mc,arr):
    base,names=raw_context(mc);parts=[base,arr];names+=WINDOW_NAMES
    for i,r in enumerate((100,500,2000,10000,50000)):
        v=arr[:,:,i*4];ok=np.isfinite(v);n=ok.sum(1);mu=np.divide(np.where(ok,v,0).sum(1),n,out=np.full(len(n),np.nan),where=n>0);sd=np.sqrt(np.divide(np.where(ok,(v-mu[:,None])**2,0).sum(1),n,out=np.full(len(n),np.nan),where=n>0));delta=v-mu[:,None];z=np.divide(delta,sd[:,None],out=np.zeros_like(delta),where=sd[:,None]>1e-8);z[~ok]=np.nan;parts.append(np.stack([delta,z],axis=2).astype(np.float32));names.extend([f'raw_region_delta_{r}',f'raw_region_z_{r}'])
    parts.append(np.zeros((*mc.shape,2),np.float32));names+=['raw_cell_delta','raw_cell_z']
    return np.concatenate(parts,axis=2),names


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--phase',choices=['both','legacy','expansion'],default='both');p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--threads',type=int,default=4);p.add_argument('--folds',type=int,default=3);p.add_argument('--prior-iters',type=int,default=180);p.add_argument('--rounds',type=int,default=350);p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--extra-island',type=int,default=60000);p.add_argument('--per-region',type=int,default=20000);p.add_argument('--min-mc-types',type=int,default=3);p.add_argument('--quick',action='store_true');p.add_argument('--cache-dir');p.add_argument('--include-predictions',action='store_true')
    for x in ('pbmc-features','pbmc-wide','brain-fasta','pbmc-fasta','brain-gtf','pbmc-gtf','brain-wig-dir','pbmc-wig-dir','brain-cpg-islands','pbmc-cpg-islands'):p.add_argument('--'+x)
    a=p.parse_args();require(a.folds>=2 and min(a.threads,a.prior_iters,a.rounds,a.bootstrap)>0 and a.extra_island>=0 and a.per_region>=0 and 1<=a.min_mc_types<=5,'Invalid settings');root=Path(a.root).resolve();out=root/'revision_results/expansion_development'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);cache=Path(a.cache_dir) if a.cache_dir else root/'revision_results/expansion_track_cache';cache=cache if cache.is_absolute() else root/cache;save_json(out/'settings.json',vars(a));status={};print('OUTPUT',out,flush=True)
    for ds in (['PBMC','Brain'] if a.dataset=='both' else [a.dataset]):
        dest=out/ds;dest.mkdir();s={};status[ds]=s
        try:
            with threadpool_limits(limits=a.threads):
                d=(load_pbmc if ds=='PBMC' else load_brain)(root,a,dest);d.sites=d.sites.reset_index(drop=True);d.g=np.asarray(d.g).astype(str);d.split=np.asarray(d.split).astype(str);block_map(d);nc=len(d.sites)
                d.sites.assign(block=d.g,split=d.split).to_csv(dest/'core_split.csv.gz',index=False)
                def path(v,default):
                    z=Path(v or default);return z if z.is_absolute() else root/z
                fa=path(a.brain_fasta if ds=='Brain' else a.pbmc_fasta,'data/GRCm38.fa' if ds=='Brain' else 'data/hg38.fa');gtf=path(a.brain_gtf if ds=='Brain' else a.pbmc_gtf,'data/gencode.vM25.annotation.gtf' if ds=='Brain' else 'data/gencode.v49.annotation.gtf');cp=discover_cpg_islands(root,ds,a.brain_cpg_islands if ds=='Brain' else a.pbmc_cpg_islands);save_json(dest/'reference_assets.json',dict(fasta=fingerprint(fa),gtf=fingerprint(gtf) if gtf.is_file() else str(gtf),islands=fingerprint(cp)))
                # Legacy-only reruns avoid sampling new coordinates but use the same cache.
                ar=SimpleNamespace(**vars(a));
                if a.phase=='legacy':ar.extra_island=ar.per_region=0
                sites,extra,mc,hm,arr,islands=prepare_raw(root,ds,d,fa,cp,ar,dest,cache/ds);s['track_and_reconciliation']='complete';s['novel_sampled_sites']=len(extra);save_json(out/'status.json',status)
                if a.phase in ('both','legacy'):
                    ld=dest/'legacy_core';ld.mkdir();f=fasta_features(d.sites,fa,ld);cf,ca=cpg_island_features(d.sites,cp,ld);d.cpg_region=ca.cpg_region.to_numpy(object);require((d.cpg_region=='island').all(),'Legacy core region differs from audited island cohort');stat=d.sx.columns.tolist()+f.columns.tolist()+cf.columns.tolist();sx=np.concatenate([d.sx.to_numpy(np.float32),f.to_numpy(np.float32),cf.to_numpy(np.float32)],axis=1);require(len(stat)==len(set(stat)),'Duplicate legacy feature names');rc,rn=raw_context(mc[:nc]);dx=np.concatenate([d.dx,rc,arr[:nc]],axis=2);names=d.dynamic.copy()+rn+WINDOW_NAMES;legacy_experiment(d,sx,stat,dx,names,a,ld,ds);s['legacy_core']='complete';del f,cf,sx,dx,rc;gc.collect();save_json(out/'status.json',status)
                if a.phase in ('both','expansion'):
                    ed=dest/'common_expansion';ed.mkdir();require(gtf.is_file(),f'Missing GTF {gtf}');sx,stat,region,multi=common_static(sites,fa,gtf,islands,ed);require((region[:nc]=='island').all(),'Core region mismatch with independent annotation');require(np.array_equal(region[nc:],extra.region.to_numpy()),'Novel region annotation mismatch');del multi
                    h=np.where(np.isfinite(mc),hm,np.nan);h[:nc]=d.h;h[:nc][d.split=='reserved']=np.nan;input_ok=np.isfinite(mc);input_ok[:nc]=d.input_ok;input_ok[:nc][d.split=='reserved']=False
                    dc=SimpleNamespace(sites=sites,cells=d.cells,g=np.r_[d.g,extra.block.astype(str).to_numpy()],split=np.r_[d.split,extra.split.astype(str).to_numpy()],historical=np.r_[d.historical,np.zeros(len(extra),bool)],center=mc,h=h,input_ok=input_ok,cpg_region=region)
                    for x in ('train','val','reserved'):
                        require(not set(dc.g[dc.split==x])&set(dc.g[dc.split!=x]),'Expanded cohort block leakage')
                    del d,hm;gc.collect();dx,names=common_dynamic(mc,arr);del arr;gc.collect();common_experiment(dc,sx,stat,dx,names,nc,a,ed,ds);s['common_expansion']='complete';del dc,dx,sx,mc;gc.collect()
                s['stage']='complete'
        except Exception as e:
            s['stage']='blocked';s['error']=str(e);(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',ds,str(e),flush=True);gc.collect()
        finally:save_json(out/'status.json',status)
    zp=out/'expansion_summary.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f!=zp and (a.include_predictions or f.name!='development_predictions.csv.gz'):z.write(f,f.relative_to(out))
    print('RETURN:',zp,flush=True);return int(any(s.get('stage')!='complete' for s in status.values()))
if __name__=='__main__':sys.exit(main())
