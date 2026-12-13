"""5hmC2Stage WIG extension: development-only targeted experiments.
Raw processed 5mC WIG neighborhoods are aligned before feature use; reserved set is untouched.
"""
import argparse, gc, json, math, sys, traceback, zipfile, hashlib, re
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from scipy.stats import spearmanr, mannwhitneyu
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from bio_features import neighbor, fasta_features, genomic, find_asset, export_motif_fasta
from pbmc_data import setup as pbmc_setup
from wig_features import build_wig_features, discover_cpg_islands, cpg_island_features

INTER=['mC_site_this_cell','mC_promoter_this_cell','mC_site_z','mC_site_minus_promoter','raw_dyad_mc','raw_site_z']
MARKERS={'Brain':'Aqp4 Gfap Slc1a3 Slc17a7 Camk2a Gad1 Gad2 Mbp Plp1 Mog Cx3cr1 P2ry12 Pdgfra Cspg4'.split(), 'PBMC':'MS4A1 CD79A LST1 CD14 NKG7 KLRD1 CCR7 SELL TCF7 FOXP3 IL2RA CTLA4'.split()}

def require(ok,msg):
    if not ok:raise ValueError(msg)
def save_json(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf8')
def table(path,rows):pd.DataFrame(rows).to_csv(path,index=False)
def log(*x):print(*x,flush=True)
def groups(s):return (s.chrom.astype(str)+'|'+((s.pos_based-1)//10000).astype(str)).to_numpy()
def partition(g,seed):
    draw={b:int.from_bytes(hashlib.sha256(f'{seed}|{b}'.encode()).digest()[:8],'big')/2**64 for b in np.unique(g)}
    u=np.array([draw[b] for b in g]);return np.where(u<.6,'train',np.where(u<.8,'val','reserved'))
def resolve(root,p):
    p=Path(p);return p if p.is_absolute() else root/p

def load_pbmc(root,a,out):
    features=resolve(root,a.pbmc_features) if a.pbmc_features else None
    wide=resolve(root,a.pbmc_wide) if a.pbmc_wide else None
    if features is None:
        for f in sorted((root/'revision_results/pbmc_full_annotation').glob('*/annotation_status.json'),reverse=True):
            q=json.loads(f.read_text(encoding='utf8'))
            if q.get('status')=='ready':
                p=Path(q['features']); p=p if p.is_file() else f.parent/'rebuilt_pbmc_features.csv.gz'
                if p.is_file():features=p;break
        require(features is not None,'No completed PBMC full annotation. Run run_pbmc_full_annotation.py --prepare-only or supply --pbmc-features.')
    d=pbmc_setup(root,SimpleNamespace(wide=str(wide) if wide else None,features=str(features)),out)
    d.cells=['B','Monocytes','NK','T_naive','T_reg'];d.sx=d.sx.astype('float32');d.g=groups(d.sites);d.split=partition(d.g,a.seed);d.historical=d.historical if d.historical is not None else np.zeros(len(d.sites),bool)
    d.input_ok=np.isfinite(d.center);d.source=str(features);return d

def load_brain(root,a,out):
    helper=root/'brain_block_grid'
    require((helper/'run_brain_next.py').is_file(),'Extract the existing Brain_block_sensitivity_code.zip into brain_block_grid first.')
    sys.path[:0]=[str(helper),str(root)]
    import run_brain_next as b
    p=b.load_project(root); s=b.split_for(p,a.seed);static=p.x1.columns.tolist();dynamic=[c for c in p.x.columns if c not in static and not c.startswith('ct_')]
    require(all(c.startswith(('mC_','cell_mc_')) or c=='5mc_signal' for c in dynamic),'Unexpected Brain dynamic input')
    n,k=p.h.shape;dx=np.full((n,k,len(dynamic)),np.nan,np.float32);dx[p.sid,p.ct]=p.x[dynamic].to_numpy(np.float32)
    found=np.zeros((n,k),bool);found[p.sid,p.ct]=True
    # Use original raw center for fitting-only cell summaries; row eligibility requires archived row.
    center=np.asarray(p.v,dtype=np.float32).copy();input_ok=found&np.isfinite(center)
    h=np.where(input_ok,p.h,np.nan)
    require(np.array_equal(np.isfinite(h),np.isfinite(p.h)),'Brain reference/input eligibility mismatch')
    d=SimpleNamespace(sites=p.st[p.core.K].copy(),sx=p.x1.reset_index(drop=True).astype('float32'),dx=dx,dynamic=dynamic,center=center,h=h,cells=list(p.core.CELLS),g=s.block.to_numpy(),split=s.split.replace({'test':'reserved'}).to_numpy(),historical=s.legacy.to_numpy(bool),input_ok=input_ok,source=str(p.base))
    del p;gc.collect();return d

def threshold(d,fit):
    ts=[];audit=[]
    for j,c in enumerate(d.cells):
        v=d.h[fit,j];v=v[np.isfinite(v)];t=.1;method='fallback'; means=[np.nan]*2; weights=[np.nan]*2; sd=[np.nan]*2
        if len(v)>=500 and len(np.unique(v))>=2:
            try:
                gm=GaussianMixture(n_components=2,random_state=42).fit(v[:,None]);idx=np.argsort(gm.means_.ravel());mm=gm.means_.ravel()[idx]
                if gm.converged_ and mm[1]>mm[0]>=0 and np.isfinite(mm).all():
                    means=mm;weights=gm.weights_[idx];sd=np.sqrt(gm.covariances_.reshape(-1)[idx]);t=float(mm.mean());method='gmm'
            except (ValueError,FloatingPointError,np.linalg.LinAlgError):pass
        ts.append(t);positive=v[v>0];audit.append(dict(cell=c,observed=len(v),zeros=int((v==0).sum()),weak=int(((v>0)&(v<=t)).sum()),high=int((v>t).sum()),threshold=t,method=method,mean_low=means[0],mean_high=means[1],weight_low=weights[0],weight_high=weights[1],sd_low=sd[0],sd_high=sd[1],separation=(means[1]-means[0])/max(1e-8,np.sqrt((sd[0]**2+sd[1]**2)/2)),nonzero_q25=np.quantile(positive,.25) if len(positive) else np.nan,nonzero_q50=np.quantile(positive,.5) if len(positive) else np.nan,nonzero_q75=np.quantile(positive,.75) if len(positive) else np.nan))
    return np.asarray(ts),audit

def states(h,t):
    high=np.isfinite(h)&(h>t);clear=np.isfinite(h)&(high|(h==0));return high,clear

def diagnostics(d,fit,val,t,au,out):
    table(out/'gmm_diagnostics.csv',au)
    fs=[]
    for i,c in enumerate(d.sx.columns):
        z=d.sx.iloc[fit,i].to_numpy(float);f=z[np.isfinite(z)];fs.append(dict(role='static',feature=c,n=len(z),finite=len(f),zero=(f==0).sum(),std=np.std(f) if len(f) else np.nan))
    for i,c in enumerate(d.dynamic):
        z=d.dx[fit,:,i].ravel();f=z[np.isfinite(z)];fs.append(dict(role='dynamic',feature=c,n=len(z),finite=len(f),zero=(f==0).sum(),std=np.std(f) if len(f) else np.nan))
    table(out/'feature_qc.csv',fs)
    q=[];hist=[];h,c=states(d.h,t)
    for name,ix in [('train',fit),('development',val)]:
        for j,cell in enumerate(d.cells):
            for cohort,ids in [('all',ix),('historical',ix[d.historical[ix]]),('other',ix[~d.historical[ix]])]:
                x=d.h[ids,j];v=d.center[ids,j];z=x[np.isfinite(x)];m=v[np.isfinite(v)];ok=np.isfinite(x)&np.isfinite(v);q.append(dict(split=name,cohort=cohort,cell=cell,sites=len(ids),observed=len(z),zeros=int((z==0).sum()),weak=int(((z>0)&(z<=t[j])).sum()),high=int((z>t[j]).sum()),missing=int((~np.isfinite(x)).sum()),mc_observed=len(m),mc_min=np.min(m) if len(m) else np.nan,mc_max=np.max(m) if len(m) else np.nan,hmc_max=np.max(z) if len(z) else np.nan,mc_hmc_spearman=spearmanr(v[ok],x[ok]).statistic if ok.sum()>3 else np.nan))
        tmp=pd.DataFrame({'observed':np.isfinite(d.h[ix]).sum(1),'clear':c[ix].sum(1),'high':h[ix].sum(1)}).value_counts().reset_index(name='sites');tmp['split']=name;hist.append(tmp)
    table(out/'label_counts.csv',q);pd.concat(hist).to_csv(out/'site_label_counts.csv',index=False)
    pd.DataFrame(d.center[fit],columns=d.cells).corr(method='spearman').to_csv(out/'training_mc_cell_correlation.csv')
    # Stage-2 threshold retraining is a distinct task; no replacement of fixed endpoint.
    table(out/'threshold_alternatives_train_only.csv',[dict(cell=c,gmm=t[j],gmm_08=.8*t[j],gmm_12=1.2*t[j],nonzero_median=au[j]['nonzero_q50']) for j,c in enumerate(d.cells)])

def prior_targets(d,fit,t,kind):
    h,c=states(d.h[fit],t);p=h.sum(1);n=np.isfinite(d.h[fit]).sum(1);k=c.sum(1)
    # Historical Stage 1 treats observed weak nonzero as not-high in denominator.
    if kind=='recurrent':eligible=n>=5; y=np.where(p==0,0,np.where(p>=.3*n,1,-1));eligible &= y>=0
    elif kind=='strict50':eligible=n>=5;y=np.where(p==0,0,np.where(p>=.5*n,1,-1));eligible &= y>=0
    elif kind=='any':eligible=n>=5;y=(p>0).astype(int)
    elif kind=='fraction':eligible=n>=5;y=np.divide(p,n,out=np.zeros(len(n),float),where=n>0)
    elif kind=='clear_fraction':eligible=(n>=5)&(k>=3);y=np.divide(p,k,out=np.zeros(len(n),float),where=k>0)
    else:raise ValueError(kind)
    return fit[eligible],y[eligible]

def sample_binary(ids,y,ratio,seed):
    pp=np.flatnonzero(y==1);nn=np.flatnonzero(y==0);require(len(pp)>1 and len(nn)>1,'Missing binary training class')
    rng=np.random.default_rng(seed);w=None
    if ratio in ('1','3','5'):
        nn=rng.choice(nn,min(len(nn),int(ratio)*len(pp)),replace=False);sel=rng.permutation(np.r_[pp,nn]);return ids[sel],y[sel],None
    if ratio=='weighted':w=np.where(y==1,len(nn)/len(pp),1.)
    return ids,y,w

def fit_prior(d,sx,fit,score,t,kind,ratio,seed,a):
    require(not set(d.g[fit])&set(d.g[score]),'Prior block overlap')
    ids,y=prior_targets(d,fit,t,kind);require(len(ids)>5,'Insufficient prior supervision')
    reg=kind.endswith('fraction'); n0=len(ids);p0=int((y>0).sum()); w=None
    if not reg:ids,y,w=sample_binary(ids,y,ratio,seed)
    kw=dict(iterations=a.prior_iters,depth=6,learning_rate=.05,l2_leaf_reg=6,random_seed=seed,thread_count=a.threads,verbose=False,allow_writing_files=False)
    model=CatBoostRegressor(loss_function='RMSE',**kw) if reg else CatBoostClassifier(loss_function='Logloss',**kw)
    model.fit(sx[ids],y,sample_weight=w);p=model.predict(sx[score]) if reg else model.predict_proba(sx[score])[:,1]
    return np.clip(p,0,1).astype('float32'),model,dict(kind=kind,ratio=ratio,eligible=n0,positive_or_nonzero=p0,used=len(ids),score_sites=len(score),block_overlap=0)

def make_prior(d,sx,fit,val,kind,ratio,a,tag,out,cache,foldcache,audit,importance):
    key=(tag,kind,ratio)
    if key in cache:return cache[key]
    ps=np.full(len(d.sites),np.nan,np.float32);keyfold=(tag,tuple(fit)) if len(fit)<50000 else (tag,len(fit),int(fit[0]),int(fit[-1]))
    if keyfold not in foldcache:
        folds=[]
        for k,(f,s) in enumerate(GroupKFold(n_splits=a.folds).split(fit,groups=d.g[fit])):
            ft,st=fit[f],fit[s];folds.append((k+1,ft,st,threshold(d,ft)[0]))
        folds.append((0,fit,val,threshold(d,fit)[0]));foldcache[keyfold]=folds
    for k,ft,st,t in foldcache[keyfold]:
        log('  prior',tag,kind,ratio,'fold',k)
        p,m,r=fit_prior(d,sx,ft,st,t,kind,ratio,a.seed+100*k,a);ps[st]=p;audit.append(dict(tag=tag,fold=k,**r))
        if k==0:
            imp=m.get_feature_importance();importance.extend(dict(tag=tag,kind=kind,ratio=ratio,feature=c,importance=float(v)) for c,v in zip(d._static_names,imp))
            # Compare the actual stage-1 target, including fraction MAE and rank.
            ev,yy=prior_targets(d,val,t,kind); pp=ps[ev]
            r.update(tag=tag,fold='development_target',target_n=len(ev))
            if kind.endswith('fraction'):
                r.update(mae=float(np.mean(abs(pp-yy))),rho=spearmanr(pp,yy).statistic)
            else:r.update(**metric(yy,pp))
            audit.append(r)
        del m
    require(np.isfinite(ps[np.r_[fit,val]]).all(),'Missing OOF prior');cache[key]=ps;table(out/'prior_audit.csv',audit);table(out/'prior_importance.csv',importance);return ps

def metric(y,p):
    y=np.asarray(y);p=np.asarray(p);require(np.isfinite(p).all(),'Nonfinite prediction on eligible records')
    if len(y)==0 or len(np.unique(y))<2:return dict(auc=np.nan,ap=np.nan)
    return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)))

def row_matrix(d,sx,dx,names,fit,ids,mode,ps):
    k=len(d.cells);i,j=np.divmod(ids,k);arr=dx[i,j].copy();v=d.center[fit];means=np.nanmean(v,axis=0);std=np.nanstd(v,axis=0);q90=np.nanquantile(v,.9,axis=0)
    for c,z in [('cell_mc_mean',means),('cell_mc_std',std),('cell_mc_q90',q90)]:
        if c in names:arr[:,names.index(c)]=z[j]
    if 'raw_cell_delta' in names:arr[:,names.index('raw_cell_delta')]=arr[:,names.index('raw_dyad_mc')]-means[j]
    if 'raw_cell_z' in names:
        delta=arr[:,names.index('raw_dyad_mc')]-means[j];arr[:,names.index('raw_cell_z')]=np.divide(delta,std[j],out=np.zeros_like(delta),where=std[j]>1e-8)
    if 'cell_mc_mean_x_site_mC' in names:arr[:,names.index('cell_mc_mean_x_site_mC')]=means[j]*arr[:,names.index('mC_site_this_cell')]
    parts=[arr,np.eye(k,dtype='float32')[j]];cols=names+['ct_'+c for c in d.cells]
    if mode not in ('dynamic','dynamic_ps_only'):parts.insert(0,sx[i]);cols=d._static_names+cols
    for pname,p in ps.items():
        pp=p[i,None];parts.append(pp);cols.append(pname)
        for c in INTER if mode not in ('ps_only','dynamic_ps_only') else []:
            if c in names:parts.append(pp*arr[:,names.index(c),None]);cols.append(pname+'_x_'+c)
    X=np.concatenate(parts,axis=1).astype(np.float32,copy=False);X[~np.isfinite(X)]=np.nan;return X,cols

def class_rows(ids,y,policy,seed,k):
    if policy in ('1','3'):return sample_binary(ids,y[ids],policy,seed)
    yy=y[ids];w=None;spw=(yy==0).sum()/max(1,(yy==1).sum())
    if policy=='weighted':w=np.where(yy==1,spw,1.)
    if policy=='sqrt':w=np.where(yy==1,np.sqrt(spw),1.)
    if policy=='cell_weighted':
        w=np.ones(len(ids));ct=ids%k
        for j in range(k):
            s=ct==j;pos=(s&(yy==1)).sum();neg=(s&(yy==0)).sum()
            if pos and neg:w[s&(yy==1)]=(pos+neg)/(2*pos);w[s&(yy==0)]=(pos+neg)/(2*neg)
    return ids,yy,w

def train_row(d,sx,dx,names,fit,tr,score,y,mode,ps,algo,policy,config,a):
    tr,yy,w=class_rows(tr,y,policy,a.seed,len(d.cells));A,cols=row_matrix(d,sx,dx,names,fit,tr,mode,ps);B,_=row_matrix(d,sx,dx,names,fit,score,mode,ps)
    if algo=='lgb':
        leaves,child,reg=((31,80,5.) if config==0 else (63,40,1.))
        m=lgb.LGBMClassifier(n_estimators=a.rounds,learning_rate=.05,num_leaves=leaves,min_child_samples=child,reg_lambda=reg,colsample_bytree=.8,subsample=.8,subsample_freq=1,n_jobs=a.threads,random_state=a.seed,verbosity=-1)
    elif algo=='cat':m=CatBoostClassifier(iterations=a.rounds,depth=6 if config==0 else 8,learning_rate=.05,l2_leaf_reg=6,thread_count=a.threads,random_seed=a.seed,verbose=False,allow_writing_files=False)
    elif algo=='xgb':
        from xgboost import XGBClassifier
        m=XGBClassifier(n_estimators=a.rounds,max_depth=4 if config==0 else 6,learning_rate=.05,reg_lambda=5 if config==0 else 1,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=a.threads,random_state=a.seed,eval_metric='logloss')
    else:raise ValueError(algo)
    m.fit(A,yy,sample_weight=w);p=m.predict_proba(B)[:,1];del A,B;gc.collect();return p,m,cols,len(tr)

def summarize(q,models,out,dataset):
    q=q[q.clear].copy(); rows=[];top=[];within=[];reg=[];cov=[];sim=[];markers=[]
    for cohort,v in [('all',q),('historical',q[q.historical]),('other',q[~q.historical])]:
        for cell,z in [('ALL',v),*v.groupby('cell_type',sort=False)]:
            y=z.y_true.to_numpy(int);n=len(y);prev=float(y.mean()) if n else np.nan
            if not n:continue
            for model in models:
                p=z[model].to_numpy();r=metric(y,p);rows.append(dict(cohort=cohort,cell=cell,model=model,n=n,positive=int(y.sum()),prevalence=prev,**r,ap_lift=r['ap']/prev if prev else np.nan))
                order=np.argsort(-p,kind='stable')
                for frac in (.01,.05,.1):
                    k=max(1,int(np.ceil(frac*n)));cut=p[order[k-1]];above=p>cut;tie=p==cut; # fractional ties avoid arbitrary ordering
                    hits=y[above].sum()+(k-above.sum())*y[tie].mean();prec=hits/k;top.append(dict(cohort=cohort,cell=cell,model=model,fraction=frac,n=n,k=k,precision=prec,recall=hits/y.sum() if y.sum() else np.nan,lift=prec/prev if prev else np.nan))
        # Same CpG high vs low pairs (all mixed sites).
        h=v[v.y_true==1][['sid','cell_type',*models]];l=v[v.y_true==0][['sid','cell_type',*models]];pairs=h.merge(l,on='sid',suffixes=('_high','_low'))
        for m in models:
            z=pairs[m+'_high']-pairs[m+'_low'];within.append(dict(cohort=cohort,model=m,pairs=len(z),concordance=((z>0).sum()+.5*(z==0).sum())/len(z) if len(z) else np.nan))
    table(out/'metrics.csv',rows);table(out/'topk.csv',top);table(out/'within_site.csv',within)
    for col in ['region','cpg_region','coverage_bin','neighbor_bin','promoter_available']:
        if col not in q:continue
        for val,v in q.groupby(col,dropna=False,observed=True):
            y=v.y_true.to_numpy(int)
            for m in models:cov.append(dict(stratum=col,value=val,model=m,n=len(v),positive=int(y.sum()),prevalence=y.mean(),**metric(y,v[m])))
    table(out/'stratified_metrics.csv',cov)
    # Compare region-level high-state fraction, not continuous reconstruction. Fixed prespecified windows.
    for bp in (1000,5000,10000):
        v=q.assign(window=(q.pos_based-1)//bp);g=v.groupby(['chrom','window','cell_type']);z=g[['y_true','signal',*models]].mean();z['n']=g.size();z=z[z.n>=3]
        for cell,w in [('ALL',z),*z.groupby(level='cell_type')]:
            for m in models:
                reg.append(dict(window_bp=bp,cell=cell,model=m,windows=len(w),rho_high_fraction=spearmanr(w.y_true,w[m]).statistic if len(w)>2 else np.nan,rho_continuous_reference=spearmanr(w.signal,w[m]).statistic if len(w)>2 else np.nan))
    table(out/'regional_metrics.csv',reg)
    for m in ['signal','center_mc',*models]:
        w=q.pivot(index='sid',columns='cell_type',values=m);c=w.corr(method='spearman',min_periods=30);n=w.notna().astype(int).T@w.notna().astype(int)
        for x in c.index:
            for y in c.columns:sim.append(dict(source=m,cell1=x,cell2=y,n_common=n.loc[x,y],rho=c.loc[x,y]))
    table(out/'cell_similarity.csv',sim)
    if 'gene_name' in q:
        z=q[q.gene_name.str.upper().isin([x.upper() for x in MARKERS[dataset]]) & q.inside_assigned_gene]
        if len(z):
            g=z.groupby(['gene_name','cell_type']);w=g[['signal','y_true',*models]].mean();w['n']=g.size();w.reset_index().to_csv(out/'marker_gene_summary.csv',index=False)
    # Input-based strata: evaluate thresholds on development only, not target-based filtering.
    # Confidence-based selective risk, use absolute distance from training prevalence threshold only for ranking ambiguity? use score extremes, report both tails separately.
    # Biological region descriptive enrichment uses all clear observations and reports raw denominators; no causal interpretation.
    for region_col in ('region','cpg_region'):
        if region_col in q:
            r=q.groupby([region_col,'cell_type']).y_true.agg(['size','sum','mean']).reset_index()
            r.to_csv(out/f'{region_col}_prevalence.csv',index=False)
    mt=pd.DataFrame(rows);wide=mt.pivot_table(index=['cohort','cell'],columns='model',values='ap');wide.to_csv(out/'ap_by_cell.csv')
    contrasts=[('two_stage_extended','direct_extended'),('two_stage_extended','direct_matched'),('two_stage_extended','dynamic_extended'),('two_stage_original','prior_original'),('two_stage_extended','two_stage_original'),('two_stage_extended','two_stage_no_wig'),('direct_extended','direct_no_wig'),('two_stage_extended','two_stage_compressed')];diff=[]
    for met in ('auc','ap'):
        w=mt.pivot_table(index=['cohort','cell'],columns='model',values=met)
        for a,b in contrasts:
            if a in w and b in w:
                for (cohort,cell),v in (w[a]-w[b]).items():diff.append(dict(cohort=cohort,cell=cell,metric=met,left=a,right=b,delta=v))
    table(out/'per_cell_deltas.csv',diff)
    mt[mt.cell!='ALL'].groupby(['cohort','model'])[['auc','ap','ap_lift']].mean().reset_index().to_csv(out/'macro_metrics.csv',index=False)

def extra_report(q,out,seed,nboot):
    from fastmetric import FastMetric
    q=q[q.clear].copy(); models=['two_stage_extended','direct_extended','direct_matched','dynamic_extended','two_stage_original','direct_cat','direct_xgb','two_stage_no_wig','direct_no_wig','dynamic_wig_only','ps_only_matched'];models=[m for m in models if m in q.columns];delta=[];pr=[];quality=[]
    for cohort,w in [('all',q),('historical',q[q.historical]),('other',q[~q.historical])]:
        if w.y_true.nunique()!=2:continue
        y=w.y_true.to_numpy(int);code,bs=pd.factorize(w.block,sort=True);nb=len(bs);cal=[FastMetric(y,w[m].to_numpy()) for m in models];point=np.array([c.calc(np.ones(len(w))) for c in cal]);rng=np.random.default_rng(seed);sim=np.empty((nboot,len(models),2))
        for i in range(nboot):
            weights=np.bincount(rng.integers(nb,size=nb),minlength=nb)[code].astype(float);sim[i]=[c.calc(weights) for c in cal]
        for j,m in enumerate(models[1:],1):
            for col,name in enumerate(('auc','ap')):
                d=sim[:,0,col]-sim[:,j,col];ok=np.isfinite(d);lo,hi=np.quantile(d[ok],[.025,.975]) if ok.any() else [np.nan,np.nan];delta.append(dict(cohort=cohort,left=models[0],right=m,metric=name,delta=point[0,col]-point[j,col],ci_low=lo,ci_high=hi,draws=int(ok.sum()),blocks=nb))
        for cell,z in [('ALL',w),*w.groupby('cell_type')]:
            if z.y_true.nunique()!=2:continue
            for m in models[:4]:
                p,r,_=precision_recall_curve(z.y_true,z[m]);ix=np.unique(np.linspace(0,len(p)-1,min(200,len(p))).astype(int));pr.extend(dict(cohort=cohort,cell=cell,model=m,precision=p[i],recall=r[i],prevalence=z.y_true.mean()) for i in ix)
    # Label-free coverage ranking. Stable tie-break by genomic key; no optimization on observed outcomes.
    w=q.sort_values(['available_cells','promoter_available','neighbor_bin','chrom','pos_based','cell_type'],ascending=[False,False,False,True,True,True]);
    for frac in (.25,.5,.75,1.):
        z=w.iloc[:max(1,int(np.ceil(frac*len(w))))];
        for m in models[:4]:quality.append(dict(retained_fraction=frac,n=len(z),positive=int(z.y_true.sum()),prevalence=z.y_true.mean(),model=m,**metric(z.y_true,z[m])))
    table(out/'paired_development_intervals.csv',delta);table(out/'pr_curve_points.csv',pr);table(out/'input_quality_retention.csv',quality)

def experiment(d,a,out,root,dataset):
    fit=np.flatnonzero(d.split=='train');val=np.flatnonzero(d.split=='val');require(len(fit)>0 and len(val)>0,'Missing development partition');require(not set(d.g[fit])&set(d.g[val]),'Outer block overlap')
    d.sites.assign(block=d.g,split=d.split).to_csv(out/'split.csv.gz',index=False)
    t,au=threshold(d,fit);diagnostics(d,fit,val,t,au,out);k=len(d.cells);h,c=states(d.h,t);y=h.astype('int8').ravel();clear=c.ravel();tr=(fit[:,None]*k+np.arange(k)).ravel();tr=tr[clear[tr]];score=(val[:,None]*k+np.arange(k)).ravel();score=score[d.input_ok.ravel()[score]]
    require(np.unique(y[tr]).size==2 and np.unique(y[score[clear[score]]]).size==2,'Missing train/development classes');sid,ct=np.divmod(score,k)
    q=d.sites.iloc[sid].reset_index(drop=True).assign(sid=sid,cell_type=np.asarray(d.cells)[ct],block=d.g[sid],clear=clear[score],y_true=np.where(clear[score],y[score],np.nan),signal=d.h[sid,ct],center_mc=d.center[sid,ct],historical=d.historical[sid],available_cells=np.isfinite(d.center).sum(1)[sid]);q['coverage_bin']=pd.cut(q.available_cells,[-1,2,4,7,11,100]);q['promoter_available']=np.isfinite(d.dx[sid,ct,d.dynamic.index('mC_promoter_this_cell')])
    q['cell_frequency']=np.array([y[tr[tr%k==j]].mean() for j in range(k)])[ct]
    if hasattr(d,'cpg_region') and d.cpg_region is not None:
        q['cpg_region']=np.asarray(d.cpg_region, dtype=object)[sid]
    sx0=d.sx.to_numpy(np.float32);dx0=d.dx;names0=d.dynamic.copy();stat0=d.sx.columns.tolist();d._static_names=stat0
    # Existing candidate-pool neighborhood features are retained as a comparator.
    neigh,nn=neighbor(d.sites,d.center);q['neighbor_bin']=pd.cut(neigh[sid,ct,2],[-1,0,2,10,100,np.inf]);sx_parts=[sx0];dx_parts=[dx0,neigh];dyn=names0+nn;stat=stat0.copy();assetlog={}
    fa=find_asset(root,a.brain_fasta if dataset=='Brain' else a.pbmc_fasta,'fasta',dataset);gtf=find_asset(root,a.brain_gtf if dataset=='Brain' else a.pbmc_gtf,'gtf',dataset)
    if fa:
        assetlog['fasta']=str(fa);f=fasta_features(d.sites,fa,out);sx_parts.append(f.to_numpy(np.float32));stat+=f.columns.tolist()
    if gtf:
        assetlog['gtf']=str(gtf);ann,f,gb,gn=genomic(d.sites,gtf,d.center);sx_parts.append(f.to_numpy(np.float32));stat+=f.columns.tolist();dx_parts.append(gb);dyn+=gn;q['region']=ann.region.to_numpy()[sid];q['gene_name']=ann.gene_name.to_numpy()[sid];q['inside_assigned_gene']=ann.inside_assigned_gene.to_numpy()[sid];ann.to_csv(out/'genomic_annotation.csv.gz',index=False)
    if getattr(d,'cpg_static',None) is not None:
        sx_parts.append(np.asarray(d.cpg_static,dtype=np.float32));stat+=list(d.cpg_static_names)
        assetlog['cpg_islands']=str(getattr(d,'cpg_island_path',''))
    # No-WIG extended model isolates the contribution of the existing pool-based neighbors.
    sx1=np.concatenate(sx_parts,axis=1)
    dx1_no_wig=np.concatenate(dx_parts,axis=2)
    dyn_no_wig=dyn.copy()
    wig_dx=getattr(d,'wig_dx',None);wig_names=list(getattr(d,'wig_names',[]) or [])
    if wig_dx is not None and len(wig_names):
        dx1=np.concatenate([dx1_no_wig,np.asarray(wig_dx,dtype=np.float32)],axis=2)
        dyn=dyn+wig_names
        dx_wig_only=np.concatenate([dx0,np.asarray(wig_dx,dtype=np.float32)],axis=2)
        dyn_wig_only=names0+wig_names
        assetlog['raw_5mC_WIG_features']='enabled'
    else:
        dx1=dx1_no_wig;dx_wig_only=dx0;dyn_wig_only=names0
        assetlog['raw_5mC_WIG_features']='unavailable_or_alignment_failed'
    save_json(out/'assets.json',assetlog)
    del sx_parts,dx_parts,neigh;gc.collect()
    table(out/'feature_groups.csv',[dict(feature=f,role='static',extended=f not in stat0) for f in stat]+[dict(feature=f,role='dynamic',extended=f not in names0) for f in dyn]);
    ext_qc=[]
    if getattr(d,'cpg_static',None) is not None:
        for j,name in enumerate(d.cpg_static_names):
            z=np.asarray(d.cpg_static[:,j],dtype=float);v=z[np.isfinite(z)]
            ext_qc.append(dict(source='cpg_island',role='static',feature=name,n=len(z),finite=len(v),zero=int((v==0).sum()),mean=float(np.mean(v)) if len(v) else np.nan,std=float(np.std(v)) if len(v) else np.nan,minimum=float(np.min(v)) if len(v) else np.nan,maximum=float(np.max(v)) if len(v) else np.nan))
    if wig_dx is not None and len(wig_names):
        for j,name in enumerate(wig_names):
            z=np.asarray(wig_dx[:,:,j],dtype=float).ravel();v=z[np.isfinite(z)]
            ext_qc.append(dict(source='raw_5mC_WIG',role='dynamic',feature=name,n=len(z),finite=len(v),zero=int((v==0).sum()),mean=float(np.mean(v)) if len(v) else np.nan,std=float(np.std(v)) if len(v) else np.nan,minimum=float(np.min(v)) if len(v) else np.nan,maximum=float(np.max(v)) if len(v) else np.nan))
    pd.DataFrame(ext_qc).to_csv(out/'extended_feature_qc.csv',index=False)
    if a.diagnose_only:return
    cache={};foldcache={};audit=[];importance=[];trials=[];choices={};models=[]
    def bundle(tag,ft,kind,ratio):
        sx=sx0 if tag=='original' else sx1;d._static_names=stat0 if tag=='original' else stat
        if kind=='multi':return {'PS_any':make_prior(d,sx,ft,val,'any',ratio,a,tag,out,cache,foldcache,audit,importance),'PS_fraction':make_prior(d,sx,ft,val,'fraction','natural',a,tag,out,cache,foldcache,audit,importance)}
        return {'PS_'+kind:make_prior(d,sx,ft,val,kind,ratio,a,tag,out,cache,foldcache,audit,importance)}
    def run(name,tag,ft,rows,mode,ps,algo,policy,config,store=True):
        if tag=='original':
            sx,dx,ns=sx0,dx0,names0;d._static_names=stat0
        elif tag=='extended_no_wig':
            sx,dx,ns=sx1,dx1_no_wig,dyn_no_wig;d._static_names=stat
        elif tag=='extended_wig_only':
            sx,dx,ns=sx0,dx_wig_only,dyn_wig_only;d._static_names=stat0
        else:
            sx,dx,ns=sx1,dx1,dyn;d._static_names=stat
        log('  model',name,tag,algo,policy,config)
        p,m,cols,ntrain=train_row(d,sx,dx,ns,ft,rows,score,y,mode,ps,algo,policy,config,a);z=metric(y[score[clear[score]]],p[clear[score]]);r=dict(model=name,tag=tag,mode=mode,algorithm=algo,policy=policy,config=config,ntrain=ntrain,**z);trials.append(r);table(out/'development_trials.csv',trials)
        if store:q[name]=p;models.append(name)
        return r,p,m,cols
    def choose(name,tag,ft,rows,mode,ps,algo,policies,configs):
        best=None;bp=None;bm=None;bc=None
        for policy in policies:
            for config in configs:
                r,p,m,cols=run(name+'__'+policy+'_'+str(config),tag,ft,rows,mode,ps,algo,policy,config,False)
                if best is None or (r['ap'],r['auc'])>(best['ap'],best['auc']):best,bp,bm,bc=r,p,m,cols
        q[name]=bp;models.append(name);choices[name]=best;save_json(out/'selected_development.json',choices);q.to_csv(out/'development_predictions_checkpoint.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});return best,bm,bc
    # Reference implementation with original feature space; modest matched budget, not exact re-run of old optimized models.
    ps=bundle('original',fit,'recurrent','weighted');q['prior_original']=ps['PS_recurrent'][sid];models.append('prior_original')
    for name,mode,p in [('dynamic_original','dynamic',{}),('direct_original','direct',{}),('two_stage_original','full',ps)]:choose(name,'original',fit,tr,mode,p,'lgb',['natural','weighted'],[0])
    # Stage-1 supervision ablation with shared extended features and identical row-model setup.
    prior_specs=[('recurrent','weighted'),('recurrent','natural'),('recurrent','1'),('recurrent','3'),('recurrent','5'),('any','weighted'),('strict50','weighted'),('fraction','natural'),('clear_fraction','natural'),('multi','weighted')]
    cand=[]
    for kind,ratio in prior_specs:
        name='screen_'+kind+'_'+ratio
        try:
            ps=bundle('extended',fit,kind,ratio);r,_,m,_=run(name,'extended',fit,tr,'full',ps,'lgb','sqrt',0);del m;cand.append((r,kind,ratio))
        except ValueError as e:
            # Only legitimate absent label classes (e.g. 50% definition) may skip; other input failures are fatal.
            if 'Missing binary training class' not in str(e) and 'Insufficient prior supervision' not in str(e):raise
            log('SKIP',name,str(e));table(out/'skipped_candidates.csv',[{'candidate':name,'reason':str(e)}] if not (out/'skipped_candidates.csv').exists() else pd.concat([pd.read_csv(out/'skipped_candidates.csv'),pd.DataFrame([{'candidate':name,'reason':str(e)}])],ignore_index=True))
    require(cand,'No viable Stage-1 candidate');best,kind,ratio=max(cand,key=lambda z:(z[0]['ap'],z[0]['auc']));ps=bundle('extended',fit,kind,ratio)
    for name,p in ps.items():q['prior_selected_'+name]=p[sid];models.append('prior_selected_'+name)
    save_json(out/'selected_prior.json',dict(kind=kind,ratio=ratio,criterion='development full-cohort AP, AUROC tiebreak',screen=best));q.to_csv(out/'development_predictions_checkpoint.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    # Compare every strong baseline on the same expanded feature pool, same rounds and two configurations.
    policies=['natural','sqrt','weighted','1','3','cell_weighted'];configs=[0,1]
    direct,dm,dc=choose('direct_extended','extended',fit,tr,'direct',{},'lgb',policies,configs)
    two,tm,tc=choose('two_stage_extended','extended',fit,tr,'full',ps,'lgb',policies,configs)
    # Same exact LightGBM parameters and sampling policy, direct/full.
    run('direct_matched','extended',fit,tr,'direct',{},'lgb',two['policy'],two['config']);run('ps_only_matched','extended',fit,tr,'ps_only',ps,'lgb',two['policy'],two['config'])
    # Compressed two-stage: Stage-1 PS plus dynamic/cell context, without the full static matrix.
    q['two_stage_compressed']=q['ps_only_matched'].copy();models.append('two_stage_compressed')
    # Matched feature-group ablations isolate raw-WIG neighborhood information.
    if wig_dx is not None and len(wig_names):
        choose('direct_no_wig','extended_no_wig',fit,tr,'direct',{},'lgb',[two['policy']],[two['config']])
        choose('two_stage_no_wig','extended_no_wig',fit,tr,'full',ps,'lgb',[two['policy']],[two['config']])
        choose('dynamic_wig_only','extended_wig_only',fit,tr,'dynamic',{},'lgb',[two['policy']],[two['config']])
    choose('dynamic_extended','extended',fit,tr,'dynamic',{},'lgb',['natural','sqrt','weighted'],[0])
    for algo in ('cat','xgb'):
        choose('direct_'+algo,'extended',fit,tr,'direct',{},algo,['natural','weighted'],[0,1])
        choose('two_stage_'+algo,'extended',fit,tr,'full',ps,algo,['natural','weighted'],[0,1])
    # Lightweight TreeSHAP on fixed, random development rows; group by feature, no causal claims.
    rng=np.random.default_rng(a.seed);sel=np.sort(rng.choice(len(score),min(3000,len(score)),replace=False));sh=[]
    for name,m,cols,mode,pmap in [('direct_extended',dm,dc,'direct',{}),('two_stage_extended',tm,tc,'full',ps)]:
        d._static_names=stat;X,_=row_matrix(d,sx1,dx1,dyn,fit,score[sel],mode,pmap);v=m.booster_.predict(X,pred_contrib=True)[:,:-1];
        for cell,ii in [('ALL',np.arange(len(sel))),*[(c,np.flatnonzero(ct[sel]==j)) for j,c in enumerate(d.cells)]]:
            if not len(ii):continue
            for f,z in zip(cols,np.mean(abs(v[ii]),axis=0)):sh.append(dict(model=name,cell=cell,feature=f,mean_abs_shap=z,n=len(ii)))
    table(out/'shap.csv',sh);del dm,tm;gc.collect()
    # Learning curve: preselected parameters, same sampled blocks; no test or validation resampling.
    for frac in (.25,.5):
        g=np.unique(d.g[fit]);rng=np.random.default_rng(a.seed+1400);take=rng.permutation(g)[:max(a.folds,int(len(g)*frac))];ft=fit[np.isin(d.g[fit],take)];r=(ft[:,None]*k+np.arange(k)).ravel();r=r[clear[r]]
        # Fixed outer train thresholds used for Stage-2 learning curve; label definition is held fixed, subset priors re-fit only on subset.
        tag='frac_'+str(frac);p=bundle(tag,ft,kind,ratio)
        run('learning_direct_'+str(frac),tag,ft,r,'direct',{},'lgb',direct['policy'],direct['config']);run('learning_two_'+str(frac),tag,ft,r,'full',p,'lgb',two['policy'],two['config'])
    q.to_csv(out/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});summarize(q,['cell_frequency',*dict.fromkeys(models)],out,dataset)
    # Same-pool AP differences and uncertainty, descriptive on the repeatedly inspected development partition.
    extra_report(q,out,a.seed,getattr(a,'bootstrap',100))
    # Stage 2 endpoint sensitivity: re-fit both arms, same prior representation / label alternative / selected config.
    # Scores are never substituted for primary fixed-GMM results. Stage 1 stays on original target.
    threshold_rows=[]
    for alt,ts in [('gmm_08',.8*t),('gmm_12',1.2*t),('nonzero_q25',np.asarray([r['nonzero_q25'] for r in au])),('nonzero_median',np.asarray([r['nonzero_q50'] for r in au])),('nonzero_q75',np.asarray([r['nonzero_q75'] for r in au]))]:
        if not np.isfinite(ts).all():continue
        ha,ca=states(d.h,ts);ya=ha.astype('int8').ravel();cl=ca.ravel();rr=(fit[:,None]*k+np.arange(k)).ravel();rr=rr[cl[rr]];vv=score[cl[score]]
        if np.unique(ya[rr]).size!=2 or np.unique(ya[vv]).size!=2:continue
        for name,mode,pmap,selected in [('direct_extended','direct',{},direct),('two_stage_extended','full',ps,two)]:
            d._static_names=stat
            pred,_,_,used=train_row(d,sx1,dx1,dyn,fit,rr,vv,ya,mode,pmap,'lgb',selected['policy'],selected['config'],a)
            for cell,ii in [('ALL',np.arange(len(vv))),*[(cell,np.flatnonzero(vv%k==j)) for j,cell in enumerate(d.cells)]]:
                if len(ii):threshold_rows.append(dict(endpoint=alt,model=name,cell=cell,n=len(ii),positive=int(ya[vv[ii]].sum()),prevalence=ya[vv[ii]].mean(),ntrain_used=used,**metric(ya[vv[ii]],pred[ii])))
        table(out/'stage2_retrained_threshold_sensitivity.csv',threshold_rows)
    if fa:export_motif_fasta(d.sites,sx0,stat0,prior_targets(d,val,t,'recurrent'),fa,out,a.seed)

    # Descriptive motif score association with recurrent site labels on development; not de novo motif discovery.
    ix,yy=prior_targets(d,val,t,'recurrent');rows=[]
    for j,f in enumerate(stat0):
        if not f.startswith('MA'):continue
        z=sx0[ix,j];pos=z[(yy==1)&np.isfinite(z)];neg=z[(yy==0)&np.isfinite(z)];
        if len(pos)>1 and len(neg)>1:
            u,p=mannwhitneyu(pos,neg,alternative='two-sided');rows.append(dict(feature=f,n_pos=len(pos),n_neg=len(neg),mean_pos=pos.mean(),mean_neg=neg.mean(),rank_auc=u/(len(pos)*len(neg)),p=p))
    if rows:
        z=pd.DataFrame(rows).sort_values('p');z['BH_FDR']=np.minimum.accumulate((z.p*len(z)/np.arange(1,len(z)+1)).to_numpy()[::-1])[::-1].clip(0,1);z.to_csv(out/'motif_score_associations.csv',index=False)

def coverage_pool_audit(d,root,dataset,out):
    """Compare existing union high-confidence pools; do not retrain on alternate pools."""
    fit=np.flatnonzero(d.split=='train')
    t,au=threshold(d,fit)
    union=root/'data'/'data_out'/f'{dataset}_CPG_ALL_UNION'
    cells=list(d.cells)
    rows=[];cell_rows=[]
    files=sorted(union.glob('ALL_cells_union_CpG_4cols_high_conf_hmc*.csv'))
    for path in files:
        m=re.search(r'high_conf_hmc(\d+)',path.name)
        if not m:continue
        k_req=int(m.group(1))
        header=pd.read_csv(path,nrows=0).columns.tolist()
        hcols=[f'5hmc_signal_{c}' for c in cells]
        if not set(hcols).issubset(header):
            continue
        use=['chrom','pos_based']+hcols
        z=pd.read_csv(path,usecols=use,dtype={'chrom':'string'},low_memory=False)
        h=z[hcols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        observed=np.isfinite(h);coverage=observed.sum(1);high=observed&(h>t[None,:]);n_high=high.sum(1)
        rows.append(dict(dataset=dataset,file=path.name,requested_min_cell_coverage=k_req,sites=len(z),
            observed_cell_records=int(observed.sum()),mean_cell_coverage=float(coverage.mean()),
            min_cell_coverage=int(coverage.min()) if len(coverage) else np.nan,
            median_cell_coverage=float(np.median(coverage)) if len(coverage) else np.nan,
            full_cell_coverage_fraction=float(np.mean(coverage==len(cells))) if len(coverage) else np.nan,
            any_high_sites=int((n_high>0).sum()),any_high_prevalence=float(np.mean(n_high>0)) if len(z) else np.nan,
            all_observed_zero_sites=int((observed.any(1)&(n_high==0)&((h==0)|~observed).all(1)).sum()),
            mean_high_celltypes=float(n_high.mean()) if len(z) else np.nan,
            thresholds_source='primary hmc5 training split; applied unchanged to alternate coverage pools'))
        for j,c in enumerate(cells):
            obs=observed[:,j];v=h[:,j];cell_rows.append(dict(dataset=dataset,file=path.name,
                requested_min_cell_coverage=k_req,cell=c,observed=int(obs.sum()),high=int(high[:,j].sum()),
                prevalence_among_observed=float(np.mean(v[obs]>t[j])) if obs.any() else np.nan,
                zero_fraction_among_observed=float(np.mean(v[obs]==0)) if obs.any() else np.nan,
                threshold=float(t[j])))
        log('COVERAGE POOL',dataset,path.name,len(z),'sites; actual min',coverage.min() if len(coverage) else None)
    pd.DataFrame(rows).to_csv(out/'coverage_sensitivity.csv',index=False)
    pd.DataFrame(cell_rows).to_csv(out/'coverage_cell_sensitivity.csv',index=False)


def calibration_report(out):
    """Descriptive calibration diagnostics on the development partition only."""
    path=out/'development_predictions.csv.gz'
    if not path.exists():return
    q=pd.read_csv(path,compression='gzip')
    model_cols=[c for c in q.columns if c not in {'chrom','pos_based','sid','cell_type','block','clear','y_true','signal','center_mc','historical','available_cells','coverage_bin','promoter_available','neighbor_bin','region','gene_name','inside_assigned_gene','cpg_region','cell_frequency'}]
    rows=[];bins=[]
    for cohort,w in [('all',q),('historical',q[q.historical==True]),('other',q[q.historical!=True])]:
        for cell,z in [('ALL',w),*w.groupby('cell_type',sort=False)]:
            z=z[z.clear.fillna(False)&z.y_true.notna()]
            if z.empty or z.y_true.nunique()<2:continue
            y=z.y_true.to_numpy(int)
            for model in model_cols:
                p=z[model].to_numpy(float)
                if not np.isfinite(p).all():continue
                pc=np.clip(p,1e-7,1-1e-7)
                brier=float(np.mean((p-y)**2));ll=float(-np.mean(y*np.log(pc)+(1-y)*np.log(1-pc)))
                edges=np.linspace(0,1,11);ece=0.0
                for bi in range(10):
                    take=(p>=edges[bi])&((p<edges[bi+1]) if bi<9 else (p<=edges[bi+1]))
                    if not take.any():continue
                    conf=float(p[take].mean());obs=float(y[take].mean());ece+=take.mean()*abs(conf-obs)
                    bins.append(dict(cohort=cohort,cell=cell,model=model,bin=bi,n=int(take.sum()),mean_score=conf,observed_fraction=obs))
                rows.append(dict(cohort=cohort,cell=cell,model=model,n=len(y),prevalence=float(y.mean()),
                                 brier=brier,log_loss=ll,ece_10bin=float(ece),
                                 interpretation='descriptive only; class weighting/subsampling may distort probability calibration'))
    pd.DataFrame(rows).to_csv(out/'probability_calibration.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'probability_calibration_bins.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,choices=[42,43,44],default=42);p.add_argument('--folds',type=int,default=3);p.add_argument('--prior-iters',type=int,default=180);p.add_argument('--rounds',type=int,default=350);p.add_argument('--diagnose-only',action='store_true');p.add_argument('--bootstrap',type=int,default=100);p.add_argument('--pbmc-features');p.add_argument('--pbmc-wide');p.add_argument('--pbmc-fasta');p.add_argument('--pbmc-gtf');p.add_argument('--brain-fasta');p.add_argument('--brain-gtf');p.add_argument('--pbmc-wig-dir');p.add_argument('--brain-wig-dir');p.add_argument('--pbmc-cpg-islands');p.add_argument('--brain-cpg-islands');p.add_argument('--min-wig-match-rate',type=float,default=0.70);p.add_argument('--min-wig-rho',type=float,default=0.95);p.add_argument('--max-wig-mae',type=float,default=0.25);p.add_argument('--skip-wig-features',action='store_true');p.add_argument('--skip-cpg-islands',action='store_true');a=p.parse_args();require(a.folds>=2 and a.threads>0 and a.rounds>0 and a.prior_iters>0 and a.bootstrap>=0,'Invalid settings');require(0<=a.min_wig_match_rate<=1 and -1<=a.min_wig_rho<=1 and a.max_wig_mae>=0,'Invalid WIG QC thresholds');root=Path(a.root).resolve();out=root/'revision_results/next_round_wig_development'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);save_json(out/'settings.json',vars(a));status={};log('OUTPUT:',out)
    for dataset in (['PBMC','Brain'] if a.dataset=='both' else [a.dataset]):
        dest=out/dataset;dest.mkdir();log('DATASET:',dataset)
        try:
            with threadpool_limits(limits=a.threads):
                d=load_pbmc(root,a,dest) if dataset=='PBMC' else load_brain(root,a,dest)
                # Coverage-pool sensitivity is descriptive; thresholds are learned from the primary training split only.
                try:
                    coverage_pool_audit(d,root,dataset,dest)
                except Exception as ce:
                    (dest/'coverage_audit_error.txt').write_text(traceback.format_exc(),encoding='utf8')
                    log('COVERAGE AUDIT WARNING:',dataset,str(ce))
                if not a.skip_wig_features:
                    try:
                        wig_dir=a.pbmc_wig_dir if dataset=='PBMC' else a.brain_wig_dir
                        wd,wn,ws=build_wig_features(root,dataset,d.sites,d.center,d.cells,dest,wig_dir,
                            min_match_rate=a.min_wig_match_rate,min_rho=a.min_wig_rho,max_mae=a.max_wig_mae)
                        save_json(dest/'wig_feature_status.json',ws)
                        if wd is not None:
                            d.wig_dx=wd;d.wig_names=wn
                        else:
                            d.wig_dx=None;d.wig_names=[]
                            log('WIG FEATURES NOT ADDED:',dataset,ws)
                    except Exception as we:
                        (dest/'wig_error.txt').write_text(traceback.format_exc(),encoding='utf8')
                        d.wig_dx=None;d.wig_names=[]
                        log('WIG FEATURE WARNING:',dataset,str(we))
                if not a.skip_cpg_islands:
                    try:
                        cpg_path=discover_cpg_islands(root,dataset,a.brain_cpg_islands if dataset=='Brain' else a.pbmc_cpg_islands)
                        cf,ca=cpg_island_features(d.sites,cpg_path,dest)
                        d.cpg_static=cf.to_numpy(np.float32);d.cpg_static_names=cf.columns.tolist();d.cpg_region=ca.cpg_region.to_numpy(object);d.cpg_island_path=str(cpg_path)
                    except Exception as ce:
                        (dest/'cpg_island_error.txt').write_text(traceback.format_exc(),encoding='utf8')
                        d.cpg_static=None;d.cpg_static_names=[];d.cpg_region=None
                        log('CPG ISLAND WARNING:',dataset,str(ce))
                experiment(d,a,dest,root,dataset)
                wig_ready=getattr(d,'wig_dx',None) is not None
                cpg_ready=getattr(d,'cpg_static',None) is not None
                if not a.diagnose_only:
                    calibration_report(dest)
                del d;gc.collect()
            if a.diagnose_only:
                status[dataset]='diagnostics_complete'
            else:
                status[dataset]=f"development_complete; WIG={'ready' if wig_ready else 'skipped'}; CpG_island={'ready' if cpg_ready else 'skipped'}"
        except Exception as e:
            status[dataset]='blocked: '+str(e);(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');log('BLOCKED:',dataset,str(e));gc.collect()
        save_json(out/'status.json',status)
    zp=out/'next_round_summary.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file() and f!=zp and not f.name.endswith('.csv.gz'):z.write(f,f.relative_to(out))
    log('RETURN:',zp);return int(any(x.startswith('blocked') for x in status.values()))
if __name__=='__main__':sys.exit(main())
