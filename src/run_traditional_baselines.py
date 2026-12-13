"""Optional traditional full-input benchmark. Reuses frozen partitions and GMM labels.
No PS fit or tree-model search. All eligible rows, validation AP selection only.
"""
import argparse, gc, json, time, traceback, zipfile, warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import run_ps_only_ablation as ab
import run_targeted_finish as t

MODELS=('logistic_regression','linear_svm','random_forest')

def make_model(name,c,a):
    if name=='logistic_regression':
        return LogisticRegression(C=c['C'],solver='lbfgs',max_iter=300,random_state=a.seed)
    if name=='linear_svm':
        return LinearSVC(C=c['C'],dual=False,max_iter=3000,random_state=a.seed)
    return RandomForestClassifier(n_estimators=c['trees'],min_samples_leaf=c['leaf'],max_features=c['features'],n_jobs=a.threads,random_state=a.seed)

def configs(name):
    if name=='random_forest':
        return [dict(trees=200,leaf=10,features='sqrt',policy='natural'),dict(trees=200,leaf=30,features=.25,policy='sqrt')]
    return [dict(C=c,policy=p) for c in (.1,1.) for p in ('natural','sqrt')]

def score(m,X):
    return m.decision_function(X) if isinstance(m,LinearSVC) else m.predict_proba(X)[:,1]

def run(d,sx,stat,dx,names,a,out,ref=None,models=MODELS):
    ft,va,te=[np.flatnonzero(d.split==s) for s in ('train','val','reserved')]
    for i in (ft,va,te):ab.req(not set(d.g[i])&set(d.g[np.setdiff1d(np.arange(len(d.sites)),i)]),'Block overlap')
    th=t.threshold_for(d,ft,'gmm');g=t.Task(d,sx,stat,dx,names,ft,va,te,th,{},a,out,'gmm')
    if ref:
        old=pd.read_csv(ref/'gmm/thresholds.csv');ab.req(list(old.cell)==d.cells and np.allclose(old.threshold,th,rtol=1e-7,atol=1e-8),'Threshold mismatch')
    A,cols=g.matrix(g.tr,'direct',(),None)
    if ref:
        old=pd.read_csv(ref/'gmm/feature_manifest.csv');ab.req(cols==old.loc[old.model=='direct_matched','feature'].tolist(),'Feature order mismatch')
    # Fit imputer only on training rows. Keep all-empty columns to preserve the manifest.
    imp=SimpleImputer(strategy='median',keep_empty_features=True,copy=False);A=imp.fit_transform(A)
    B,_=g.matrix(g.dv,'direct',(),None);B=imp.transform(B)
    yy=g.y[g.tr];v=g.dev.clear.to_numpy();ydev=g.dev.y_true.to_numpy()[v]
    rows=[];locked={};fitted={};scale=None
    # Tree models first: no scaling needed. Linear models use training-fitted scaling.
    for name in sorted(models,key=lambda x:x!='random_forest'):
        if name!='random_forest' and scale is None:
            scale=StandardScaler(copy=False);A=scale.fit_transform(A);B=scale.transform(B)
        best=-np.inf;chosen=None
        for c in configs(name):
            ids,y,w=t.class_rows(g.tr,g.y,c['policy'],a.seed,len(d.cells));ab.req(np.array_equal(ids,g.tr),'Training rows changed')
            m=make_model(name,c,a);s=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',ConvergenceWarning);m.fit(A,y,sample_weight=w)
            elapsed=time.perf_counter()-s;p=score(m,B);r=t.metric(ydev,p[v]);warn='; '.join(str(x.message) for x in caught if issubclass(x.category,ConvergenceWarning))
            rows.append(dict(model=name,config=json.dumps(c),dev_auc=r['auc'],dev_ap=r['ap'],fit_seconds=elapsed,convergence_warning=warn));t.table(out/'development_grid.csv',rows)
            print(name,c,r,flush=True)
            if np.isfinite(r['ap']) and r['ap']>best:
                best=r['ap'];chosen=(m,c,warn)
        ab.req(chosen is not None,f'No valid development trial for {name}');fitted[name]=chosen[0];locked[name]=dict(config=chosen[1],dev_ap=best,convergence_warning=chosen[2])
    t.save_json(out/'locked_models.json',locked);t.table(out/'feature_manifest.csv',[dict(feature=f) for f in cols]);del A,B;gc.collect()
    q=t.make_q(d,g.tv,g.high,g.clear,len(d.sites));parts={m:[] for m in fitted}
    for i in range(0,len(g.tv),50000):
        X,_=g.matrix(g.tv[i:i+50000],'direct',(),None);X=imp.transform(X)
        if 'random_forest' in fitted:parts['random_forest'].append(score(fitted['random_forest'],X))
        if scale is not None:
            X=scale.transform(X)
            for m in fitted:
                if m!='random_forest':parts[m].append(score(fitted[m],X))
        del X
    for m,p in parts.items():q[m]=np.concatenate(p)
    q.to_csv(out/'reserved_predictions.csv.gz',index=False);q=q[q.clear];met=[]
    for cohort,z in [('core',q),('historical',q[q.historical]),('other_core',q[~q.historical])]:
        for cell,w in [('ALL',z),*z.groupby('cell_type',sort=False)]:
            y=w.y_true.to_numpy(int)
            for m in fitted:met.append(dict(cohort=cohort,cell=cell,model=m,n=len(y),positive=int(y.sum()),prevalence=y.mean(),**t.metric(y,w[m])))
    df=pd.DataFrame(met)
    if ref:
        orig=pd.read_csv(ref/'gmm/metrics.csv');orig=orig[orig.model=='direct_matched'];check=df.merge(orig,on=['cohort','cell'],suffixes=('_new','_arch'),validate='many_to_one');ab.req(len(check)==len(df) and (check.n_new==check.n_arch).all() and (check.positive_new==check.positive_arch).all(),'Evaluation row counts differ')
    df.to_csv(out/'metrics.csv',index=False);return df

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--seeds',nargs='+',type=int,choices=[42,43,44],default=[42,43,44]);p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));a=p.parse_args();root=Path(a.root).resolve();out=root/'revision_results/traditional_baselines'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True);status={};results=[]
    settings=ab.readj(ab.REF/'settings.json');import hashlib
    ab.req(hashlib.sha256((ab.HERE/'run_targeted_finish.py').read_bytes()).hexdigest()==settings['script_sha256'],'Archived source hash mismatch')
    for k in ('root','dataset','seeds','script_sha256'):settings.pop(k,None)
    t.save_json(out/'settings.json',dict(dataset=a.dataset,seeds=a.seeds,models=a.models,configuration=settings));print('OUTPUT',out,flush=True)
    for ds in (['Brain','PBMC'] if a.dataset=='both' else [a.dataset]):
        for seed in a.seeds:
            key=f'{ds}/{seed}';dest=out/ds/f'seed_{seed}';dest.mkdir(parents=True);ref=ab.REF/ds/f'seed_{seed}';ar=SimpleNamespace(**settings,seed=seed,score_reserved=True,extra_island=0,per_region=0,region_holdout=0,min_mc_types=3);start=time.perf_counter()
            try:
                with threadpool_limits(limits=ar.threads):
                    d,sx,stat,dx,names=ab.prepare(root,ds,ar,dest,ref);r=run(d,sx,stat,dx,names,ar,dest,ref,a.models);results.append(r.assign(dataset=ds,seed=seed));del d,sx,dx;gc.collect()
                status[key]=dict(stage='complete',seconds=time.perf_counter()-start)
            except Exception as e:
                status[key]=dict(stage='blocked',error=str(e));(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',key,e,flush=True);gc.collect()
            t.save_json(out/'status.json',status)
    if results:
        z=pd.concat(results,ignore_index=True);z.to_csv(out/'metrics_all_seeds.csv',index=False);z[z.cell=='ALL'].groupby(['dataset','cohort','model'])[['auc','ap']].agg(['mean','std','count']).to_csv(out/'summary.csv')
    target=out/'traditional_baselines_summary.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=target and not f.name.endswith('_predictions.csv.gz'):z.write(f,f.relative_to(out))
    print('RETURN',target,flush=True)
    if any(v['stage']!='complete' for v in status.values()):raise SystemExit(2)
if __name__=='__main__':main()
