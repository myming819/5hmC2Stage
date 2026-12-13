"""R3-2: fixed-configuration three-arm LightGBM ablation, no model search.
Rebuilds only GMM cross-fitted prior and the three matched arms. Uses archived
reference split, threshold, feature and metric files for reproducibility checks.
"""
import argparse, gc, hashlib, json, time, traceback, zipfile
from pathlib import Path
from datetime import datetime
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_targeted_finish as t
from fastmetric import FastMetric

HERE=Path(__file__).resolve().parent
REF=HERE/'reference'
ARMS={'direct_matched':('direct',()),'full_ps_only':('ps_only',('PS_gmm',)),'full_tuned':('full',('PS_gmm',))}

def readj(p):return json.loads(p.read_text(encoding='utf8'))
def req(x,msg):
    if not x:raise ValueError(msg)
def check_frame(a,b,cols,msg):
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True),b[cols].reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-8,obj=msg)

def prepare(root,ds,a,dest,ref):
    d=(t.load_brain if ds=='Brain' else t.load_pbmc)(root,a,dest)
    d.sites=d.sites.reset_index(drop=True);d.g=np.asarray(d.g).astype(str);d.split=np.asarray(d.split).astype(str);nc=len(d.sites)
    t.block_map(d)
    spl=d.sites.assign(block=d.g,split=d.split,historical=d.historical)
    old=pd.read_csv(ref/'core_split.csv.gz',dtype={'chrom':str,'block':str,'split':str})
    # CSV inference can return mixed integer/string chromosomes. Compare canonical strings, preserving order and every key.
    for col in ('chrom','block','split'):
        spl[col]=spl[col].astype(str)
    check_frame(spl,old,['chrom','pos_based','block','split','historical'],'Original split/member order')
    spl.to_csv(dest/'core_split.csv.gz',index=False)
    def path(v,default):
        z=Path(v or default);return z if z.is_absolute() else root/z
    fa=path(a.brain_fasta if ds=='Brain' else a.pbmc_fasta,'data/GRCm38.fa' if ds=='Brain' else 'data/hg38.fa')
    cp=t.discover_cpg_islands(root,ds,a.brain_cpg_islands if ds=='Brain' else a.pbmc_cpg_islands)
    assets=dict(fasta=t.fingerprint(fa),islands=t.fingerprint(cp));oldassets=readj(ref/'reference_assets.json')
    for key in assets:req(assets[key]['size']==oldassets[key]['size'],f'Reference size changed: {key}')
    t.save_json(dest/'reference_assets.json',assets)
    cache=path(a.cache_dir,'revision_results/expansion_track_cache')
    sites,extra,mc,hm,arr,islands=t.prepare_raw(root,ds,d,fa,cp,a,dest,cache/ds)
    req(len(extra)==0,'Unexpected new sites')
    f=t.fasta_features(d.sites,fa,dest);cf,ca=t.cpg_island_features(d.sites,cp,dest)
    d.cpg_region=ca.cpg_region.to_numpy(object);req((d.cpg_region=='island').all(),'Core island mismatch')
    stat=d.sx.columns.tolist()+f.columns.tolist()+cf.columns.tolist();req(len(stat)==len(set(stat)),'Duplicate static inputs')
    sx=np.concatenate([d.sx.to_numpy(np.float32),f.to_numpy(np.float32),cf.to_numpy(np.float32)],axis=1)
    rc,rn=t.raw_context(mc[:nc]);dx=np.concatenate([d.dx,rc,arr[:nc]],axis=2);names=d.dynamic.copy()+rn+t.WINDOW_NAMES
    del f,cf,rc,mc,hm,arr,sites,extra,islands;gc.collect()
    return d,sx,stat,dx,names

def scores_and_intervals(q,a,dest):
    q=q[q.clear].copy();metrics=[];contrasts=[]
    for cohort,v in [('core',q),('historical',q[q.historical]),('other_core',q[~q.historical])]:
        if not len(v):continue
        for cell,w in [('ALL',v),*v.groupby('cell_type',sort=False)]:
            y=w.y_true.to_numpy(int)
            for m in ARMS:metrics.append(dict(cohort=cohort,cell=cell,model=m,n=len(y),positive=int(y.sum()),prevalence=y.mean(),**t.metric(y,w[m].to_numpy())))
        if cohort=='other_core' or v.y_true.nunique()!=2:continue
        y=v.y_true.to_numpy(int);block,levels=pd.factorize(v.block,sort=True);nb=len(levels)
        fm={m:FastMetric(y,v[m].to_numpy()) for m in ARMS};point={m:fm[m].calc(np.ones(len(y))) for m in ARMS}
        sim=np.empty((a.bootstrap,3,2));rng=np.random.default_rng(a.seed+412);keys=list(ARMS)
        for b in range(a.bootstrap):
            w=np.bincount(rng.integers(nb,size=nb),minlength=nb)[block]
            for j,m in enumerate(keys):sim[b,j]=fm[m].calc(w)
        for left,right in [('full_ps_only','direct_matched'),('full_tuned','full_ps_only'),('full_tuned','direct_matched')]:
            for j,met in enumerate(('auc','ap')):
                dif=sim[:,keys.index(left),j]-sim[:,keys.index(right),j];dif=dif[np.isfinite(dif)]
                lo,hi=np.quantile(dif,[.025,.975]) if len(dif) else (np.nan,np.nan)
                contrasts.append(dict(cohort=cohort,left=left,right=right,metric=met,delta=point[left][j]-point[right][j],ci_low=lo,ci_high=hi,draws=len(dif),blocks=nb))
    t.table(dest/'metrics.csv',metrics);t.table(dest/'paired_reserved_intervals.csv',contrasts)
    return pd.DataFrame(metrics)

def run_core(d,sx,stat,dx,names,a,dest,ds,ref,verify=True):
    ft=np.flatnonzero(d.split=='train');va=np.flatnonzero(d.split=='val');te=np.flatnonzero(d.split=='reserved')
    req(min(len(ft),len(va),len(te))>0,'Empty split')
    for x in (ft,va,te):req(not set(d.g[x])&set(d.g[np.setdiff1d(np.arange(len(d.sites)),x)]),'Block overlap')
    locked=readj(ref/'gmm/locked_models.json')['models'];cfg=locked['full_tuned']['config']
    req(cfg==locked['direct_matched']['config'],'Archived full/direct config mismatch')
    audit=[];imp=[];ps=t.make_prior(d,sx,stat,ft,va,'gmm','recurrent',ds,a,audit,imp)
    th=t.threshold_for(d,ft,'gmm');old=pd.read_csv(ref/'gmm/thresholds.csv')
    req(list(old.cell)==d.cells and np.allclose(old.threshold,th,rtol=1e-7,atol=1e-8),'Outer GMM thresholds changed')
    g=t.Task(d,sx,stat,dx,names,ft,va,te,th,{'PS_gmm':ps},a,dest,'gmm')
    archive=pd.read_csv(ref/'gmm/feature_manifest.csv');expected={m:archive.loc[archive.model==m,'feature'].tolist() for m in ('full_tuned','direct_matched')}
    expected['full_ps_only']=expected['direct_matched']+['PS_gmm']
    for m,(mode,keys) in ARMS.items():
        g.search(m,mode,keys,specs=[cfg]);req(g.models[m]['cols']==expected[m],f'Feature list changed: {m}')
    # No selection on development or reserved scores. All arms fixed in advance.
    t.save_json(dest/'fixed_config.json',dict(config=cfg,arms={m:dict(mode=mode,keys=keys,features=len(expected[m])) for m,(mode,keys) in ARMS.items()}))
    ps[te]=t.prior_one(d,sx,ft,te,'gmm','recurrent',ds,a,0,'PS_gmm_reserved',audit,imp,stat)
    t.table(dest/'prior_audit.csv',audit)
    if verify:
        oa=pd.read_csv(ref/'prior_audit.csv');oa=oa[(oa.endpoint=='gmm') & (oa.kind=='recurrent')].reset_index(drop=True);na=pd.DataFrame(audit)
        cols=['tag','endpoint','kind','fold','eligible_positive','eligible_negative','used','fit_blocks','score_sites','block_overlap']
        check_frame(na,oa,cols,'Stage-1 fit/score audit')
        for x,y in zip(na.thresholds,oa.thresholds):req(np.allclose(json.loads(x),json.loads(y),rtol=1e-7,atol=1e-8),'Fold thresholds changed')
    q=t.make_q(d,g.tv,g.high,g.clear,len(d.sites));q['PS_gmm']=ps[g.tv//len(d.cells)]
    for m,(mode,keys) in ARMS.items():
        pp=[]
        for i in range(0,len(g.tv),50000):
            B,_=g.matrix(g.tv[i:i+50000],mode,keys,None);pp.append(g.models[m]['model'].predict_proba(B)[:,1]);del B
        q[m]=np.concatenate(pp).astype(np.float32)
    q.to_csv(dest/'reserved_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1});g.dev.to_csv(dest/'development_predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1})
    t.table(dest/'feature_manifest.csv',g.features);mt=scores_and_intervals(q,a,dest)
    orig=pd.read_csv(ref/'gmm/metrics.csv');keys=['cohort','cell','model'];re=mt[mt.model.isin(['direct_matched','full_tuned'])].merge(orig[orig.model.isin(['direct_matched','full_tuned'])],on=keys,suffixes=('_rerun','_archive'),validate='one_to_one')
    req(len(re)==len(mt[mt.model.isin(['direct_matched','full_tuned'])]),'Archived metric rows missing')
    for col in ['n','positive']:req((re[col+'_rerun']==re[col+'_archive']).all(),f'Archived evaluation {col} differs')
    for col in ['auc','ap']:re['delta_'+col]=re[col+'_rerun']-re[col+'_archive']
    re.to_csv(dest/'reproduction_check.csv',index=False)
    mx=float(re[['delta_auc','delta_ap']].abs().max().max());t.save_json(dest/'reproduction_status.json',dict(max_absolute_metric_difference=mx,within_1e_5=mx<=1e-5,note='If not reproduced, use all three rerun arms together; investigate drift before combining with previous tables.'))
    print('REPRODUCTION MAX DIFFERENCE',ds,a.seed,mx,flush=True)
    return mt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--seeds',nargs='+',type=int,choices=[42,43,44],default=[42,43,44]);p.add_argument('--resume-dir');a=p.parse_args();root=Path(a.root).resolve()
    settings=readj(REF/'settings.json');req(hashlib.sha256((HERE/'run_targeted_finish.py').read_bytes()).hexdigest()==settings['script_sha256'],'Archived source hash mismatch')
    settings.pop('root',None);settings.pop('script_sha256',None);settings.pop('dataset',None);settings.pop('seeds',None)
    out=Path(a.resume_dir).resolve() if a.resume_dir else root/'revision_results/minimal_ps_only'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=True);status=readj(out/'status.json') if (out/'status.json').exists() else {};print('OUTPUT',out,flush=True)
    for ds in (['Brain','PBMC'] if a.dataset=='both' else [a.dataset]):
        for seed in a.seeds:
            key=f'{ds}/{seed}';dest=out/ds/f'seed_{seed}';ref=REF/ds/f'seed_{seed}'
            if status.get(key,{}).get('stage')=='complete' and (dest/'metrics.csv').exists():continue
            if dest.exists():dest.rename(dest.with_name(dest.name+'_failed_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
            dest.mkdir(parents=True);status[key]={'stage':'running'};t.save_json(out/'status.json',status);start=time.perf_counter()
            ar=SimpleNamespace(**settings,seed=seed,score_reserved=True,extra_island=0,per_region=0,region_holdout=0,min_mc_types=3)
            try:
                with threadpool_limits(limits=ar.threads):
                    d,sx,stat,dx,names=prepare(root,ds,ar,dest,ref);run_core(d,sx,stat,dx,names,ar,dest,ds,ref);del d,sx,dx;gc.collect()
                status[key]['stage']='complete'
            except Exception as e:
                status[key].update(stage='blocked',error=str(e));(dest/'error.txt').write_text(traceback.format_exc(),encoding='utf8');print('BLOCKED',key,e,flush=True);gc.collect()
            finally:status[key]['seconds']=time.perf_counter()-start;t.save_json(out/'status.json',status)
    rows=[];pairs=[]
    for key,v in status.items():
        if v['stage']!='complete':continue
        ds,seed=key.split('/');dest=out/ds/f'seed_{seed}'
        rows.append(pd.read_csv(dest/'metrics.csv').assign(dataset=ds,seed=int(seed)));pairs.append(pd.read_csv(dest/'paired_reserved_intervals.csv').assign(dataset=ds,seed=int(seed)))
    if rows:
        z=pd.concat(rows,ignore_index=True);z.to_csv(out/'metrics_all_seeds.csv',index=False);z[z.cell=='ALL'].groupby(['dataset','cohort','model'])[['auc','ap']].agg(['mean','std','count']).to_csv(out/'summary.csv');pd.concat(pairs,ignore_index=True).to_csv(out/'paired_all_seeds.csv',index=False)
    target=out/'ps_only_summary.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f!=target and not f.name.endswith('_predictions.csv.gz') and not any('_failed_' in x for x in f.relative_to(out).parts):z.write(f,f.relative_to(out))
    print('RETURN',target,flush=True)
    if any(v['stage']!='complete' for v in status.values()):raise SystemExit(2)

if __name__=='__main__':main()
