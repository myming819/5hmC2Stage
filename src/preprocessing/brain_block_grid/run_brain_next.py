"""Brain-only: generic linear/neural baselines and a matched 100-kb spatial sensitivity."""
import argparse,sys,json,traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from brain_nn import train_net,inputs,flatten

FULL='two_stage_interact'
MATCH='single_lgb_matched_params'
MODELS=['l2_logistic','tabular_mlp','flank_cnn_context']
SEEDS=(42,43,44)

def check(test,msg):
    if not test:raise ValueError(msg)

def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def boolean(s):
    v=s.astype(str).str.lower().map({'1':True,'0':False,'true':True,'false':False})
    check(v.notna().all(),'Invalid Boolean '+s.name)
    return v.astype(bool)

def aucap(y,p):
    if len(np.unique(y))!=2:return dict(auc=np.nan,ap=np.nan)
    return dict(auc=roc_auc_score(y,p),ap=average_precision_score(y,p))

def archive(out,filename):
    files=sorted(out.glob('*.csv'))+sorted(out.glob('seed_*/*.csv'))+sorted(out.glob('*.json'))+sorted(out.glob('error*.txt'))
    final=out/filename;tmp=final.with_suffix('.tmp')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.relative_to(out))
    tmp.replace(final);print('RETURN:',final,flush=True)

def load_project(root):
    sys.path.insert(0,str(root))
    import run_brain_original_highlow_final as core
    import run_brain_highlow_targeted_tuning as tr
    import run_brain_revision_evidence_pack as ev
    base=root/core.WORK;dev=base/'targeted_tuning'/'20261130_180647_131076'
    check(js(base/'source.json')==core.source_meta(root),'Prepared sources have changed')
    st=core.read(base/'sites.csv').reset_index(drop=True);st['sid']=np.arange(len(st))
    d=core.read(base/'model_input/stage2_cell_static_dynamic_union.csv').merge(st[core.K+['sid']],on=core.K,how='left',validate='many_to_one',sort=False)
    check(not d.duplicated(core.KC).any() and d.sid.notna().all(),'Model input key mismatch')
    sid=d.sid.to_numpy(int);ct=pd.Categorical(d.cell_type,categories=core.CELLS).codes
    h=np.load(base/'reference_hmc.npy');m=np.load(base/'paired_mc.npy',mmap_mode='r');v=np.load(base/'raw_center.npy',mmap_mode='r')
    check(h.shape==v.shape==m.shape==(len(st),len(core.CELLS)) and (ct>=0).all(),'Input matrix mismatch')
    h=np.where(np.isfinite(h)&np.isfinite(m),h,np.nan)
    feat=pd.read_csv(base/'stage2_features.csv').feature.tolist()
    static=pd.read_csv(base/'stage1_features.csv').feature.tolist()
    x=pd.concat([core.prep(d[feat]),pd.get_dummies(d.cell_type,prefix='ct',dtype='float32')],axis=1)
    x1=core.prep(d.drop_duplicates('sid').set_index('sid').reindex(st.sid)[static])
    check(list(x)==pd.read_csv(dev/'revision_evidence_pack_v1'/'feature_manifest.csv').feature.tolist(),'Feature manifest mismatch')
    return SimpleNamespace(root=root,core=core,tr=tr,ev=ev,base=base,dev=dev,cfg=js(dev/'settings.json'),st=st,d=d,sid=sid,ct=ct,h=h,v=v,x=x,x1=x1)

def split_for(p,seed):
    s=p.st[p.core.K].merge(p.core.read(p.dev/f'seed_{seed}'/'split.csv'),on=p.core.K,how='left',sort=False,validate='one_to_one')
    expected=s.chrom.astype(str)+'|'+((s.pos_based-1)//10000).astype(str)
    check(s.split.isin(['train','val','test']).all() and expected.eq(s.block).all() and s.groupby('block').split.nunique().eq(1).all(),'Outer block mismatch')
    s['legacy']=boolean(s.legacy)
    return s

def find_hold(p,requested):
    ds=[Path(requested).resolve()] if requested else sorted(f.parent for f in (p.base/'reviewer_holdout').glob('*/brain_review_summary.zip'))
    ds=[d for d in ds if (d/'development_settings.json').exists() and js(d/'development_settings.json')==p.cfg and all((d/f'seed_{s}'/'stage2_reserved_predictions.csv.gz').exists() for s in SEEDS)]
    if len(ds)>1:
        import hashlib
        check(len({hashlib.sha256((d/'stage2_reserved_metrics.csv').read_bytes()).hexdigest() for d in ds})==1,'Multiple different runs. Supply --holdout.')
    check(ds,'Cannot find the completed Brain reviewer_holdout directory.')
    return ds[-1]

def fit_linear(pair,y,score_pair,C):
    model=LogisticRegression(C=C,solver='lbfgs',max_iter=1500)
    model.fit(flatten(pair),y)
    check(int(model.n_iter_.max())<1500,'Logistic solver reached its iteration limit')
    return model.decision_function(flatten(score_pair))

def tune_family(train_pair,y,inner_pair,inner_y,seed):
    trials=[]
    for C in (.03,.3,3.):
        print('Inner fit:',seed,'logistic C',C,flush=True)
        pred=fit_linear(train_pair,y,inner_pair,C)
        trials.append(dict(model=MODELS[0],value=C,epochs=0,**aucap(inner_y,pred)))
    for name in MODELS[1:]:
        for lr in (.001,.0003):
            print('Inner fit:',seed,name,'learning rate',lr,flush=True)
            best,epochs=train_net(train_pair,y,inner_pair,name==MODELS[2],seed,lr,tune_y=inner_y)
            trials.append(dict(model=name,value=lr,epochs=epochs,auc=best[0],ap=best[1]))
    trials=pd.DataFrame(trials)
    best=trials.sort_values(['auc','ap'],ascending=False,kind='stable').drop_duplicates('model').set_index('model')
    return trials,best

def cohort_metrics(q,models,seed,ev,with_ci):
    rows=[];cis=[]
    for cohort,mask in [('selected_sites',q.legacy),('full_paired',np.ones(len(q),bool)),('remaining_sites',~q.legacy)]:
        e=q.loc[mask & q.clear];y=e.y_true.to_numpy(int)
        for m in models:rows.append(dict(seed=seed,cohort=cohort,model=m,n=len(e),positive=int(y.sum()),**aucap(y,e[m])))
        if with_ci and np.unique(y).size==2:
            code,blocks=pd.factorize(e.block,sort=True);n=len(blocks)
            ms={m:ev.FastMetric(y,e[m].to_numpy()) for m in models}
            ref=ms[FULL].calc(np.ones(len(e)));baselines=[m for m in models if m!=FULL]
            ds={m:[] for m in baselines};rng=np.random.default_rng(seed+7812)
            for i in range(500):
                w=np.bincount(rng.integers(n,size=n),minlength=n)[code];s=ms[FULL].calc(w)
                for m in baselines:ds[m].append(s-ms[m].calc(w))
            for m in baselines:
                ar=np.asarray(ds[m]);delta=ref-ms[m].calc(np.ones(len(e)))
                for k,met in enumerate(('auc','ap')):
                    draws=ar[np.isfinite(ar[:,k]),k]
                    lo,hi=np.quantile(draws,[.025,.975]) if len(draws) else (np.nan,np.nan)
                    cis.append(dict(seed=seed,cohort=cohort,reference=FULL,baseline=m,metric=met,delta=delta[k],ci_low=lo,ci_high=hi,valid_draws=len(draws)))
    return rows,cis

def generic(p,seed,hold,out):
    s=split_for(p,seed)
    it,iv,tr,va=[np.flatnonzero(s[c].eq(role)) for c,role in [('inner','fit'),('inner','tune'),('split','train'),('split','val')]]
    check((set(it) | set(iv)) == set(tr) and set(s.block.iloc[it]).isdisjoint(s.block.iloc[iv]), 'Inner partition mismatch')
    hd=np.full_like(p.h,np.nan);hd[np.r_[tr,va]]=p.h[np.r_[tr,va]]
    yi,_,ri,rv,_,_=p.tr.row_data(hd,p.sid,p.ct,it,iv)
    xi=p.tr.build_X(p.x,p.v,p.ct,it);ti,vi=inputs(xi,ri,rv)
    trials,best=tune_family(ti,yi[ri],vi,yi[rv],seed)
    trials.to_csv(out/'inner_search.csv',index=False);best.to_csv(out/'locked_choices.csv')
    del ti,vi,xi
    q=pd.read_csv(hold/f'seed_{seed}'/'stage2_reserved_predictions.csv.gz',dtype={'chrom':str})
    ids=p.d[p.core.KC].assign(rowid=np.arange(len(p.d)))
    q=q.merge(ids,on=p.core.KC,how='left',validate='one_to_one',sort=False)
    check(q.rowid.notna().all(),'Unmatched reserved key')
    ix=q.rowid.to_numpy(int)
    check(np.array_equal(np.sort(ix),np.flatnonzero(s.split.to_numpy()[p.sid]=='test')) and q.partition.eq('test').all(),'Wrong reserved population')
    q['legacy']=boolean(q.legacy);q['clear']=boolean(q.clear)
    check(np.array_equal(q.legacy,s.legacy.to_numpy()[p.sid[ix]]) and np.array_equal(q.block,s.block.to_numpy()[p.sid[ix]]),'Reserved cohort/block mismatch')
    y,_,rf,_,_,_=p.tr.row_data(hd,p.sid,p.ct,tr,va)
    xf=p.tr.build_X(p.x,p.v,p.ct,tr)
    check(list(xf)==pd.read_csv(hold/'features_single_lgb_matched_params.csv').feature.tolist(),'Wrong base feature set')
    train_pair,score_pair=inputs(xf,rf,ix)
    for name,row in best.iterrows():
        print('Locked refit:',seed,name,flush=True)
        if name==MODELS[0]:q[name]=fit_linear(train_pair,y[rf],score_pair,row.value)
        else:q[name]=train_net(train_pair,y[rf],score_pair,name==MODELS[2],seed,row.value,epochs=int(row.epochs))
        check(np.isfinite(q[name]).all(),'Nonfinite new predictions')
    names=[*MODELS,'single_lgb',FULL]
    metrics,ci=cohort_metrics(q,names,seed,p.ev,True)
    frame=pd.DataFrame(metrics)
    saved=pd.read_csv(hold/'stage2_reserved_metrics.csv').query("cell_type=='all_cells' and seed==@seed and model==@FULL").set_index('cohort')
    np.testing.assert_allclose(frame[frame.model==FULL].set_index('cohort').sort_index()[['n','positive','auc','ap']],saved.sort_index()[['n','positive','auc','ap']],atol=1e-8,rtol=0)
    q[p.core.KC+['block','clear','y_true','legacy']+names].to_csv(out/'generic_predictions.csv.gz',index=False)
    frame.to_csv(out/'generic_metrics.csv',index=False);pd.DataFrame(ci).to_csv(out/'generic_paired_ci.csv',index=False)
    return frame


def spatial(p,out,threads):
    """Hold validation sites fixed and purge their 100-kb parents from the training partition."""
    seed=42;s=split_for(p,seed);g=(s.chrom.astype(str)+'|'+((s.pos_based-1)//100000).astype(str)).to_numpy()
    va=np.flatnonzero(s.split=='val');orig=np.flatnonzero(s.split=='train')
    fit=orig[~np.isin(g[orig],np.unique(g[va]))]
    check(len(np.unique(g[fit]))>=10 and not set(g[fit])&set(g[va]),'Insufficient disjoint training blocks')
    a=SimpleNamespace(**p.cfg);a.threads=threads
    h=np.full_like(p.h,np.nan);h[np.r_[fit,va]]=p.h[np.r_[fit,va]]
    a1,b1=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+500).split(fit,groups=g[fit]))
    it,iv=fit[a1],fit[b1];sy=p.tr.site_labels(h,it,iv);ok=sy>=0
    check(set(sy[ok])=={0,1},'Missing inner Stage-1 class after purge')
    trial=[]
    for ratio in p.tr.RATIOS:
        pp,_=p.tr.fit_prior(p.x1,h,g,it,iv,ratio,seed,a);trial.append((aucap(sy[ok],pp[ok]),ratio))
    ratio=max(trial,key=lambda v:(v[0]['auc'],v[0]['ap']))[1]
    psi,audit_i=p.tr.make_ps(p.x1,h,g,it,iv,ratio,seed,a)
    yi,_,ri,rv,_,_=p.tr.row_data(h,p.sid,p.ct,it,iv)
    xi=p.tr.build_X(p.x,p.v,p.ct,it)
    best,trials=p.tr.tune(p.tr.add_ps(xi,psi,p.sid),yi,ri,rv,seed,a)
    del xi,psi
    ps,audit=p.tr.make_ps(p.x1,h,g,fit,va,ratio,seed,a)
    y,clear,rfit,_,rscore,_=p.tr.row_data(h,p.sid,p.ct,fit,va)
    x=p.tr.build_X(p.x,p.v,p.ct,fit);q=p.d.iloc[rscore][p.core.KC].copy()
    q['block']=g[p.sid[rscore]];q['clear']=clear[rscore];q['legacy']=s.legacy.to_numpy()[p.sid[rscore]];q['y_true']=y[rscore]
    q[FULL]=p.tr.refit(p.tr.add_ps(x,ps,p.sid),y,rfit,rscore,best,seed,a)
    q[MATCH]=p.tr.refit(x,y,rfit,rscore,best,seed,a)
    old=p.core.read(p.dev/'seed_42'/'validation_predictions.csv')
    q=q.merge(old[p.core.KC+[FULL,MATCH]].rename(columns={FULL:'original_10kb_full',MATCH:'original_10kb_matched'}),on=p.core.KC,validate='one_to_one',how='left')
    check(len(q)==len(old) and q[['original_10kb_full','original_10kb_matched']].notna().all().all(),'10-kb validation predictions do not align')
    rows,ci=cohort_metrics(q,[FULL,MATCH,'original_10kb_full','original_10kb_matched'],seed,p.ev,True)
    pd.DataFrame(rows).to_csv(out/'spatial_validation_metrics.csv',index=False)
    pd.DataFrame(ci).to_csv(out/'spatial_validation_differences.csv',index=False)
    pd.DataFrame(trials).to_csv(out/'spatial_lgb_inner_search.csv',index=False)
    pd.DataFrame([dict(**m,ratio=r) for m,r in trial]).to_csv(out/'spatial_stage1_inner_search.csv',index=False)
    pd.DataFrame([dict(phase=k,**r) for k,rr in [('inner',audit_i),('outer',audit)] for r in rr]).to_csv(out/'spatial_group_audit.csv',index=False)
    pd.DataFrame([dict(seed=seed,original_train_sites=len(orig),retained_train_sites=len(fit),retained_train_records=len(rfit),val_sites=len(va),purged_sites=len(orig)-len(fit),overlap_100kb=0,train_blocks=len(set(g[fit])),val_blocks=len(set(g[va])),ratio=ratio,best_config=best['config'],best_iters=best['iters'])]).to_csv(out/'spatial_counts.csv',index=False)
    q.to_csv(out/'spatial_predictions.csv.gz',index=False)

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,default=Path.cwd());arg.add_argument('--holdout')
    arg.add_argument('--task',choices=['all','generic','spatial'],default='all')
    arg.add_argument('--threads',type=int,default=4)
    a=arg.parse_args()
    if a.threads < 1:
        arg.error('--threads must be positive')
    root=a.root.resolve();p=load_project(root)
    out=p.base/'family_spatial_revision'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    info=dict(analysis='Brain only',family='post-hoc additional comparators; choices locked on inner blocks; unweighted fitting, no test tuning',spatial='seed 42 development validation; 100-kb parents of validation removed from original training pool; both protocols scored under thresholds from retained training',neural='CPU Adam; maximum 24 epochs; patience 5; AUROC then AP',task=a.task)
    (out/'protocol.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('OUTPUT:',out,flush=True);failures=[]
    with threadpool_limits(limits=a.threads):
        if a.task in ('all','generic'):
            try:
                hold=find_hold(p,a.holdout);allrows=[]
                for seed in SEEDS:
                    d=out/f'seed_{seed}';d.mkdir()
                    print('Generic classifiers, seed',seed,flush=True)
                    allrows.append(generic(p,seed,hold,d))
                    pd.concat(allrows).groupby(['cohort','model'])[['auc','ap']].agg(['mean','count']).to_csv(out/'generic_summary.csv')
            except Exception:
                failures.append('generic');(out/'error_generic.txt').write_text(traceback.format_exc(),encoding='utf-8');traceback.print_exc()
        if a.task in ('all','spatial'):
            try:
                print('Spatial sensitivity, seed 42, 100-kb groups',flush=True);spatial(p,out,a.threads)
            except Exception:
                failures.append('spatial');(out/'error_spatial.txt').write_text(traceback.format_exc(),encoding='utf-8');traceback.print_exc()
    (out/'status.json').write_text(json.dumps({'requested':a.task,'failed':failures}),encoding='utf-8')
    archive(out,'brain_family_spatial_results.zip')
    if failures:sys.exit(1)

if __name__=='__main__':main()
