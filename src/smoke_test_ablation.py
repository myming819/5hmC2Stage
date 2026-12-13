"""Synthetic test of the three matched arms, prior reconstruction and block CIs."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
import run_targeted_finish as t
from run_ps_only_ablation import run_core

with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=2):
    root=Path(td); ref=root/'ref'; ref.mkdir();(ref/'gmm').mkdir();out=root/'out';out.mkdir(); rng=np.random.default_rng(42)
    n=1600;k=5;cells=['B','Monocytes','NK','T_naive','T_reg'];g=np.array([f'chr1|{i//10}' for i in range(n)]);split=np.array(['train' if i<1000 else 'val' if i<1300 else 'reserved' for i in range(n)])
    st=pd.DataFrame({'chrom':'chr1','pos_based':np.arange(n)*1000+1});center=rng.uniform(0,100,(n,k)).astype('float32');h=np.where(rng.random((n,k))<.23,center*.8,0).astype('float32');stat=['GC','seq_CpG'];sx=rng.random((n,2)).astype('float32');dx=np.stack([center,center*.5],axis=2);names=['mC_site_this_cell','mC_promoter_this_cell'];d=SimpleNamespace(sites=st,sx=pd.DataFrame(sx,columns=stat),dx=dx,dynamic=names,center=center,h=h,cells=cells,g=g,split=split,historical=np.arange(n)%2==0,input_ok=np.ones((n,k),bool),cpg_region=np.full(n,'island',object));a=SimpleNamespace(seed=42,folds=3,threads=2,prior_iters=3,rounds=3,quick=True,bootstrap=5)
    ft=np.flatnonzero(split=='train');va=np.flatnonzero(split=='val');te=np.flatnonzero(split=='reserved');audit=[];imp=[];ps=t.make_prior(d,sx,stat,ft,va,'gmm','recurrent','PBMC',a,audit,imp);th=t.threshold_for(d,ft,'gmm');task=t.Task(d,sx,stat,dx,names,ft,va,te,th,{'PS_gmm':ps},a,ref/'gmm','gmm');cfg=t.grid(a,'lgb')[0];task.search('direct_matched','direct',specs=[cfg]);task.search('full_tuned','full',('PS_gmm',),specs=[cfg]);t.save_json(ref/'gmm/locked_models.json',{'models':{'full_tuned':{'config':cfg},'direct_matched':{'config':cfg}}});t.table(ref/'gmm/feature_manifest.csv',task.features);ps[te]=t.prior_one(d,sx,ft,te,'gmm','recurrent','PBMC',a,0,'PS_gmm_reserved',audit,imp,stat);t.table(ref/'prior_audit.csv',audit)
    q=t.make_q(d,task.tv,task.high,task.clear,n);rows=[]
    for m in ('direct_matched','full_tuned'):
        x=task.models[m];B,_=task.matrix(task.tv,x['mode'],x['keys'],None);q[m]=x['model'].predict_proba(B)[:,1].astype('float32')
    q=q[q.clear]
    for cohort,v in [('core',q),('historical',q[q.historical]),('other_core',q[~q.historical])]:
        for cell,w in [('ALL',v),*v.groupby('cell_type',sort=False)]:
            y=w.y_true.to_numpy(int)
            for m in ('direct_matched','full_tuned'):rows.append(dict(cohort=cohort,cell=cell,model=m,n=len(y),positive=int(y.sum()),prevalence=y.mean(),**t.metric(y,w[m])))
    t.table(ref/'gmm/metrics.csv',rows)
    r=run_core(d,sx,stat,dx,names,a,out,'PBMC',ref);assert set(r.model)=={'direct_matched','full_ps_only','full_tuned'};assert len(pd.read_csv(out/'paired_reserved_intervals.csv'))==12;assert t.json.loads((out/'reproduction_status.json').read_text())['within_1e_5']
    print('MATCHED THREE-ARM SMOKE TEST PASSED')
