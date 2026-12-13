"""Small synthetic integration test for core lock, Q75, and reserved region sampling."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_wig_next_round import partition
from expansion_data import prepare_raw,common_static,WINDOW_NAMES
from run_expansion_round import raw_context,common_dynamic
from run_final_confirmation import core_confirmation,region_confirmation

with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=2):
    root=Path(td);out=root/'out';out.mkdir();rng=np.random.default_rng(42)
    nblocks=120;length=nblocks*10000;dna='CGAAAAAAAA'*(length//10);fa=root/'tiny.fa';fa.write_text('>chr1\n'+'\n'.join(dna[i:i+80] for i in range(0,len(dna),80))+'\n')
    blocks=np.arange(nblocks);p=(blocks[:,None]*10000+np.array([*range(1,151,10),*range(1001,1051,10),*range(3001,3051,10),*range(5001,5051,10)])).ravel();n=len(p);cells=['B','Monocytes','NK','T_naive','T_reg'];k=len(cells)
    mc=rng.choice([0.,20.,40.,80.],size=(n,k)).astype(np.float32);hm=np.where(rng.random((n,k))<.35,rng.uniform(15,85,(n,k)),0).astype(np.float32)
    core=np.flatnonzero(np.isin((p-1)%10000,np.arange(0,100,10)));sites=pd.DataFrame(dict(chrom='1',pos_based=p[core]));g=np.array([f'1|{(x-1)//10000}' for x in p[core]]);split=partition(g,42);sx=pd.DataFrame({'BIO_GC':rng.random(len(core)),'static_B':rng.random(len(core))}).astype(np.float32);base,names=raw_context(mc[core]);d=SimpleNamespace(sites=sites,sx=sx,dx=base,dynamic=names,center=mc[core],h=hm[core],cells=cells,g=g,split=split,historical=np.arange(len(core))%2==0,input_ok=np.ones((len(core),k),bool))
    wdir=root/'tracks';wdir.mkdir()
    for j,cell in enumerate(cells):
        for mod,values in [('5mC',mc[:,j]),('5hmC',hm[:,j])]:
            (wdir/f'PBMC_{mod}_CPG_1_{cell}.bs_1.wig').write_text('variableStep chrom=chr1 span=1\n'+''.join(f'{x+1} {v}\n{x+2} {v}\n' for x,v in zip(p,values)))
    cp=root/'islands.bed';cp.write_text(''.join(f'chr1\t{b*10000}\t{b*10000+200}\n' for b in blocks));gtf=root/'tiny.gtf';gtf.write_text('chr1\ttest\tgene\t1\t1000\t.\t+\t.\tgene_id "g1";\nchr1\ttest\texon\t1\t100\t.\t+\t.\tgene_id "g1";\n')
    a=SimpleNamespace(seed=42,folds=3,threads=2,prior_iters=3,rounds=3,bootstrap=3,fixed_only=False,skip_q75=False,extra_island=100,per_region=50,region_holdout=30,score_reserved=True,min_mc_types=3,brain_wig_dir=None,pbmc_wig_dir=str(wdir))
    s,extra,m,h,arr,islands=prepare_raw(root,'PBMC',d,fa,cp,a,out,root/'cache');assert (extra.split=='reserved').any();assert np.allclose(m[:len(core)],mc[core]);assert np.allclose(h[:len(core)],hm[core]);d.cpg_region=np.array(['island']*len(core));rc,rn=raw_context(m[:len(core)]);dx=np.concatenate([rc,arr[:len(core)]],axis=2);core_confirmation(d,sx.to_numpy(),sx.columns.tolist(),dx,rn+WINDOW_NAMES,a,out/'core','PBMC')
    q=pd.read_csv(out/'core/reserved/metrics.csv');assert {'core','historical','other_core'}<=set(q.cohort);assert 'two_stage_compressed' in q.model.values;assert (out/'core/locked_models.json').exists();assert (out/'core/strong_signal_q75/metrics.csv').exists();assert 'historical' in pd.read_csv(out/'core/reserved/paired_reserved_intervals.csv').cohort.values
    ed=out/'regional';ed.mkdir();st,stn,region,_=common_static(s,fa,gtf,islands,ed);nc=len(core);H=np.where(np.isfinite(m),h,np.nan);H[:nc]=d.h;ok=np.isfinite(m);ok[:nc]=d.input_ok
    dd=SimpleNamespace(sites=s,cells=cells,g=np.r_[d.g,extra.block.astype(str).to_numpy()],split=np.r_[d.split,extra.split.astype(str).to_numpy()],historical=np.r_[d.historical,np.zeros(len(extra),bool)],center=m,h=H,input_ok=ok,cpg_region=region)
    X,names=common_dynamic(m,arr);region_confirmation(dd,st,stn,X,names,nc,a,ed,'PBMC');assert 'non_island' in pd.read_csv(ed/'metrics.csv').cohort.values
    print('FINAL CONFIRMATION SMOKE TEST PASSED')
