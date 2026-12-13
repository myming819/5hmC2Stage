"""Portable prepared-input archives for the revised 5hmC2Stage workflow."""
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE / 'reference'


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def settings():
    s = json.loads((REF / 'settings.json').read_text(encoding='utf8'))
    if file_sha(HERE / 'run_targeted_finish.py') != s['script_sha256']:
        raise ValueError('Archived training source SHA256 mismatch')
    return {k:v for k,v in s.items() if k not in ('root','dataset','seeds','script_sha256','resume_dir')}


def config(seed, **overrides):
    s = settings()
    s.update(seed=seed, score_reserved=True, extra_island=0, per_region=0,
             region_holdout=0, min_mc_types=3)
    s.update(overrides)
    return SimpleNamespace(**s)


def save_prepared(path, d, sx, stat, dx, names, dataset, seed):
    """Save the model matrices without pickle or any dtype conversion of signals."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp)
        sites = d.sites[['chrom','pos_based']].copy()
        sites['block'] = d.g; sites['split'] = d.split
        sites['historical'] = d.historical; sites['region'] = d.cpg_region
        sites.to_csv(p/'sites.csv.gz',index=False)
        np.savez_compressed(p/'arrays.npz',sx=sx,dx=dx,center=d.center,h=d.h,input_ok=d.input_ok)
        meta = dict(dataset=dataset,seed=int(seed),cells=list(d.cells),static=list(stat),dynamic=list(names),
                    sx_shape=list(sx.shape),dx_shape=list(dx.shape),
                    files={n:file_sha(p/n) for n in ('sites.csv.gz','arrays.npz')})
        (p/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
        part=path.with_suffix('.partial')
        with zipfile.ZipFile(part,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
            for n in ('metadata.json','sites.csv.gz','arrays.npz'): z.write(p/n,n)
        part.replace(path)
    return meta


def load_prepared(path):
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        p=Path(tmp)
        for n in ('metadata.json','sites.csv.gz','arrays.npz'):
            with z.open(n) as src,open(p/n,'wb') as dst:
                import shutil
                shutil.copyfileobj(src,dst,1024*1024)
        m=json.loads((p/'metadata.json').read_text(encoding='utf8'))
        for n,h in m['files'].items():
            if n not in ('sites.csv.gz','arrays.npz') or file_sha(p/n)!=h: raise ValueError('Prepared input checksum mismatch')
        s=pd.read_csv(p/'sites.csv.gz',dtype={'chrom':str,'block':str,'split':str,'region':str})
        hist=s.historical.astype(str).str.lower().map({'true':True,'false':False,'1':True,'0':False})
        if hist.isna().any():raise ValueError('Invalid HC-CpG membership')
        with np.load(p/'arrays.npz',allow_pickle=False) as a:
            sx=a['sx'];dx=a['dx'];center=a['center'];h=a['h'];ok=a['input_ok']
    n=len(s); k=len(m['cells']);stat=m['static'];names=m['dynamic']
    if (sx.shape!=(n,len(stat)) or dx.shape!=(n,k,len(names)) or
        center.shape!=h.shape or h.shape!=ok.shape or h.shape!=(n,k) or
        len(set(stat))!=len(stat) or len(set(names))!=len(names) or
        not s.split.isin(['train','val','reserved']).all() or s.duplicated(['chrom','pos_based']).any() or
        s.groupby('block').split.nunique().max()!=1):
        raise ValueError('Invalid input shapes, membership or genomic split')
    d=SimpleNamespace(sites=s[['chrom','pos_based']].copy(),g=s.block.to_numpy(str),split=s.split.to_numpy(str),
        historical=hist.to_numpy(bool),cpg_region=s.region.to_numpy(str),cells=m['cells'],center=center,h=h,input_ok=ok.astype(bool))
    return d,sx,stat,dx,names,m


def validate_reference(d,sx,stat,dx,names,ds,seed):
    import run_ps_only_ablation as ab
    import run_targeted_finish as t
    ref=REF/ds/f'seed_{seed}'
    s=d.sites.assign(block=d.g,split=d.split,historical=d.historical)
    for c in ('chrom','block','split'):s[c]=s[c].astype(str)
    old=pd.read_csv(ref/'core_split.csv.gz',dtype={'chrom':str,'block':str,'split':str})
    ab.check_frame(s,old,['chrom','pos_based','block','split','historical'],'Archived membership and split')
    ft=np.flatnonzero(d.split=='train'); th=t.threshold_for(d,ft,'gmm')
    old=pd.read_csv(ref/'gmm/thresholds.csv')
    if list(old.cell)!=list(d.cells) or not np.allclose(old.threshold,th,rtol=1e-7,atol=1e-8):raise ValueError('GMM thresholds differ from archive')
    manifest=pd.read_csv(ref/'gmm/feature_manifest.csv')
    d._static_names=stat
    for name,mode,ps in [('direct_matched','direct',{}),('lite_tuned','dynamic',{'PS_gmm':np.zeros(len(d.sites),np.float32)})]:
        _,cols=t.row_matrix(d,sx,dx,names,ft,np.array([ft[0]*len(d.cells)]),mode,ps)
        if cols!=manifest.loc[manifest.model==name,'feature'].tolist():raise ValueError(f'Feature order changed: {name}')
    return ref
