from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

K = ['chrom', 'pos_based']
CELLS = ['B', 'Monocytes', 'NK', 'T_naive', 'T_reg']


def require(ok, text):
    if not ok:
        raise ValueError(text)


def keys(frame):
    chrom = frame.chrom.astype('string').str.strip().str.replace(r'(?i)^chr', '', regex=True)
    pos = pd.to_numeric(frame.pos_based, errors='raise')
    require(chrom.notna().all() and chrom.ne('').all() and pos.notna().all()
            and (pos >= 1).all() and (pos % 1 == 0).all(), 'Invalid chromosome or one-based position')
    return pd.MultiIndex.from_arrays([chrom.astype(str), pos.astype('int64')], names=K)


def signal_columns(header, name):
    lookup = {c.lower(): c for c in header}
    return [lookup[f'{name}_{cell}'.lower()] for cell in CELLS]


def setup(root, a, out):
    wide = Path(a.wide) if a.wide else root/'data/data_out/PBMC_CPG_ALL_UNION/ALL_cells_union_CpG_4cols_high_conf_hmc5.csv'
    features = Path(a.features) if a.features else root/'model_input/PBMC_CPG_ALL_UNION/stage2_cell_static_dynamic_union.csv'
    for path in (wide, features):
        require(path.is_file(), f'Missing PBMC input: {path}. Supply --wide or --features for the corresponding PBMC CSV.')
    labels = pd.read_csv(wide, nrows=0).columns
    mc = signal_columns(labels, '5mc_signal')
    hm = signal_columns(labels, '5hmc_signal')
    w = pd.read_csv(wide, usecols=K+mc+hm, dtype={'chrom': str})
    site_index = keys(w)
    require(site_index.is_unique, 'Duplicate sites in the PBMC reference')
    sites = site_index.to_frame(index=False)
    def matrix(cols):
        v = w[cols].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
        return np.where(np.isfinite(v) & (v >= 0), v, np.nan)
    reference, observed = matrix(hm), matrix(mc)
    require((np.isfinite(reference).sum(axis=1) == 5).all(), 'hmc5 input includes sites with fewer than five measured 5hmC types')
    h = np.where(np.isfinite(observed), reference, np.nan)
    header = pd.read_csv(features, nrows=0).columns
    catalog = pd.read_csv(Path(__file__).with_name('allowed_features.csv'))
    catalog['present'] = catalog.feature.isin(header)
    catalog.to_csv(out/'feature_manifest.csv',index=False)
    require(catalog.loc[catalog.archived_pbmc, 'present'].all(), 'Expected PBMC feature absent. See feature_manifest.csv.')
    static, dynamic = [catalog.loc[catalog.present & catalog.role.eq(role),'feature'].tolist() for role in ['static','dynamic']]
    n = len(sites)
    sx = np.full((n,len(static)), np.nan, dtype='float32')
    dx = np.full((n,5,len(dynamic)), np.nan, dtype='float32')
    found = np.zeros((n,5),bool)
    static_set = np.zeros(n,bool)
    extra = 0
    for chunk in pd.read_csv(features, usecols=K+['cell_type']+static+dynamic,
                             dtype={**{c:'float32' for c in static+dynamic},'chrom':str}, chunksize=8192):
        sid = site_index.get_indexer(keys(chunk))
        extra += (sid<0).sum()
        take = sid>=0
        chunk = chunk.loc[take]
        sid = sid[take]
        cell = pd.Categorical(chunk.cell_type.str.strip(), categories=CELLS).codes
        require((cell>=0).all(),'Unexpected PBMC cell_type')
        for j in range(5):
            use = cell==j
            ii = sid[use]
            require(len(np.unique(ii))==len(ii) and not found[ii,j].any(),'Duplicate PBMC feature keys')
            if len(ii)==0:
                continue
            xs = chunk.loc[use,static].to_numpy('float32')
            require(not np.isinf(xs).any(),'Infinite static input')
            prior = static_set[ii]
            require(np.allclose(sx[ii[prior]],xs[prior],equal_nan=True),'Static features differ across cells at one site')
            sx[ii[~prior]] = xs[~prior]
            static_set[ii] = True
            xd = chunk.loc[use,dynamic].to_numpy('float32')
            xd[~np.isfinite(xd)] = np.nan
            dx[ii,j] = xd
            found[ii,j] = True
    center = dx[:,:,dynamic.index('5mc_signal')]
    aligned = np.isfinite(observed) & found & np.isfinite(center) & np.isclose(center,observed,rtol=1e-5,atol=1e-4)
    same = np.isclose(center,dx[:,:,dynamic.index('mC_site_this_cell')],equal_nan=True,rtol=1e-5,atol=1e-4)
    qc = pd.DataFrame({'cell':CELLS,'source_sites':n,'paired':np.isfinite(h).sum(0),
        'feature_rows':found.sum(0),'verified_paired_centers':aligned.sum(0),
        'paired_centers_missing_or_disagree':(np.isfinite(observed)&~aligned).sum(0),
        'feature_center_disagrees_with_site_mc':(found&~same).sum(0)})
    qc.to_csv(out/'input_qc.csv',index=False)
    require(static_set.all() and aligned.sum()==np.isfinite(observed).sum() and same[found].all(),
            'Feature coverage or 5mC values disagree with reference; see input_qc.csv. Supply full aligned PBMC P4 table with --features.')
    history = root/'model_output/table1/PBMC_stage1_cat_multiseed/seed_42/cat/global_site_scores.csv'
    old = None
    if history.exists():
        k = keys(pd.read_csv(history,usecols=K,dtype={'chrom':str}))
        require(k.is_unique,'Duplicate sites in historical score file')
        old = site_index.isin(k)
    print(f'PBMC sites={n:,}, paired rows={np.isfinite(h).sum():,}, static={len(static)}, dynamic={len(dynamic)} + 5 cell indicators, ignored feature rows outside hmc5={extra:,}',flush=True)
    pd.DataFrame([dict(wide=str(wide.resolve()),features=str(features.resolve()),site_count=n,rows_outside_reference=extra,
                       historical_score_file=str(history),historical_score_overlap=int(old.sum()) if old is not None else None)]).to_csv(out/'input_sources.csv',index=False)
    return SimpleNamespace(sites=sites,h=h,reference=reference,observed=observed,center=center,
          sx=pd.DataFrame(sx,columns=static),dx=dx,dynamic=dynamic,historical=old)


class RowMatrix:
    """Construct only the rows requested by the estimator. Linear row id is site * 5 + cell."""
    def __init__(self,data,fit,mode,ps=None):
        self.data,self.mode,self.ps = data,mode,ps
        v = data.center[fit]
        require(np.isfinite(v).any(0).all(),'Missing training 5mC for a PBMC cell type')
        self.summary = np.stack([np.nanmean(v,axis=0), np.nanstd(v,axis=0), np.nanquantile(v,.9,axis=0)])
        self.iloc = self

    def __getitem__(self,ids):
        d = self.data
        sid,ct = np.divmod(ids,5)
        arr = d.dx[sid,ct].copy()
        for j,name in enumerate(['cell_mc_mean','cell_mc_std','cell_mc_q90']):
            arr[:,d.dynamic.index(name)] = self.summary[j,ct]
        site_mc = arr[:,d.dynamic.index('mC_site_this_cell')]
        arr[:,d.dynamic.index('cell_mc_mean_x_site_mC')] = self.summary[0,ct]*site_mc
        parts = [arr, np.eye(5,dtype='float32')[ct]]
        if self.mode!='dynamic':
            parts.insert(0,d.sx.to_numpy(copy=False)[sid])
        if self.mode in ('ps','full'):
            p = np.asarray(self.ps[sid],dtype='float32')[:,None]
            parts.append(p)
            if self.mode=='full':
                names = ['mC_site_this_cell','mC_promoter_this_cell','mC_site_z','mC_site_minus_promoter']
                parts.append(p*arr[:,[d.dynamic.index(c) for c in names]])
        return np.concatenate(parts,axis=1)
