"""Locate or reconstruct full PBMC stage-2 input, then launch the existing revision batch."""
import argparse
import csv
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CELL_TYPES = ["B", "Monocytes", "NK", "T_naive", "T_reg"]
MC_COLS = [f"mC_{c}" for c in CELL_TYPES]
K = ['chrom','pos_based']
DERIVABLE = {'cell_mc_mean','cell_mc_std','cell_mc_q90','cell_mc_mean_x_site_mC','mC_site_missing','mC_promoter_missing'}
P3 = ['mC_site_mean','mC_site_std','mC_site_min','mC_site_max','mC_site_range','mC_site_top2gap','mC_site_non_nan_count']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(frame):
    chrom=frame.chrom.astype('string').str.strip().str.replace(r'(?i)^chr','',regex=True)
    pos=pd.to_numeric(frame.pos_based,errors='raise')
    check(chrom.notna().all() and chrom.ne('').all() and pos.notna().all() and ((pos>=1)&(pos%1==0)).all(),'Invalid site keys')
    return pd.MultiIndex.from_arrays([chrom.astype(str),pos.astype('int64')],names=K)


def header(fileobj):
    line=fileobj.readline(1024*1024)
    check(len(line)<1024*1024,'CSV header too long')
    return set(next(csv.reader([line.decode('utf-8-sig')])))


def ignored(name):
    return 'brain' in name.lower() and 'pbmc' not in name.lower()


def scan(root,out,required,seq,motif):
    rows=[]
    locations={}
    archive_members={}
    def register(path,cols,loc):
        low=str(path).lower()
        missing=required-cols
        roles=[]
        if not (missing-DERIVABLE):
            roles.append('table')
        if (set(K)|{'gene_id','dist_to_TSS'})<=cols:
            roles.append('gene')
        if (set(K)|seq)<=cols:
            roles.append('sequence')
        if (motif|{'gene_id'})<=cols and 'pos_based' not in cols:
            roles.append('motif')
        if (set(MC_COLS)|{'gene_id'})<=cols and 'pos_based' not in cols:
            roles.append('promoter')
        if (set(K)|set(seq)|motif|{'dist_to_TSS'})<=cols:
            roles.append('static')
        if (set(K)|{'cell_type','mC_site_this_cell'})<=cols and 'dynamic_site_mc' in low:
            roles.append('centers')
        if roles or ('pbmc' in low and any(w in low for w in ('stage2','promoter','long_table','features_from','topk100','with_gene','dynamic_site'))):
            rows.append(dict(path=str(path),roles='|'.join(roles),missing_required_count=len(missing),missing_columns='|'.join(sorted(missing))))
        if roles:
            locations[str(path)]=(loc,cols,roles)
    for folder,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if d.lower() not in {'.git','__pycache__','node_modules','.venv','pbmc_input_recovery','pbmc_highlow_batch'} and not ignored(d)]
        for name in files:
            p=Path(folder)/name
            low=name.lower()
            if ignored(str(p.relative_to(root))):
                continue
            try:
                if low.endswith(('.csv','.csv.gz')):
                    with (gzip.open if low.endswith('.gz') else open)(p,'rb') as f:
                        register(p,header(f),p)
                elif low.endswith('.zip'):
                    with zipfile.ZipFile(p) as z:
                        for m in z.infolist():
                            mn=m.filename.lower()
                            if not mn.endswith('.csv') or ignored(mn) or not any(s in mn for s in ('stage2_cell','long_table_with_cont_signal','seq_features_from','promoter_5mc','gene_tflist','long_table_with_gene','site_multimodal','dynamic_site_mc')):
                                continue
                            with z.open(m) as f:
                                cols=header(f)
                            register(str(p)+'!'+m.filename,cols,(p,m.filename))
            except (OSError,UnicodeError,ValueError,StopIteration,csv.Error,zipfile.BadZipFile,RuntimeError,EOFError) as e:
                rows.append(dict(path=str(p),roles='unreadable',missing_columns=str(e)))
    pd.DataFrame(rows,columns=['path','roles','missing_required_count','missing_columns']).to_csv(out/'input_inventory.csv',index=False)
    return locations


def materialize(loc,out):
    if isinstance(loc,Path):
        return loc
    p,member=loc
    import hashlib
    key=hashlib.sha256((str(p)+'!'+member).encode()).hexdigest()[:16]
    dest=out/(key+'_'+Path(member).name)
    if not dest.exists():
        with zipfile.ZipFile(p) as z,z.open(member) as src,dest.open('wb') as dst:
            shutil.copyfileobj(src,dst,1024*1024)
    return dest


def candidates(locations,role):
    return [k for k,(_,_,roles) in locations.items() if role in roles]


def component(locations,role,expected,overrides,optional=False):
    if role in overrides:
        return overrides[role]
    matches=[k for k in candidates(locations,role) if 'pbmc' in k.lower()]
    def rank(k):
        leaf=k.replace('!','/').replace('\\','/').split('/')[-1].lower().removesuffix('.gz')
        exact=leaf in expected
        common=any(s in k.lower().replace('\\','/') for s in ('feature_output/pbmc_cpg_all_union/','data/data_out/pbmc_cpg_all_union/'))
        return (exact,common,'!' not in k)
    if not matches and optional:
        return None
    check(matches,f'Missing PBMC component: {role}. See input_inventory.csv; use --{role} if the file is outside this project or in a neutral directory.')
    top=max(map(rank,matches))
    winners=[k for k in matches if rank(k)==top]
    check(len(winners)==1,f'Ambiguous PBMC {role}; specify --{role}. Candidates: '+str(winners))
    return locations[winners[0]][0]


def wide_input(wide):
    hdr=pd.read_csv(wide,nrows=0).columns
    cols={c.lower():c for c in hdr}
    mc=[cols['5mc_signal_'+c.lower()] for c in CELL_TYPES]
    w=pd.read_csv(wide,usecols=K+mc,dtype={'chrom':str})
    sites=index(w)
    check(sites.is_unique,'Duplicate sites in hmc5 reference')
    values=w[mc].apply(pd.to_numeric,errors='raise').to_numpy(dtype=float)
    return sites,np.where(np.isfinite(values)&(values>=0),values,np.nan)


def aligned_centers(path,sites,observed,col,check_second=False):
    seen=np.zeros(observed.shape,dtype=bool)
    center=np.full(observed.shape,np.nan)
    cols=K+['cell_type',col]+(['mC_site_this_cell'] if check_second else [])
    for chunk in pd.read_csv(path,usecols=cols,chunksize=32000,dtype={'chrom':str}):
        ids=sites.get_indexer(index(chunk))
        chunk=chunk.loc[ids>=0]
        ids=ids[ids>=0]
        cells=pd.Categorical(chunk.cell_type.str.strip(),categories=CELL_TYPES).codes
        check((cells>=0).all(),'Non-PBMC cell type in matching site rows')
        rr=ids*5+cells
        check(len(np.unique(rr))==len(rr) and not seen[ids,cells].any(),'Duplicate site x cell keys')
        x=pd.to_numeric(chunk[col],errors='raise').to_numpy(float)
        check((~np.isfinite(x)|(x>=0)).all(),'Negative 5mC feature')
        if check_second:
            check(np.allclose(x,chunk.mC_site_this_cell,equal_nan=True,rtol=1e-5,atol=1e-4),'Inconsistent center 5mC columns')
        center[ids,cells]=x
        seen[ids,cells]=True
    mask=np.isfinite(observed)
    check(seen.any(1).all() and seen[mask].all() and np.allclose(observed[mask],center[mask],rtol=1e-5,atol=1e-4),
          'Insufficient hmc5 site coverage or center 5mC disagrees with reference')
    return center


def add_computed(df,missing):
    # These four summaries are always replaced from the current fitting partition by RowMatrix.
    for c in sorted(missing & {s for s in DERIVABLE if s.startswith('cell_mc_')}):
        df[c]=0.
    for dest,src in [('mC_site_missing','mC_site_this_cell'),('mC_promoter_missing','mC_promoter_this_cell')]:
        if dest in missing:
            df[dest]=df[src].isna().astype('int8')
    return df


def normalize_table(path,cols,required,features,out):
    missing=required-cols
    if not missing:
        return path
    dest=out/'normalized_pbmc_features.csv.gz'
    use=[c for c in K+['cell_type']+features if c in cols]
    with gzip.open(dest,'wt',encoding='utf-8',newline='',compresslevel=1) as f:
        for i,chunk in enumerate(pd.read_csv(path,usecols=use,chunksize=8192,dtype={'chrom':str})):
            add_computed(chunk,missing).to_csv(f,index=False,header=i==0)
    return dest

# Relative feature formulas from the archived P4 builder, using the PBMC cell list above.
def _pick_this_cell_value(df: pd.DataFrame, cell_col: str, value_cols: list, out_name: str) -> pd.Series:
    col_map = {ct: f"mC_{ct}" for ct in CELL_TYPES}
    for c in col_map.values():
        if c not in df.columns:
            raise ValueError(f"Cannot build {out_name}: missing column {c}")

    vals = df[[col_map[ct] for ct in CELL_TYPES]].to_numpy(dtype=np.float32, copy=False)
    idx = df[cell_col].map({ct: i for i, ct in enumerate(CELL_TYPES)}).fillna(-1).astype(int).to_numpy()
    out = np.full(len(df), np.nan, dtype=np.float32)
    ok = idx >= 0
    out[ok] = vals[np.arange(len(df))[ok], idx[ok]]
    return pd.Series(out, name=out_name)


def _add_promoter_relative_features(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    long_df must already contain promoter mC columns mC_OPC..mC_EXC2
    """
    df = long_df.copy()

    m = df[MC_COLS].mean(axis=1, skipna=True).astype("float32")
    s = df[MC_COLS].std(axis=1, skipna=True).fillna(0.0).astype("float32")

    df["mC_promoter_mean_cells"] = m
    df["mC_promoter_std_cells"] = s
    df["mC_promoter_this_cell"] = _pick_this_cell_value(df, "cell_type", MC_COLS, "mC_promoter_this_cell").astype("float32")

    df["mC_promoter_delta"] = (df["mC_promoter_this_cell"] - df["mC_promoter_mean_cells"]).astype("float32")
    df["mC_promoter_z"] = np.where(
        df["mC_promoter_std_cells"] > 0,
        df["mC_promoter_delta"] / df["mC_promoter_std_cells"],
        0.0
    ).astype("float32")

    rank_pct = df[MC_COLS].rank(axis=1, method="average", pct=True)
    rank_input = pd.concat([df[["cell_type"]], rank_pct], axis=1)
    df["mC_promoter_rank_pct"] = _pick_this_cell_value(rank_input, "cell_type", MC_COLS, "mC_promoter_rank_pct").astype("float32")

    return df


def _add_site_relative_features_from_p3a(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix bug: P3a provides mC_site_this_cell (not mC_this_cell).
    Add richer site-relative features.
    """
    df = long_df.copy()

    needed = ["mC_site_this_cell", "mC_site_mean", "mC_site_std"]
    if all(c in df.columns for c in needed):
        x = pd.to_numeric(df["mC_site_this_cell"], errors="coerce")
        m = pd.to_numeric(df["mC_site_mean"], errors="coerce")
        s = pd.to_numeric(df["mC_site_std"], errors="coerce").fillna(0.0)

        df["mC_site_delta"] = (x - m).astype("float32")
        df["mC_site_z"] = np.where(s > 0, df["mC_site_delta"] / s, 0.0).astype("float32")

        if "mC_site_range" in df.columns:
            rng = pd.to_numeric(df["mC_site_range"], errors="coerce")
            df["mC_site_range_over_mean"] = np.where(
                np.abs(m) > 1e-6, rng / (np.abs(m) + 1e-6), 0.0
            ).astype("float32")

        if "mC_site_top2gap" in df.columns:
            gap = pd.to_numeric(df["mC_site_top2gap"], errors="coerce")
            df["mC_site_top2gap_over_std"] = np.where(
                s > 0, gap / (s + 1e-6), 0.0
            ).astype("float32")

    return df


def _add_site_promoter_coupling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Couple local site mC and promoter mC.
    """
    out = df.copy()

    need1 = ["mC_site_this_cell", "mC_promoter_this_cell"]
    if all(c in out.columns for c in need1):
        site = pd.to_numeric(out["mC_site_this_cell"], errors="coerce")
        prom = pd.to_numeric(out["mC_promoter_this_cell"], errors="coerce")
        out["mC_site_minus_promoter"] = (site - prom).astype("float32")
        out["mC_site_over_promoter"] = np.where(
            np.abs(prom) > 1e-6, site / (prom + 1e-6), 0.0
        ).astype("float32")

    need2 = ["mC_site_z", "mC_promoter_z"]
    if all(c in out.columns for c in need2):
        out["mC_site_z_minus_promoter_z"] = (
            pd.to_numeric(out["mC_site_z"], errors="coerce") -
            pd.to_numeric(out["mC_promoter_z"], errors="coerce")
        ).astype("float32")

    if "mC_promoter_rank_pct" in out.columns and "mC_site_delta" in out.columns:
        out["mC_site_delta_x_promoter_rank"] = (
            pd.to_numeric(out["mC_site_delta"], errors="coerce") *
            pd.to_numeric(out["mC_promoter_rank_pct"], errors="coerce")
        ).astype("float32")

    return out


def _add_stage2_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a few safe interaction features.
    Keep them generic; cell_type one-hot will be done at training stage.
    """
    out = df.copy()

    pairs = [
        ("mC_site_delta", "mC_promoter_z", "mC_site_delta_x_promoter_z"),
        ("mC_site_z", "mC_promoter_rank_pct", "mC_site_z_x_promoter_rank"),
        ("mC_site_this_cell", "mC_promoter_this_cell", "mC_site_x_promoter_this_cell"),
        ("cell_hmc_mean", "mC_site_this_cell", "cell_hmc_mean_x_site_mC"),
        ("cell_mc_mean", "mC_site_this_cell", "cell_mc_mean_x_site_mC"),
    ]

    for c1, c2, out_name in pairs:
        if c1 in out.columns and c2 in out.columns:
            x1 = pd.to_numeric(out[c1], errors="coerce")
            x2 = pd.to_numeric(out[c2], errors="coerce")
            out[out_name] = (x1 * x2).astype("float32")

    if "mC_site_this_cell" in out.columns and "mC_site_mean" in out.columns:
        x = pd.to_numeric(out["mC_site_this_cell"], errors="coerce")
        m = pd.to_numeric(out["mC_site_mean"], errors="coerce")
        out["mC_site_this_over_mean"] = np.where(np.abs(m) > 1e-6, x / (m + 1e-6), 0.0).astype("float32")

    if "mC_promoter_this_cell" in out.columns and "mC_promoter_mean_cells" in out.columns:
        x = pd.to_numeric(out["mC_promoter_this_cell"], errors="coerce")
        m = pd.to_numeric(out["mC_promoter_mean_cells"], errors="coerce")
        out["mC_promoter_this_over_mean"] = np.where(np.abs(m) > 1e-6, x / (m + 1e-6), 0.0).astype("float32")

    return out



def read_sites(path,sites,cols):
    gene='gene_id' in cols
    numeric=[c for c in cols if c!='gene_id']
    values=np.full((len(sites),len(numeric)),np.nan,dtype='float32')
    names=np.full(len(sites),'',dtype=object)
    seen=np.zeros(len(sites),dtype=bool)
    for chunk in pd.read_csv(path,usecols=K+cols,chunksize=8192,dtype={'chrom':str}):
        ids=sites.get_indexer(index(chunk))
        chunk=chunk.loc[ids>=0,cols].copy()
        chunk['sid']=ids[ids>=0]
        if gene:
            chunk['gene_id']=chunk.gene_id.fillna('').astype(str).str.strip().str.split('.',n=1,regex=False).str[0]
        chunk=chunk.drop_duplicates()
        ids=chunk.sid.to_numpy(int)
        check(len(np.unique(ids))==len(ids),f'Conflicting values for the same site in {path}')
        x=chunk[numeric].to_numpy(dtype='float32')
        old=seen[ids]
        check(np.allclose(values[ids[old]],x[old],equal_nan=True),f'Inconsistent site annotations in {path}')
        if gene:
            v=chunk.gene_id.to_numpy()
            check(np.array_equal(names[ids[old]],v[old]),f'Inconsistent gene mapping in {path}')
            names[ids]=v
        values[ids]=x
        seen[ids]=True
    check(seen.all(),f'{path} covers only {seen.sum()}/{len(sites)} hmc5 CpGs')
    df=pd.DataFrame(values,columns=numeric)
    if gene:
        df['gene_id']=names
    return df


def gene_table(path,cols):
    df=pd.read_csv(path,usecols=['gene_id']+cols)
    df['gene_id']=df.gene_id.fillna('').astype(str).str.strip().str.split('.',n=1,regex=False).str[0]
    df=df.loc[df.gene_id.ne('')].drop_duplicates()
    check(not df.gene_id.duplicated().any(),f'Conflicting gene rows in {path}')
    return df.set_index('gene_id')


def rebuild(locations,overrides,sites,observed,catalog,out,log):
    static=catalog.loc[catalog.role.eq('static'),'feature'].tolist()
    required_stat=catalog.loc[catalog.archived_pbmc & catalog.role.eq('static'),'feature'].tolist()
    motif=[c for c in required_stat if c.startswith('MA')]
    seq=[c for c in static if c not in motif and c!='dist_to_TSS']
    def get(role,names,optional=False):
        source=component(locations,role,names,overrides,optional)
        if source is None:
            return None
        log['components'][role]=str(source)
        return materialize(source,out)
    gene=get('gene',['all_cells_union_cpg_long_table_with_gene.csv'])
    prom=get('promoter',['pbmc_gene_promoter_5mc_5celltypes.csv'])
    ga=read_sites(gene,sites,['gene_id','dist_to_TSS'])
    promtab=gene_table(prom,MC_COLS)
    prom_values=promtab.reindex(ga.gene_id).reset_index(drop=True)
    check(prom_values.notna().any().any(),'No promoter 5mC could be joined by gene ID')
    static_path=get('static',['stage1_site_multimodal_union.csv'],optional=True) if ('static' in overrides or not (candidates(locations,'sequence') and candidates(locations,'motif'))) else None
    if static_path:
        hdr=pd.read_csv(static_path,nrows=0).columns
        stat=read_sites(static_path,sites,[c for c in static if c in hdr])
    else:
        seqpath=get('sequence',['seq_features_from_union.csv'])
        tfpath=get('motif',['gene_tflist_maxscore_topk100.csv'])
        hdr=pd.read_csv(seqpath,nrows=0).columns
        stat=read_sites(seqpath,sites,[c for c in seq if c in hdr])
        tf=gene_table(tfpath,motif).reindex(ga.gene_id).reset_index(drop=True)
        check(tf.notna().any().any(),'No motif scores could be joined by gene ID')
        stat=pd.concat([stat,ga[['dist_to_TSS']],tf],axis=1)
    check(set(required_stat)<=set(stat),'Static feature groups incomplete')
    center=observed
    if not np.isfinite(observed).all() or 'centers' in overrides:
        p3=get('centers',['dynamic_site_mc_from_union.csv'])
        center=aligned_centers(p3,sites,observed,'mC_site_this_cell')
    check(np.isfinite(center).any(1).all(),'At least one site lacks available 5mC in all types')
    base=sites.to_frame(index=False)
    dest=out/'rebuilt_pbmc_features.csv.gz'
    tmp=out/'building.csv.gz'
    dynamic=catalog.loc[catalog.role.eq('dynamic'),'feature'].tolist()
    with gzip.open(tmp,'wt',encoding='utf-8',newline='',compresslevel=1) as f:
        for start in range(0,len(base),4096):
            ix=np.arange(start,min(start+4096,len(base)))
            v=pd.DataFrame(center[ix].astype('float32'))
            stats=pd.DataFrame({'mC_site_mean':v.mean(axis=1),'mC_site_std':v.std(axis=1).fillna(0.),
                                'mC_site_min':v.min(axis=1),'mC_site_max':v.max(axis=1),
                                'mC_site_non_nan_count':v.notna().sum(axis=1)})
            stats['mC_site_range']=stats.mC_site_max-stats.mC_site_min
            ordered=np.sort(v.fillna(-np.inf).to_numpy(),axis=1)
            stats['mC_site_top2gap']=np.where(stats.mC_site_non_nan_count>=2,ordered[:,-1]-ordered[:,-2],np.nan)
            sid,ct=np.where(np.isfinite(center[ix]))
            siteids=ix[sid]
            d=pd.concat([stats.iloc[sid].reset_index(drop=True),prom_values.iloc[siteids].reset_index(drop=True)],axis=1)
            d['cell_type']=np.asarray(CELL_TYPES)[ct]
            d['mC_site_this_cell']=d['5mc_signal']=center[siteids,ct]
            d=add_computed(d,{'cell_mc_mean','cell_mc_std','cell_mc_q90'})
            d=_add_promoter_relative_features(d)
            d=_add_site_relative_features_from_p3a(d)
            d=_add_site_promoter_coupling_features(d)
            d=_add_stage2_interaction_features(d)
            d=add_computed(d,{'mC_site_missing','mC_promoter_missing'})
            chunk=pd.concat([base.iloc[siteids].reset_index(drop=True),stat.iloc[siteids].reset_index(drop=True),
                             d[['cell_type']+dynamic]],axis=1)
            chunk.to_csv(f,index=False,header=start==0)
    tmp.replace(dest)
    return dest


def prepare(root,batch,out,a,log):
    catalog=pd.read_csv(batch/'allowed_features.csv')
    req=set(catalog.loc[catalog.archived_pbmc,'feature'])|set(K)|{'cell_type'}
    seq=set(c for c in req if c.startswith(('BIO_','POS_','kmer')))
    motif=set(c for c in req if c.startswith('MA'))
    wide=(Path(a.wide) if a.wide else root/'data/data_out/PBMC_CPG_ALL_UNION/ALL_cells_union_CpG_4cols_high_conf_hmc5.csv').resolve()
    check(wide.is_file(),f'Missing hmc5 PBMC reference: {wide}')
    sites,observed=wide_input(wide)
    print(f'Checking {len(sites):,} PBMC reference sites. Scanning CSV headers ...',flush=True)
    locations=scan(root,out,req,seq,motif)
    complete=candidates(locations,'table')
    if a.features:
        explicit=Path(a.features).resolve()
        cols=set(pd.read_csv(explicit,nrows=0).columns)
        check(not (req-cols-DERIVABLE),'Explicit features file lacks required inputs')
        locations[str(explicit)]=(explicit,cols,['table'])
        complete=[str(explicit)]
    preferred=root/'model_input/PBMC_CPG_ALL_UNION/stage2_cell_static_dynamic_union.csv'
    def priority(k):
        name=k.lower().replace('\\','/').split('/')[-1].removesuffix('.gz')
        return (k==str(preferred),'pbmc' in k.lower(),name=='stage2_cell_static_dynamic_union.csv','!' not in k)
    ranks=sorted(set(map(priority,complete)),reverse=True)
    for rank in ranks:
        valid=[]
        for k in sorted(k for k in complete if priority(k)==rank):
            try:
                loc,cols,_=locations[k]
                path=materialize(loc,out)
                print('Checking candidate:',k,flush=True)
                aligned_centers(path,sites,observed,'5mc_signal',True)
                valid.append((k,path,cols))
            except (ValueError,OSError,EOFError) as e:
                log['rejected_candidates'][k]=str(e)
        check(len(valid)<=1,'Multiple equally ranked full-coverage tables; choose with --features: '+str([v[0] for v in valid]))
        if valid:
            k,path,cols=valid[0]
            log.update(method='existing feature table',source=k,derived_columns=sorted(req-cols))
            return wide,normalize_table(path,cols,req,catalog.feature.tolist(),out)
    check(not a.features,'The explicitly selected feature table failed. See diagnostic.json')
    print('No suitable assembled PBMC table. Rebuilding from PBMC annotation and 5mC inputs ...',flush=True)
    overrides={r:Path(getattr(a,r)).resolve() for r in ['gene','promoter','static','sequence','motif','centers'] if getattr(a,r)}
    log['method']='rebuild'
    return wide,rebuild(locations,overrides,sites,observed,catalog,out,log)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--batch-dir',default='pbmc_revision_batch')
    p.add_argument('--prepare-only',action='store_true')
    for name in ['wide','features','gene','sequence','motif','static','promoter','centers']:
        p.add_argument('--'+name)
    a,other=p.parse_known_args()
    root=Path(a.root).resolve()
    batch=(root/a.batch_dir).resolve()
    out=root/'revision_results/pbmc_input_recovery'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    log=dict(components={},rejected_candidates={})
    print('INPUT CHECK:',out,flush=True)
    try:
        check((batch/'run_pbmc_batch.py').is_file() and (batch/'allowed_features.csv').is_file(),f'Original PBMC batch missing: {batch}')
        wide,features=prepare(root,batch,out,a,log)
        log.update(status='ready',wide=str(wide),features=str(features))
    except Exception as e:
        log.update(status='blocked',reason=str(e),traceback=traceback.format_exc())
    (out/'diagnostic.json').write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding='utf-8')
    with zipfile.ZipFile(out/'pbmc_input_diagnostic.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('diagnostic.json','input_inventory.csv'):
            if (out/name).is_file():
                z.write(out/name,name)
    if log['status']!='ready':
        print('INPUT BLOCKED:',log['reason'],flush=True)
        print('DIAGNOSTIC ZIP:',out/'pbmc_input_diagnostic.zip',flush=True)
        return 1
    print('FEATURES:',features,flush=True)
    if a.prepare_only:
        return 0
    cmd=[sys.executable,'-u',str(batch/'run_pbmc_batch.py'),'--root',str(root),'--wide',str(wide),'--features',str(features),
         '--threads','4','--seeds','42','43','44','--bootstrap','500','--spatial-kb','50','100','200',*other]
    return subprocess.run(cmd,cwd=root,check=False).returncode


if __name__=='__main__':
    sys.exit(main())
