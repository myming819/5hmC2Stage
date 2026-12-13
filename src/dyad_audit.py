"""Coordinate-validated CpG dyads, historical signal reconciliation, label-free 5mC features.
Raw track positions are checked against one-based reference CpG coordinates; a validated shift is applied before dyad normalization. No read-depth inference.
"""
from pathlib import Path
import re, hashlib, gc
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from wig_features import parse_wig, _lookup, _open_text, canon_chrom, _window_features


def discover(root,dataset,cell,modality,explicit=None):
    base=Path(explicit) if explicit else root/'data/GSE197740_RAW'/('GSM7291623_Brain_wig' if dataset=='Brain' else 'GSM5929313_PBMC_wig')
    if not base.is_absolute():base=root/base
    name=f'{dataset}_{modality}_CPG_1_{cell}.bs_1.wig'.lower()
    hits=[p for p in base.rglob('*') if p.is_file() and p.name.lower() in (name,name+'.gz')]
    if len(hits)!=1:raise ValueError(f'Expected one exact {name}; found {hits}. Supply --{dataset.lower()}-wig-dir.')
    return hits[0]


def cpg_reference(path,sites):
    needed=set(sites.chrom.map(canon_chrom)); refs={}; c=None; chunks=[]
    def emit(c,chunks):
        if c not in needed:return
        if c in refs:raise ValueError(f'Duplicate reference contig {c}')
        s=np.frombuffer(''.join(chunks).upper().encode('ascii'),dtype=np.uint8)
        refs[c]=(np.flatnonzero((s[:-1]==67)&(s[1:]==71))+1).astype(np.int32)
    with _open_text(path) as f:
        for line in f:
            if line.startswith('>'):
                emit(c,chunks); c=canon_chrom(line[1:].split()[0]);chunks=[]
            elif c in needed:chunks.append(line.strip())
        emit(c,chunks)
    if set(refs)!=needed:raise ValueError(f'FASTA missing contigs {needed-set(refs)}')
    for c,z in sites.groupby(sites.chrom.map(canon_chrom)):
        if not membership(refs[c],z.pos_based.to_numpy(np.int64)).all():raise ValueError(f'Candidate coordinates not CpG C in {c}')
    return refs


def membership(sorted_p,q):
    i=np.searchsorted(sorted_p,q);ok=i<len(sorted_p); out=np.zeros(len(q),bool);out[ok]=sorted_p[i[ok]]==q[ok];return out



def choose_reference_offset(tracks, refs, min_cpg=.99):
    """Select a shift using reference CpG C/G membership alone, never target values.
    Require 99% overall and on every contig with at least 1000 records.
    If several shifts qualify, accept only if they produce the same reference dyad
    for every retained record (e.g. a G-only synthetic track); otherwise block.
    """
    counts = {s: 0 for s in (-1, 0, 1)}
    per = {}
    total = 0
    for chrom, (p, v) in tracks.items():
        if chrom not in refs or not len(p):
            continue
        total += len(p)
        per[chrom] = {}
        for shift in counts:
            q = p + shift
            ok = membership(refs[chrom], q) | membership(refs[chrom], q-1)
            n = int(ok.sum())
            counts[shift] += n
            per[chrom][shift] = n / len(p)
    fractions = {s: counts[s]/total if total else 0. for s in counts}
    eligible = [s for s in counts if total and fractions[s] >= min_cpg
                and all(f[s] >= min_cpg for chrom,f in per.items()
                        if len(tracks[chrom][0]) >= 1000)]
    if not eligible:
        return None, fractions, per, "no_reference_valid_offset"
    chosen = max(eligible, key=lambda s: (fractions[s], s == 0, -abs(s)))
    if len(eligible) > 1:
        for alt in eligible:
            if alt == chosen:
                continue
            for chrom,(p,v) in tracks.items():
                if chrom not in refs or not len(p):
                    continue
                q1=p+chosen; q2=p+alt
                c1=membership(refs[chrom],q1); g1=membership(refs[chrom],q1-1)
                c2=membership(refs[chrom],q2); g2=membership(refs[chrom],q2-1)
                if not np.array_equal(c1|g1,c2|g2):
                    return None, fractions, per, "ambiguous_reference_offset"
                valid=c1|g1
                if not np.array_equal(q1[valid]-g1[valid],q2[valid]-g2[valid]):
                    return None, fractions, per, "ambiguous_reference_offset"
        return chosen, fractions, per, "equivalent_dyad_offsets"
    return chosen, fractions, per, "unique_reference_offset"


def normalize_tracks(tracks,refs,min_cpg=.99):
    """No guessed offset: WIG native C or G coordinate maps to reference C of same dyad.
    Reject tracks with substantial non-CpG rows; ignore minority unverified positions.
    """
    result={};details=[];n=valid=0
    for c,(p,v) in tracks.items():
        if c not in refs:continue
        isc=membership(refs[c],p);isg=membership(refs[c],p-1);ok=isc|isg
        n+=len(p);valid+=int(ok.sum());details.append(dict(chrom=c,records=len(p),C_records=int(isc.sum()),G_records=int(isg.sum()),non_CpG=int((~ok).sum()),valid_fraction=float(ok.mean()),offset_minus1_CpG_fraction=float((membership(refs[c],p-1)|membership(refs[c],p-2)).mean()),offset_plus1_CpG_fraction=float((membership(refs[c],p+1)|membership(refs[c],p)).mean())))
        if not ok.any():continue
        x=p[ok]-isg[ok].astype(np.int64); y=v[ok].astype(np.float64)
        # A CpG C and G can be observed separately. Equal-weight mean over observed entries;
        # no imputation, no coverage weighting, no inferred molecular fraction.
        order=np.argsort(x,kind='stable');x=x[order];y=y[order];u,f,cnt=np.unique(x,return_index=True,return_counts=True)
        result[c]=(u,(np.add.reduceat(y,f)/cnt).astype(np.float32))
        details[-1].update(dyads=len(u),two_or_more_records=int((cnt>=2).sum()))
    accepted=bool(n and valid/n>=min_cpg and all(r['valid_fraction']>=min_cpg for r in details if r['records']>=1000))
    return result,details,accepted


def lookup_pair(sites,tracks):
    c=sites.chrom.map(canon_chrom).to_numpy();p=sites.pos_based.to_numpy(np.int64);a=np.full(len(p),np.nan,np.float32);b=a.copy()
    for chrom in np.unique(c):
        if chrom not in tracks:continue
        i=np.flatnonzero(c==chrom);a[i]=_lookup(tracks[chrom],p[i]);b[i]=_lookup(tracks[chrom],p[i]+1)
    return a,b


def rules(c,g):
    a=np.isfinite(c);b=np.isfinite(g);both=a&b;any_=a|b; x=np.where(a,c,0);y=np.where(b,g,0)
    yield 'C',c;yield 'G',g
    yield 'mean_observed',np.divide(x+y,a.astype(int)+b.astype(int),out=np.full(len(c),np.nan),where=any_)
    yield 'mean_both_only',np.where(both,(x+y)/2,np.nan)
    yield 'max_observed',np.fmax(c,g);yield 'min_observed',np.fmin(c,g)
    yield 'C_then_G',np.where(a,c,g);yield 'G_then_C',np.where(b,g,c)
    yield 'sum_observed',np.where(any_,x+y,np.nan)
    yield 'mean_missing_as_zero',np.where(any_,(x+y)/2,np.nan)
    yield 'C_missing_as_zero',x;yield 'G_missing_as_zero',y
    yield 'both_missing_as_zero_mean',(x+y)/2
    yield 'nonzero_prefer_C',np.where(a&(c!=0),c,np.where(b,g,c))
    yield 'nonzero_prefer_G',np.where(b&(g!=0),g,np.where(a,c,g))


def agreement(ref,pred,idx):
    r=ref[idx];p=pred[idx];obs=np.isfinite(r);hit=obs&np.isfinite(p);z=obs&(r==0);nz=obs&(r>0);close=hit&np.isclose(r,p,rtol=1e-3,atol=.02)
    def rate(x,den):return float(x.sum()/den.sum()) if den.any() else np.nan
    delta=np.abs(r[hit]-p[hit]);rho=spearmanr(r[hit],p[hit]).statistic if hit.sum()>2 and np.ptp(r[hit])>0 and np.ptp(p[hit])>0 else np.nan
    return dict(n_ref=int(obs.sum()),n_match=int(hit.sum()),match_rate=rate(hit,obs),close_all_ref=rate(close,obs),zero_value_match=rate(z&np.isfinite(p)&(p==0),z),nonzero_value_match=rate(close&nz,nz),n_zero=int(z.sum()),n_nonzero=int(nz.sum()),mean_abs_error=float(delta.mean()) if len(delta) else np.nan,median_abs_error=float(np.median(delta)) if len(delta) else np.nan,p95_abs_error=float(np.quantile(delta,.95)) if len(delta) else np.nan,spearman=rho,ref_missing_raw_present=int((~obs&np.isfinite(p)).sum()),ref_present_raw_missing=int((obs&~np.isfinite(p)).sum()))


def passes(q):
    return (q['n_ref']>=100 and q['n_nonzero']>=20 and q['match_rate']>=.99 and q['close_all_ref']>=.98 and q['zero_value_match']>=.98 and q['nonzero_value_match']>=.95 and q['spearman']>=.95 and q['mean_abs_error']<=.25)


def compare(ref,c,g,fit,val,metadata):
    rows=[]; best=None; pred_best=None
    for name,p in rules(c,g):
        for scale in (1.,.01,100.):
            z=p*scale; tr=agreement(ref,z,fit); r=dict(**metadata,rule=name,scale=scale,split='train',**tr);rows.append(r)
            rank=(int(passes(tr)),np.nan_to_num(tr['close_all_ref'],nan=-1),np.nan_to_num(tr['nonzero_value_match'],nan=-1),-np.nan_to_num(tr['mean_abs_error'],nan=1e10))
            if best is None or rank>best[0]:best=(rank,r);pred_best=z.copy()
    selected=best[1];dev=agreement(ref,pred_best,val);rows.append(dict(**metadata,rule=selected['rule'],scale=selected['scale'],split='development_selected_rule',**dev))
    return rows,dict(**metadata,rule=selected['rule'],scale=selected['scale'],train_pass=passes(selected),development_pass=passes(dev),reconciled=passes(selected) and passes(dev),**{f'dev_{k}':v for k,v in dev.items()}),pred_best


def provenance(root,dataset,cell,out):
    base=root/'data/data_out'/f'{dataset}_CPG_{cell}';rows=[]
    for p in sorted(base.glob('*.txt')):
        if any(x in p.name.lower() for x in ('offset','dyad','filter','zero','base_stats')):
            rows.append(f'--- {p.name} ---\n'+p.read_text(encoding='utf8',errors='replace')[:16000])
    for p in [base/'core_intersection_model.csv',base/'5mc/5mc_cpg_island_result.csv',base/'5hmc/5hmc_cpg_island_result.csv']:
        if p.is_file():
            with p.open(encoding='utf8',errors='replace') as f: rows.append(f'--- {p.name} first 5 lines ---\n'+''.join(f.readline() for _ in range(5)))
    (out/f'{cell}_historical_provenance.txt').write_text('\n'.join(rows),encoding='utf8')



def core_check(root,dataset,cell,sites,ids,ref_mc,ref_hm):
    p=root/'data/data_out'/f'{dataset}_CPG_{cell}'/'core_intersection_model.csv'
    if not p.is_file():return dict(cell=cell,status='missing_core_file')
    keys=pd.MultiIndex.from_arrays([sites.chrom.iloc[ids].map(canon_chrom),sites.pos_based.iloc[ids]])
    if not keys.is_unique:raise ValueError('Duplicate candidate keys')
    a=np.full(len(ids),np.nan);b=a.copy();found=np.zeros(len(ids),bool);dups=0
    for z in pd.read_csv(p,usecols=['chrom','pos_c_1based','5mc_signal','5hmc_signal'],dtype={'chrom':str},chunksize=150000):
        zi=keys.get_indexer(pd.MultiIndex.from_arrays([z.chrom.map(canon_chrom),z.pos_c_1based]));ok=zi>=0;ix=zi[ok];dups+=int(found[ix].sum()+len(ix)-len(np.unique(ix)));found[ix]=True;a[ix]=z.loc[ok,'5mc_signal'].to_numpy(float);b[ix]=z.loc[ok,'5hmc_signal'].to_numpy(float)
    ret=dict(cell=cell,status='checked',core_rows_matched=int(found.sum()),duplicate_candidate_rows=dups)
    for mod,x,r in [('5mC',a,ref_mc),('5hmC',b,ref_hm)]:
        ret.update({f'{mod}_{k}':v for k,v in agreement(r[ids],x,np.arange(len(ids))).items()})
    return ret

def run_audit(root,dataset,d,out,fa,explicit=None,radii=(100,500,2000,10000,50000)):
    fit=np.flatnonzero(d.split=='train');val=np.flatnonzero(d.split=='val');ids=np.r_[fit,val];sites=d.sites.reset_index(drop=True); refs=cpg_reference(fa,sites)
    n,k=d.center.shape;names=[f'wig5mc_{r}_{s}' for r in radii for s in ('mean_dyad','std_dyad','zero_fraction_dyad','n_dyads')];arr=np.full((n,k,len(names)),np.nan,np.float32);rawmc=np.full((n,k),np.nan,np.float32);rawhm=rawmc.copy()
    qc=[];coords=[];allrules=[];chosen=[];stats=[];core=[];native_ok={'5mC':True,'5hmC':True}
    for j,cell in enumerate(d.cells):
        provenance(root,dataset,cell,out)
        try:core.append(core_check(root,dataset,cell,sites,ids,d.center[:,j],d.h[:,j]))
        except Exception as e:core.append(dict(cell=cell,status='core_check_error',reason=str(e)))
        pd.DataFrame(core).to_csv(out/'legacy_core_agreement.csv',index=False)
        for mod,ref,raw in [('5mC',d.center[:,j],rawmc),('5hmC',d.h[:,j],rawhm)]:
            meta=dict(dataset=dataset,cell=cell,modality=mod);print('AUDIT',dataset,cell,mod,flush=True)
            try:
                path=discover(root,dataset,cell,mod,explicit)
                # WIG spans > 1 imply interval-level values, not individual cytosines.
                with _open_text(path) as f:
                    for line in f:
                        if line.startswith(('variableStep','fixedStep')):
                            m=re.search(r'\bspan=(\d+)',line)
                            if m and int(m.group(1))!=1:raise ValueError('Non-unit WIG span; site-level interpretation blocked')
                tracks,s=parse_wig(path,refs.keys());s.update(meta);stats.append(s)
                shift, shift_rates, by_chrom, offset_reason=choose_reference_offset(tracks,refs)
                s.update(reference_offset=shift,offset_reason=offset_reason,
                         original_minus1_CpG_fraction=shift_rates[-1],
                         original_native_CpG_fraction=shift_rates[0],
                         original_plus1_CpG_fraction=shift_rates[1])
                print('COORDINATE',dataset,cell,mod,'shift=',shift,
                      'raw rates=',shift_rates,'reason=',offset_reason,flush=True)
                if shift is None:
                    qc.append(dict(**meta,native_accepted=False,reconciled=False,path=str(path),
                                   size=path.stat().st_size,reference_offset=None,reason=offset_reason))
                    native_ok[mod]=False
                    for ch,f in by_chrom.items():
                        coords.append(dict(**meta,chrom=ch,records=len(tracks[ch][0]),
                                           reference_offset=None,offset_reason=offset_reason,
                                           original_minus1_CpG_fraction=f[-1],
                                           original_native_CpG_fraction=f[0],
                                           original_plus1_CpG_fraction=f[1]))
                    for fn,rows in [('native_coordinate_qc.csv',coords),('dyad_rule_trials.csv',allrules),('dyad_selected_rules.csv',chosen),('track_status.csv',qc),('wig_file_qc.csv',stats)]:
                        pd.DataFrame(rows).to_csv(out/fn,index=False)
                    del tracks;gc.collect()
                    continue
                # Correct the positions once, before BOTH legacy lookup and feature construction.
                if shift != 0:
                    for ch,(p,v) in tracks.items():
                        p += shift
                dyads,detail,ok=normalize_tracks(tracks,refs)
                coords.extend(dict(**meta,**r,reference_offset=shift,offset_reason=offset_reason,
                                   original_minus1_CpG_fraction=by_chrom[r['chrom']][-1],
                                   original_native_CpG_fraction=by_chrom[r['chrom']][0],
                                   original_plus1_CpG_fraction=by_chrom[r['chrom']][1]) for r in detail)
                # Conflicting duplicates have already been averaged by legacy parser. Reject any duplicates to avoid silent collapse.
                ok=ok and s['duplicate_records_collapsed']==0 and s['bad_or_skipped_lines']==0 and s['value_min']>=0 and s['value_max']<=100.001 and s['value_max']>1
                c,g=lookup_pair(sites,tracks); rr,sel,best=compare(ref,c,g,fit,val,meta);allrules.extend(rr);chosen.append(sel)
                sample=np.random.default_rng(42).choice(ids,min(len(ids),3000),replace=False)
                pd.DataFrame(dict(chrom=sites.chrom.iloc[sample].to_numpy(),pos_based=sites.pos_based.iloc[sample].to_numpy(),split=d.split[sample],legacy=ref[sample],reference_offset=shift,raw_C=c[sample],raw_G=g[sample],selected_rule_value=best[sample])).to_csv(out/f'{cell}_{mod}_comparison_sample.csv',index=False)
                if ok:
                    chrom=sites.chrom.map(canon_chrom).to_numpy();pos=sites.pos_based.to_numpy(np.int64)
                    for ch in np.unique(chrom):
                        ix=np.flatnonzero(chrom==ch)
                        if ch in dyads:raw[ix,j]=_lookup(dyads[ch],pos[ix])
                    if mod=='5mC':_window_features(sites,dyads,j,k,arr,radii)
                native_ok[mod]&=bool(ok);qc.append(dict(**meta,native_accepted=ok,reconciled=sel['reconciled'],path=str(path),size=path.stat().st_size,reference_offset=shift,offset_reason=offset_reason,reason='reference-corrected CpG verification' if ok else 'native gate failed'))
                del tracks,dyads;gc.collect()
            except Exception as e:
                native_ok[mod]=False;qc.append(dict(**meta,native_accepted=False,reconciled=False,reason=str(e)));print('AUDIT BLOCKED',str(e),flush=True)
            for fn,rows in [('native_coordinate_qc.csv',coords),('dyad_rule_trials.csv',allrules),('dyad_selected_rules.csv',chosen),('track_status.csv',qc),('wig_file_qc.csv',stats)]:pd.DataFrame(rows).to_csv(out/fn,index=False)
    # Do not use historical-rule selection to define raw features. Native dyad rule is fixed independently of 5hmC labels.
    return arr,names,rawmc,rawhm,native_ok,qc
