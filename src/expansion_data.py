"""Reference-validated WIG cache and outcome-blind supplementary CpG sampling."""
import gc, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from dyad_audit import (discover, cpg_reference, membership, choose_reference_offset,
                        normalize_tracks, agreement, passes)
from wig_features import (canon_chrom, parse_wig, _open_text, _lookup, _window_features,
                          load_cpg_islands)
from run_wig_next_round import require, save_json, partition
from bio_features import fasta_features

RADII=(100,500,2000,10000,50000)
REGIONS=('island','shore','shelf','open_sea')
WINDOW_NAMES=[f'wig5mc_{r}_{s}' for r in RADII for s in ('mean_dyad','std_dyad','zero_fraction_dyad','n_dyads')]


def fingerprint(p):
    p=Path(p).resolve(); s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)


def track_cache(root,ds,cell,mod,fa,refs,explicit,cache):
    path=discover(root,ds,cell,mod,explicit)
    folder=cache/f'{cell}_{mod}';folder.mkdir(parents=True,exist_ok=True)
    meta=folder/'manifest.json'
    expected=dict(version=1,wig=fingerprint(path),fasta=fingerprint(fa),chromosomes=sorted(refs),rule='reference_shift_then_mean_observed')
    if meta.is_file():
        try:
            old=json.loads(meta.read_text(encoding='utf8'))
            if old['inputs']==expected and old['accepted'] and all((folder/x[k]).is_file() for x in old['arrays'].values() for k in ('pos','value')):
                print('CACHE HIT',ds,cell,mod,flush=True);return folder,old
        except (KeyError,ValueError,OSError):pass
    # Only a complete, accepted cache may be reused. Old files are not read until manifest is committed.
    if meta.exists():meta.unlink()
    print('CACHE BUILD',ds,cell,mod,flush=True)
    with _open_text(path) as f:
        for line in f:
            if line.lstrip().startswith(('variableStep','fixedStep')):
                m=re.search(r'\bspan=(\d+)',line)
                require(not m or int(m.group(1))==1,f'Non-unit WIG span: {path}')
    tr,stats=parse_wig(path,refs.keys());shift,rates,by,reason=choose_reference_offset(tr,refs)
    require(shift is not None,f'No unambiguous reference offset: {path}; {rates}; {reason}')
    for p,v in tr.values():p+=shift
    dy,details,ok=normalize_tracks(tr,refs)
    require(ok and stats['duplicate_records_collapsed']==0 and stats['bad_or_skipped_lines']==0 and stats['value_min']>=0 and stats['value_max']<=100.001 and stats['value_max']>1,f'Native track gate failed: {path}; {stats}')
    arrays={}
    for i,(c,(p,v)) in enumerate(dy.items()):
        pn=f'{i}_pos.npy';vn=f'{i}_val.npy'
        np.save(folder/pn,p.astype(np.int32),allow_pickle=False);np.save(folder/vn,v.astype(np.float32),allow_pickle=False)
        arrays[c]=dict(pos=pn,value=vn,n=len(p))
    obj=dict(inputs=expected,accepted=True,reference_offset=shift,offset_reason=reason,rates=rates,stats=stats,details=details,arrays=arrays)
    tmp=folder/'manifest.tmp';save_json(tmp,obj);tmp.replace(meta)
    del tr,dy;gc.collect();return folder,obj


def open_track(cache_entry):
    folder,meta=cache_entry
    return {c:(np.load(folder/x['pos'],mmap_mode='r',allow_pickle=False),np.load(folder/x['value'],mmap_mode='r',allow_pickle=False)) for c,x in meta['arrays'].items()}


def region_lookup(islands,c,pos):
    """CpG C coordinate (one-based) versus UCSC zero-based half-open intervals."""
    x=np.asarray(pos,dtype=np.int64)-1; w=islands.get(c)
    if w is None or w.empty:return np.full(len(x),3,np.int8),np.full(len(x),np.nan)
    s=w.start.to_numpy(np.int64);e=np.maximum.accumulate(w.end.to_numpy(np.int64))
    j=np.searchsorted(s,x,side='right')-1; jj=np.maximum(j,0); inside=(j>=0)&(x<e[jj])
    ld=np.where(j>=0,np.maximum(0,x-e[jj]+1),np.inf)
    nr=np.minimum(j+1,len(s)-1);rd=np.where(j+1<len(s),np.maximum(0,s[nr]-x),np.inf)
    dist=np.minimum(ld,rd);dist[inside]=0
    code=np.where(inside,0,np.where(dist<=2000,1,np.where(dist<=4000,2,3))).astype(np.int8)
    return code,dist


def block_map(d):
    """Recover original 10kb grouping convention; never change a known block's split.
    Boundary sites are excluded from novel sampling when the convention is ambiguous.
    """
    ch=d.sites.chrom.map(canon_chrom).to_numpy();p=d.sites.pos_based.to_numpy(np.int64);valid=[]
    for offset in (1,0):
        bins=(p-offset)//10000
        z=pd.DataFrame(dict(chrom=ch,bin=bins,block=d.g,split=d.split)).drop_duplicates()
        if not z.duplicated(['chrom','bin']).any() and not z.duplicated('block').any():
            valid.append((offset,z))
    require(bool(valid),'Original split incompatible with either 10kb block convention')
    if len(valid)==2:
        # If a key has a simple numeric suffix, use it to disambiguate (when it matches all bins).
        matches=[]
        for offset,z in valid:
            suffix=z.block.astype(str).str.extract(r'(?:[|:_])(\d+)$',expand=False)
            if suffix.notna().all() and np.array_equal(suffix.astype(np.int64).to_numpy(),z.bin.to_numpy()):matches.append((offset,z))
        if len(matches)==1:valid=matches
        elif (p%10000==0).any():
            # Some boundary core sites are present and key->bin assignment differs; refuse to guess.
            z1,z2=valid[0][1],valid[1][1]
            m1=dict(zip(z1.block,z1.bin));m2=dict(zip(z2.block,z2.bin))
            require(m1==m2,'Ambiguous original block boundary; inspect original split helper')
    offset,z=valid[0]
    mapping={(r.chrom,int(r.bin)):(str(r.block),str(r.split)) for r in z.itertuples(index=False)}
    return mapping,offset,len(valid)>1


def new_blocks(ch,p,bmap,seed,offset=1):
    bins,inv=np.unique((p.astype(np.int64)-offset)//10000,return_inverse=True)
    labels=np.array([f'NEW|{ch}|{b}' for b in bins],object);sp=partition(labels,seed).astype(object)
    for i,b in enumerate(bins):
        if (ch,int(b)) in bmap:labels[i],sp[i]=bmap[ch,int(b)]
    return labels[inv],sp[inv]


def select_extra(d,refs,counts,islands,a,out):
    """Use only observed 5mC availability, reference region, fixed block split and random priorities."""
    quotas={('island','train'):a.extra_island}
    for region in REGIONS[1:]:quotas[(region,'train')]=int(a.per_region*.6);quotas[(region,'val')]=a.per_region-int(a.per_region*.6)
    if getattr(a,'region_holdout',0):
        for region in REGIONS[1:]:quotas[(region,'reserved')]=a.region_holdout
    holdout_rng=np.random.default_rng(a.seed+93217)
    bmap,offset,ambiguous=block_map(d);save_json(out/'block_convention.json',dict(position_subtracted_before_floor=offset,ambiguous=ambiguous,novel_boundary_sites_excluded=ambiguous));rng=np.random.default_rng(a.seed+3217);chunks={k:[] for k in quotas};audit=[]
    ch=d.sites.chrom.map(canon_chrom).to_numpy();positions=d.sites.pos_based.to_numpy(np.int64)
    for c,p in refs.items():
        if not any(quotas.values()):break
        n=counts[c];old=np.sort(positions[ch==c]);mask=(n>=a.min_mc_types)&~membership(old,p)
        if ambiguous:mask &= p%10000!=0
        ix=np.flatnonzero(mask);pp=p[ix];nn=n[ix];code,dist=region_lookup(islands,c,pp);blocks,split=new_blocks(c,pp,bmap,a.seed,offset)
        for (region,part),cap in quotas.items():
            ids=np.flatnonzero((code==REGIONS.index(region))&(split==part));audit.append(dict(chrom=c,region=region,split=part,eligible_5mc_only=len(ids),quota=cap))
            if not len(ids) or cap<=0:continue
            priority=(holdout_rng if part=='reserved' else rng).random(len(ids));take=np.argpartition(priority,cap-1)[:cap] if len(ids)>cap else np.arange(len(ids));j=ids[take]
            chunks[(region,part)].append(pd.DataFrame(dict(chrom=c,pos_based=pp[j],block=blocks[j],split=split[j],region=region,mc_types=nn[j],priority=priority[take])))
    result=[];summary=[]
    for key,cap in quotas.items():
        if chunks[key]:
            z=pd.concat(chunks[key],ignore_index=True).nsmallest(cap,'priority');result.append(z);n=len(z)
        else:n=0
        summary.append(dict(region=key[0],split=key[1],quota=cap,sampled=n,eligible=sum(x['eligible_5mc_only'] for x in audit if (x['region'],x['split'])==key)))
    pd.DataFrame(audit).to_csv(out/'sampling_by_chrom.csv',index=False);pd.DataFrame(summary).to_csv(out/'sampling_summary.csv',index=False)
    extra=pd.concat(result,ignore_index=True).drop(columns='priority') if result else pd.DataFrame(columns=['chrom','pos_based','block','split','region','mc_types'])
    require(not extra.duplicated(['chrom','pos_based']).any(),'Duplicate novel sites');return extra


def prepare_raw(root,ds,d,fa,island_path,a,out,cache):
    refs=cpg_reference(fa,d.sites);islands=load_cpg_islands(island_path);entries={};counts={c:np.zeros(len(p),np.uint8) for c,p in refs.items()};qcs=[]
    explicit=a.brain_wig_dir if ds=='Brain' else a.pbmc_wig_dir
    for cell in d.cells:
        e=track_cache(root,ds,cell,'5mC',fa,refs,explicit,cache);entries[(cell,'5mC')]=e
        tr=open_track(e)
        for c,(p,v) in tr.items():
            ix=np.searchsorted(refs[c],p);require((ix<len(refs[c])).all() and np.array_equal(refs[c][ix],p),'Corrupted cache positions');counts[c][ix]+=1
        qcs.append(dict(cell=cell,modality='5mC',offset=e[1]['reference_offset'],records=e[1]['stats']['records_after_dedup'],accepted=True));del tr;gc.collect()
    extra=select_extra(d,refs,counts,islands,a,out);extra.to_csv(out/'novel_sites.csv.gz',index=False);del counts;gc.collect()
    core=d.sites[['chrom','pos_based']].reset_index(drop=True).copy();core['chrom']=core.chrom.map(canon_chrom)
    sites=pd.concat([core,extra[['chrom','pos_based']]],ignore_index=True);sites.pos_based=sites.pos_based.astype(np.int64)
    n=len(sites);nc=len(core);k=len(d.cells);mc=np.full((n,k),np.nan,np.float32);hm=mc.copy();arr=np.full((n,k,len(WINDOW_NAMES)),np.nan,np.float32)
    ch=sites.chrom.to_numpy();p=sites.pos_based.to_numpy();split=np.r_[d.split,extra.split.to_numpy(object)];query=np.arange(n) if getattr(a,'score_reserved',False) else np.flatnonzero(split!='reserved');audit=[]
    for j,cell in enumerate(d.cells):
        for mod,target in [('5mC',mc),('5hmC',hm)]:
            if mod=='5hmC':
                e=track_cache(root,ds,cell,mod,fa,refs,explicit,cache);entries[(cell,mod)]=e;qcs.append(dict(cell=cell,modality=mod,offset=e[1]['reference_offset'],records=e[1]['stats']['records_after_dedup'],accepted=True))
            tr=open_track(entries[(cell,mod)])
            for c in np.unique(ch[query]):
                ix=query[ch[query]==c]
                if c in tr:target[ix,j]=_lookup(tr[c],p[ix])
            if mod=='5mC':
                # Includes only input track values; no target conditioning.
                # Reserved rows are not predicted, but their available input features are harmless.
                _window_features(sites,tr,j,k,arr,RADII)
            ref=d.center[:,j] if mod=='5mC' else d.h[:,j]
            for part in (('train','val','reserved') if getattr(a,'score_reserved',False) else ('train','val')):
                ids=np.flatnonzero(d.split==part);r=agreement(ref,target[:nc,j],ids);audit.append(dict(cell=cell,modality=mod,split=part,accepted=passes(r),**r))
            del tr;gc.collect()
        pd.DataFrame(qcs).to_csv(out/'track_qc.csv',index=False);pd.DataFrame(audit).to_csv(out/'core_signal_reconciliation.csv',index=False)
    require(all(x['accepted'] for x in audit),'Historical signal reconciliation failed; inspect core_signal_reconciliation.csv')
    return sites,extra,mc,hm,arr,islands


def common_static(sites,fa,gtf,islands,out):
    """Same sequence, CGI and gene-context features on all old/new sites; no legacy motif dependency."""
    n=len(sites);ch=sites.chrom.map(canon_chrom).to_numpy();p=sites.pos_based.to_numpy(np.int64);names=[];parts=[]
    multi=fasta_features(sites,fa,out);parts.append(multi.to_numpy(np.float32));names+=multi.columns.tolist()
    from itertools import product
    kmers=[''.join(x) for k in (1,2,3) for x in product('ACGT',repeat=k)]
    seq=np.full((n,len(kmers)),np.nan,np.float32);lut=np.full(256,4,np.uint8)
    for i,c in enumerate(b'ACGT'):lut[c]=i
    def proc(c,buf):
        if c not in needed:return
        dna=''.join(buf).upper().encode('ascii');x=lut[np.frombuffer(dna,np.uint8)];ids=np.flatnonzero(ch==c)
        for j in ids:
            start=p[j]-1-100;end=p[j]-1+101
            if start<0 or end>len(x):continue
            w=x[start:end].astype(np.int16);offset=0
            for k in (1,2,3):
                m=len(w)-k+1;val=np.zeros(m,np.int16);ok=np.ones(m,bool)
                for a in range(k):v=w[a:a+m];val=val*4+v;ok&=v<4
                if ok.any():seq[j,offset:offset+4**k]=np.bincount(val[ok],minlength=4**k)/ok.sum()
                offset+=4**k
    needed=set(ch);c=None;buf=[]
    with _open_text(fa) as f:
        for line in f:
            if line.startswith('>'):proc(c,buf);c=canon_chrom(line[1:].split()[0]);buf=[]
            elif c in needed:buf.append(line.strip())
        proc(c,buf)
    parts.append(seq);names+=['kmer_'+s for s in kmers]
    codes=np.empty(n,np.int8);dist=np.full(n,np.nan)
    for c in needed:
        ix=np.flatnonzero(ch==c);codes[ix],dist[ix]=region_lookup(islands,c,p[ix])
    parts.append(np.column_stack([np.log1p(dist),np.eye(4,dtype=np.float32)[codes]]).astype(np.float32));names+=['log_cgi_distance']+['common_cgi_'+r for r in REGIONS]
    # Read actual gene and exon intervals; feature extraction never uses modification labels.
    genes={};exons={}
    with _open_text(gtf) as f:
        for line in f:
            if line.startswith('#'):continue
            z=line.rstrip('\n').split('\t')
            if len(z)!=9 or z[2] not in ('gene','exon'):continue
            c=canon_chrom(z[0]);
            if c not in needed:continue
            lo,hi=int(z[3]),int(z[4]);
            if z[2]=='gene':genes.setdefault(c,[]).append((lo,hi,lo if z[6]=='+' else hi,1 if z[6]=='+' else -1))
            else:exons.setdefault(c,[]).append((lo,hi))
    gfeat=np.full((n,6),np.nan,np.float32)
    def inside(x,iv):
        if not len(iv):return np.zeros(len(x),bool)
        a=np.asarray(sorted(iv));j=np.searchsorted(a[:,0],x,'right')-1;return (j>=0)&(x<=np.maximum.accumulate(a[:,1])[np.maximum(j,0)])
    for c in needed:
        if c not in genes:continue
        ix=np.flatnonzero(ch==c);x=p[ix];g=np.array(sorted(genes[c],key=lambda z:z[2]));t=g[:,2];j=np.searchsorted(t,x);l=np.maximum(j-1,0);r=np.minimum(j,len(t)-1);j=np.where(abs(x-t[l])<=abs(x-t[r]),l,r);signed=(x-t[j])*g[j,3];body=inside(x,[(a,b) for a,b,_,_ in genes[c]]);exon=inside(x,exons.get(c,[]));prom=(signed>=-500)&(signed<=0)
        gfeat[ix]=np.column_stack([np.log1p(abs(signed)),np.sign(signed),prom,body,exon,np.log1p(g[j,1]-g[j,0]+1)])
    parts.append(gfeat);names+=['log_tss_dist','tss_direction','nearest_tss_upstream500','gene_body','exon','log_nearest_gene_length']
    sx=np.concatenate(parts,axis=1).astype(np.float32,copy=False);pd.DataFrame({'feature':names,'finite':np.isfinite(sx).sum(0)}).to_csv(out/'common_static_qc.csv',index=False)
    return sx,names,np.array(REGIONS,dtype=object)[codes],multi
