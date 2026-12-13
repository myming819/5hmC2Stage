"""Label-free feature augmentation and descriptive genomic annotation."""
from pathlib import Path
import gzip, re
import numpy as np
import pandas as pd

def canon(x): return re.sub(r'^chr','',str(x),flags=re.I)
def op(p): return gzip.open(p,'rt') if str(p).endswith('.gz') else open(p,encoding='utf8')
def find_asset(root, explicit, kind, dataset):
    if explicit:
        p=Path(explicit); p=p if p.is_absolute() else root/p
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    terms=('mm10','grcm38','vm25','mouse') if dataset=='Brain' else ('hg38','grch38','v49','human')
    ends=('.gtf','.gtf.gz') if kind=='gtf' else ('.fa','.fasta','.fna','.fa.gz','.fasta.gz','.fna.gz')
    hits=[p for p in (root/'data').rglob('*') if p.is_file() and p.name.lower().endswith(ends) and any(t in p.name.lower() for t in terms) and not any(t in p.name.lower() for t in ('promoter','cdna','transcript','protein','cds','chromosome'))]
    if len(hits)==1:return hits[0]
    print(f'{dataset} {kind}: optional asset not uniquely located: {hits[:8]}',flush=True)
    return None

def neighbor(sites, center):
    """Only observed 5mC in the existing paired reference pool; excludes target itself."""
    n,k=center.shape; parts=[]; names=[]
    chrom=sites.chrom.astype(str).to_numpy(); pos=sites.pos_based.to_numpy(int)
    for rad in (500,2000,10000):
        out=np.full((n,k,3),np.nan,np.float32)
        for c in np.unique(chrom):
            ids=np.flatnonzero(chrom==c); ids=ids[np.argsort(pos[ids])]; p=pos[ids]; v=center[ids].astype(float)
            ok=np.isfinite(v); vv=np.where(ok,v,0)
            lo=np.searchsorted(p,p-rad,'left'); hi=np.searchsorted(p,p+rad,'right')
            def sums(a):
                z=np.vstack([np.zeros((1,k)),np.cumsum(a,axis=0)]);return z[hi]-z[lo]-a
            count=sums(ok.astype(float)); s=sums(vv); ss=sums(vv*vv)
            mean=np.divide(s,count,out=np.full_like(s,np.nan),where=count>0)
            var=np.divide(ss,count,out=np.full_like(ss,np.nan),where=count>0)-mean**2
            out[ids]=np.stack([mean,np.sqrt(np.maximum(var,0)),count],axis=2)
        parts.append(out); names.extend([f'near_{rad}_{x}' for x in ('mean','std','count')])
    return np.concatenate(parts,axis=2),names

def fasta_features(sites,path,out):
    n=len(sites); names=[f'seq_{r}_{v}' for r in (500,1000) for v in ('GC','CpG_density','CpG_OE')]; a=np.full((n,len(names)),np.nan,np.float32)
    chrom=np.array([canon(c) for c in sites.chrom]); pos=sites.pos_based.to_numpy(int)-1; needed=set(chrom); seen=set(); qc=[]
    def process(c,buf):
        if c not in needed:return
        if c in seen:raise ValueError(f'Duplicate reference contig {c}')
        seen.add(c); dna=''.join(buf).upper(); ids=np.flatnonzero(chrom==c); bad=0; valid=0
        for i in ids:
            p=pos[i]
            if p<0 or dna[p:p+2]!='CG':bad+=1;continue
            valid+=1
            for j,r in enumerate((500,1000)):
                z=dna[max(0,p-r):p+r+1]; A=z.count('A'); C=z.count('C'); G=z.count('G'); T=z.count('T'); N=A+C+G+T; cg=z.count('CG')
                if N>0:a[i,j*3:j*3+3]=[(C+G)/N,cg/max(1,N-1),cg*N/(C*G) if C*G else np.nan]
        qc.append(dict(chrom=c,sites=len(ids),valid_CpG=valid,mismatch=bad));print('FASTA',c,valid,bad,flush=True)
    c=None;buf=[]
    with op(path) as f:
        for line in f:
            if line.startswith('>'):
                process(c,buf);c=canon(line[1:].split()[0]);buf=[]
            elif c in needed:buf.append(line.strip())
    process(c,buf)
    pd.DataFrame(qc).to_csv(out/'fasta_qc.csv',index=False)
    if seen!=needed or sum(q['mismatch'] for q in qc):raise ValueError('FASTA coordinate mismatch; inspect fasta_qc.csv and supply correct build. No silent coordinate shift.')
    return pd.DataFrame(a,columns=names)

def genomic(sites,path,center):
    # Gene records define body/TSS; exon records define exon membership, no transcript-level duplication in output.
    genes={}; exons={}
    with op(path) as f:
        for line in f:
            if line.startswith('#'):continue
            z=line.rstrip('\n').split('\t')
            if len(z)!=9 or z[2] not in ('gene','exon'):continue
            c=canon(z[0]); lo=int(z[3]);hi=int(z[4]);
            if z[2]=='exon':exons.setdefault(c,[]).append((lo,hi));continue
            m=re.search(r'gene_id "([^\"]+)"',z[8]);g=re.search(r'gene_name "([^\"]+)"',z[8]);
            if m:genes.setdefault(c,[]).append((lo,hi,lo if z[6]=='+' else hi,m.group(1).split('.')[0],g.group(1) if g else m.group(1)))
    n=len(sites);ann=pd.DataFrame({'gene_id':np.full(n,'',object),'gene_name':np.full(n,'',object),'region':np.full(n,'unannotated',object),'nearest_dist':np.full(n,np.nan),'inside_assigned_gene':np.zeros(n,bool)})
    chrom=np.array([canon(x) for x in sites.chrom]); pos=sites.pos_based.to_numpy(int)
    def inside(p,interval):
        if not interval:return np.zeros(len(p),bool)
        v=np.asarray(sorted(interval)); j=np.searchsorted(v[:,0],p,'right')-1;return (j>=0)&(np.maximum.accumulate(v[:,1])[np.maximum(j,0)]>=p)
    for c in np.unique(chrom):
        if c not in genes:continue
        ix=np.flatnonzero(chrom==c);p=pos[ix]; gs=sorted(genes[c],key=lambda x:x[2]); t=np.array([g[2] for g in gs]);j=np.searchsorted(t,p);l=np.maximum(j-1,0);r=np.minimum(j,len(t)-1);j=np.where(abs(p-t[l])<=abs(p-t[r]),l,r);dist=abs(p-t[j]);
        gene=np.asarray(gs,object)[j]; body=inside(p,[(g[0],g[1]) for g in gs]); exon=inside(p,exons.get(c,[]));region=np.where(dist<=500,'promoter_500bp',np.where(exon,'exon',np.where(body,'intron_or_gene_body','intergenic')))
        ann.loc[ix,['gene_id','gene_name']]=gene[:,3:5];ann.loc[ix,'nearest_dist']=dist;ann.loc[ix,'region']=region;ann.loc[ix,'inside_assigned_gene']=(p>=gene[:,0].astype(int))&(p<=gene[:,1].astype(int))
    # Pool-based gene-neighbour 5mC, excluding target site; nearest gene assignment, not measured full gene-body methylation.
    gb=np.full((*center.shape,2),np.nan,np.float32)
    for _, idx in ann[ann.gene_id.ne('') & ann.inside_assigned_gene & ann.region.isin(['exon','intron_or_gene_body'])].groupby('gene_id').groups.items():
        ix=np.asarray(idx);v=center[ix].astype(float);ok=np.isfinite(v);nvalid=ok.sum(0)-ok;s=np.nansum(v,axis=0)-np.where(ok,v,0);gb[ix,:,0]=np.divide(s,nvalid,out=np.full_like(s,np.nan),where=nvalid>0);gb[ix,:,1]=nvalid
    sx=pd.get_dummies(ann.region,prefix='region',dtype='float32');sx['gtf_nearest_dist']=ann.nearest_dist.astype('float32')
    return ann,sx,gb,['gene_pool_mc_mean','gene_pool_mc_count']

def export_motif_fasta(sites,sx,names,targets,path,out,seed):
    """Balanced positive/negative sequences matched by GC/CpG-density bins and chromosome.
    Dev-only descriptive analysis, no use of these labels for training. Can be fed to MEME.
    """
    ix,y=targets
    if 'BIO_GC' not in names or 'BIO_CpG_density' not in names:return
    g=sx[ix,names.index('BIO_GC')];c=sx[ix,names.index('BIO_CpG_density')];valid=np.isfinite(g)&np.isfinite(c)
    if not valid.any():return
    z=pd.DataFrame({'sid':ix[valid],'label':y[valid],'chrom':sites.chrom.to_numpy()[ix[valid]],'gc':g[valid],'density':c[valid]})
    z['g_bin']=pd.qcut(z.gc,5,duplicates='drop').astype(str);z['c_bin']=pd.qcut(z.density,5,duplicates='drop').astype(str)
    rng=np.random.default_rng(seed);pairs=[]
    for _,w in z.groupby(['chrom','g_bin','c_bin']):
        pos=w.loc[w.label==1,'sid'].to_numpy();neg=w.loc[w.label==0,'sid'].to_numpy();n=min(len(pos),len(neg));
        if n:pairs.extend(zip(rng.choice(pos,n,replace=False),rng.choice(neg,n,replace=False)))
    if not pairs:return
    pairs=np.asarray(pairs);pairs=pairs[rng.choice(len(pairs),min(1000,len(pairs)),replace=False)];mapping={int(s):j for j,pp in enumerate(pairs) for s in pp};seq={};chrom=np.array([canon(c) for c in sites.chrom]);p=sites.pos_based.to_numpy(int)-1;ids=pairs.ravel();needed=set(chrom[ids]);c=None;buf=[]
    def process(c,buf):
        if c not in needed:return
        dna=''.join(buf).upper()
        for i in ids[chrom[ids]==c]:
            v=dna[max(0,p[i]-100):p[i]+101]
            if len(v)==201 and set(v)<=set('ACGT') and v[100:102]=='CG':seq[int(i)]=v
    with op(path) as f:
        for line in f:
            if line.startswith('>'):process(c,buf);c=canon(line[1:].split()[0]);buf=[]
            elif c in needed:buf.append(line.strip())
    process(c,buf);rows=[]
    with (out/'motif_positive.fa').open('w') as pos,(out/'motif_negative_matched.fa').open('w') as neg:
        for j,(a,b) in enumerate(pairs):
            if a not in seq or b not in seq:continue
            pos.write(f'>pair{j}_pos_{chrom[a]}_{p[a]+1}\n{seq[a]}\n');neg.write(f'>pair{j}_neg_{chrom[b]}_{p[b]+1}\n{seq[b]}\n');rows.append(dict(pair=j,positive_sid=a,negative_sid=b,positive_gc=sx[a,names.index('BIO_GC')],negative_gc=sx[b,names.index('BIO_GC')],positive_density=sx[a,names.index('BIO_CpG_density')],negative_density=sx[b,names.index('BIO_CpG_density')]))
    pd.DataFrame(rows).to_csv(out/'motif_matched_pairs.csv',index=False)
