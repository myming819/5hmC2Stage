"""Repair PBMC annotations on the original hmc5 cohort and start the existing batch."""
import argparse
from datetime import datetime
import gzip
import json
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Dict
import zipfile

import numpy as np
import pandas as pd
import recover_pbmc_and_run as rec

K = rec.K
CELLS = rec.CELL_TYPES
check = rec.check

NUCLEOTIDES_DNA = ["A", "C", "G", "T"]
NUC2IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
N = -1


# ------------------ FASTA parsing ------------------
def get_flanking_seq(chr_seq_dict: Dict[str, str], chrom: str, pos_1based: int, window_radius: int) -> str:
    """
    Extract window centered at pos_1based (1-based), length = 2r+1.
    Pads with 'N' if out of boundary or chrom missing.
    """
    r = int(window_radius)
    L = 2 * r + 1
    if chrom not in chr_seq_dict:
        return "N" * L

    seq = chr_seq_dict[chrom]
    n = len(seq)
    center0 = int(pos_1based) - 1  # 0-based center index
    left0 = center0 - r
    right0 = center0 + r

    # if fully in range
    if left0 >= 0 and right0 < n:
        return seq[left0:right0 + 1]

    # boundary padding
    out = []
    for i in range(left0, right0 + 1):
        if 0 <= i < n:
            out.append(seq[i])
        else:
            out.append("N")
    return "".join(out)


# ------------------ Sequence encoding ------------------
def seq_to_numeric(seq: str) -> np.ndarray:
    """
    Encode A,C,G,T -> 0,1,2,3; others -> -1
    """
    seq = (seq or "").upper()
    arr = np.empty(len(seq), dtype=np.int8)
    for i, ch in enumerate(seq):
        arr[i] = NUC2IDX.get(ch, N)
    return arr


# ------------------ Feature blocks ------------------
def bio_feature_names():
    return [
        "BIO_valid_len",
        "BIO_pA", "BIO_pC", "BIO_pG", "BIO_pT",
        "BIO_GC", "BIO_AT",
        "BIO_GC_skew", "BIO_AT_skew",
        "BIO_CpG_count", "BIO_CHG_count", "BIO_CHH_count",
        "BIO_CpG_density", "BIO_CHG_density", "BIO_CHH_density",
        "BIO_CpG_OE",
        "BIO_CpG_gap_mean", "BIO_CpG_gap_std",
    ]


def extract_bio_features(seq_num: np.ndarray) -> np.ndarray:
    """
    Compute composition & CpG/CHG/CHH summary on the whole window.
    """
    n = len(seq_num)
    valid = (seq_num >= 0)
    valid_len = int(valid.sum())
    if valid_len == 0:
        return np.zeros(len(bio_feature_names()), dtype=np.float32)

    counts = np.bincount(seq_num[valid], minlength=4).astype(np.float32)
    pA, pC, pG, pT = counts / float(valid_len)
    gc = float(pG + pC)
    at = float(pA + pT)
    gc_skew = float((pG - pC) / (pG + pC + 1e-8))
    at_skew = float((pA - pT) / (pA + pT + 1e-8))

    # dinucleotide/trinucleotide patterns around C
    # CpG: C followed by G
    # CHG: C (not G) ? actually "H" = not G; CHG means C, not G, then G
    # CHH: C, not G, then not G
    cpg = 0
    chg = 0
    chh = 0
    c_positions = np.where(seq_num[:-1] == 1)[0]  # positions of 'C' except last base
    for i in c_positions:
        if i + 1 < n and seq_num[i + 1] == 2:  # G
            cpg += 1
        if i + 2 < n:
            b2 = seq_num[i + 1]
            b3 = seq_num[i + 2]
            if b2 >= 0 and b3 >= 0:
                if b2 != 2 and b3 == 2:
                    chg += 1
                if b2 != 2 and b3 != 2:
                    chh += 1

    # densities per valid length
    cpg_density = float(cpg / (valid_len + 1e-8))
    chg_density = float(chg / (valid_len + 1e-8))
    chh_density = float(chh / (valid_len + 1e-8))

    # CpG observed/expected
    pC = float(pC)
    pG = float(pG)
    cpg_oe = float((cpg_density + 1e-8) / (pC * pG + 1e-8))

    # CpG gaps: distances between CpG starts (approx)
    cpg_starts = []
    for i in range(n - 1):
        if seq_num[i] == 1 and seq_num[i + 1] == 2:
            cpg_starts.append(i)
    if len(cpg_starts) >= 2:
        gaps = np.diff(np.array(cpg_starts, dtype=np.int32)).astype(np.float32)
        gap_mean = float(gaps.mean())
        gap_std = float(gaps.std())
    else:
        gap_mean, gap_std = 0.0, 0.0

    feats = np.array([
        float(valid_len),
        float(pA), float(pC), float(pG), float(pT),
        float(gc), float(at),
        float(gc_skew), float(at_skew),
        float(cpg), float(chg), float(chh),
        float(cpg_density), float(chg_density), float(chh_density),
        float(cpg_oe),
        float(gap_mean), float(gap_std)
    ], dtype=np.float32)
    return feats


def pos_feature_names(radius: int):
    names = []
    r = int(radius)
    # positions: -r..-1, +1..+r (exclude center to avoid trivial CpG 'C' itself)
    for off in list(range(-r, 0)) + list(range(1, r + 1)):
        for b in NUCLEOTIDES_DNA:
            names.append(f"POS_off{off}_{b}")
    return names


def extract_positional_onehot(seq_num: np.ndarray, radius: int) -> np.ndarray:
    """
    One-hot around the center (exclude center), shape = (2r*4)
    """
    r = int(radius)
    n = len(seq_num)
    center = n // 2
    vec = np.zeros((2 * r) * 4, dtype=np.float32)
    idx = 0
    for off in list(range(-r, 0)) + list(range(1, r + 1)):
        pos = center + off
        b = int(seq_num[pos]) if 0 <= pos < n else N
        for k in range(4):
            vec[idx + k] = 1.0 if b == k else 0.0
        idx += 4
    return vec


MER2_NAMES = [a + b for a in NUCLEOTIDES_DNA for b in NUCLEOTIDES_DNA]
MER2_MAP = {k: i for i, k in enumerate(MER2_NAMES)}
MER3_NAMES = [a + b + c for a in NUCLEOTIDES_DNA for b in NUCLEOTIDES_DNA for c in NUCLEOTIDES_DNA]
MER3_MAP = {k: i for i, k in enumerate(MER3_NAMES)}


def kmer2_feature_names():
    return [f"kmer2_{d}" for d in MER2_NAMES]


def kmer3_feature_names(prefix: str):
    return [f"{prefix}_{k}" for k in MER3_NAMES]


def extract_kmer2_freq(seq_num: np.ndarray) -> np.ndarray:
    counts = np.zeros(len(MER2_NAMES), dtype=np.float32)
    total = 0.0
    for i in range(len(seq_num) - 1):
        b1, b2 = int(seq_num[i]), int(seq_num[i + 1])
        if b1 < 0 or b2 < 0:
            continue
        key = NUCLEOTIDES_DNA[b1] + NUCLEOTIDES_DNA[b2]
        counts[MER2_MAP[key]] += 1.0
        total += 1.0
    if total > 0:
        counts /= total
    return counts


def extract_kmer3_freq(seq_num: np.ndarray, start: int = None, end: int = None) -> np.ndarray:
    """
    3-mer frequency in [start,end) over positions (start..end-3).
    If start/end not given, use whole sequence.
    """
    if start is None:
        start = 0
    if end is None:
        end = len(seq_num)
    start = max(0, int(start))
    end = min(len(seq_num), int(end))

    counts = np.zeros(len(MER3_NAMES), dtype=np.float32)
    total = 0.0
    for i in range(start, end - 2):
        b1, b2, b3 = int(seq_num[i]), int(seq_num[i + 1]), int(seq_num[i + 2])
        if b1 < 0 or b2 < 0 or b3 < 0:
            continue
        key = NUCLEOTIDES_DNA[b1] + NUCLEOTIDES_DNA[b2] + NUCLEOTIDES_DNA[b3]
        counts[MER3_MAP[key]] += 1.0
        total += 1.0
    if total > 0:
        counts /= total
    return counts



def load_promoter_bed(promoter_bed_path: str) -> pd.DataFrame:
    """
    promoter BED: chrom  start  end  gene_id  gene_name  strand
    start/end: 0-based half-open
    TSS 1-based:
      +: tss = start + 500 (because your bed is TSS±500bp and end==tss0)
      -: tss = end   - 500
    If the BED is generated by your A1_GTF_to_TSS.py / A1_extract_promoters_fasta.py chain,
    this convention matches.
    """
    df = pd.read_csv(
        promoter_bed_path,
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "gene_id", "gene_name", "strand"],
        low_memory=False
    )
    df["chrom"] = df["chrom"].astype(str).str.strip()
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["chrom", "start", "end", "gene_id", "gene_name"]).copy()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    strand = df["strand"].astype(str).str.strip()

    # Compute a strand-aware representative TSS position (1-based)
    # If bed is exactly PROM_LEN upstream/downstream, then:
    #   + strand: tss0 = end, so tss_1based = end + 1
    #   - strand: tss0 = start, so tss_1based = start + 1
    # This is robust for your bed generation.
    tss_1based = np.where(strand == "-", df["start"].to_numpy() + 1, df["end"].to_numpy() + 1)
    df["tss_1based"] = tss_1based.astype(np.int64)
    return df


def build_tss_index(tss_df: pd.DataFrame) -> dict:
    """
    Build dict: chrom -> {pos: sorted positions, gene_id, gene_name}
    """
    chrom_to_tss = {}
    for chrom, subdf in tss_df.groupby("chrom", sort=False):
        sub = subdf.sort_values("tss_1based").reset_index(drop=True)
        chrom_to_tss[chrom] = {
            "pos": sub["tss_1based"].to_numpy(dtype=np.int64),
            "gene_id": sub["gene_id"].astype(str).to_numpy(dtype=object),
            "gene_name": sub["gene_name"].astype(str).to_numpy(dtype=object),
        }
    return chrom_to_tss


def assign_cpg_to_gene(cpg_sites: pd.DataFrame, chrom_to_tss: dict,
                       chrom_col: str, pos_col: str, max_distance: int = None) -> pd.DataFrame:
    """
    Input is UNIQUE site table (chrom,pos), output adds gene_id/gene_name/dist_to_TSS.
    """
    gene_ids, gene_names, dists = [], [], []

    chrom_vals = cpg_sites[chrom_col].astype(str).to_numpy()
    pos_vals = cpg_sites[pos_col].astype(int).to_numpy()

    total_sites = len(chrom_vals)
    for idx, (chrom, pos) in enumerate(zip(chrom_vals, pos_vals)):
        if idx % 100000 == 0 and idx > 0:
            print(f"  Annotated {idx:,}/{total_sites:,} sites", flush=True)

        if chrom not in chrom_to_tss:
            gene_ids.append(np.nan)
            gene_names.append(np.nan)
            dists.append(np.nan)
            continue

        tss_info = chrom_to_tss[chrom]
        tss_pos = tss_info["pos"]

        # nearest neighbor by binary search
        j = np.searchsorted(tss_pos, pos)
        candidates = []
        if j > 0:
            candidates.append(j - 1)
        if j < len(tss_pos):
            candidates.append(j)

        best_i, best_dist = None, None
        for k in candidates:
            dist = abs(int(tss_pos[k]) - pos)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_i = k

        if best_i is None:
            gene_ids.append(np.nan)
            gene_names.append(np.nan)
            dists.append(np.nan)
        elif (max_distance is not None) and (best_dist > max_distance):
            gene_ids.append(np.nan)
            gene_names.append(np.nan)
            dists.append(best_dist)
        else:
            gene_ids.append(tss_info["gene_id"][best_i])
            gene_names.append(tss_info["gene_name"][best_i])
            dists.append(best_dist)

    out = cpg_sites.copy()
    out["gene_id"] = gene_ids
    out["gene_name"] = gene_names
    out["dist_to_TSS"] = dists
    return out




def key_chrom(name):
    s=str(name).strip()
    return s[3:] if s.lower().startswith('chr') else s


def overlap_table(path,sites,cols):
    isgene='gene_id' in cols
    nums=[c for c in cols if c!='gene_id']
    xx=np.full((len(sites),len(nums)),np.nan,np.float32)
    gg=np.full(len(sites),'',object) if isgene else None
    seen=np.zeros(len(sites),bool)
    for chunk in pd.read_csv(path,usecols=K+cols,dtype={'chrom':str},chunksize=8192):
        ids=sites.get_indexer(rec.index(chunk))
        chunk=chunk.loc[ids>=0,cols].copy()
        chunk['sid']=ids[ids>=0]
        if isgene:
            chunk['gene_id']=chunk.gene_id.fillna('').astype(str).str.strip().str.split('.',n=1,regex=False).str[0]
        chunk=chunk.drop_duplicates()
        ids=chunk.sid.to_numpy(int)
        check(len(np.unique(ids))==len(ids),f'Conflicting rows for one site: {path}')
        old=seen[ids]
        vals=chunk[nums].to_numpy(np.float32)
        check(np.allclose(xx[ids[old]],vals[old],equal_nan=True),f'Conflicting repeated features: {path}')
        xx[ids]=vals
        if isgene:
            names=chunk.gene_id.to_numpy()
            check(np.array_equal(gg[ids[old]],names[old]),f'Conflicting repeated genes: {path}')
            gg[ids]=names
        seen[ids]=True
    d=pd.DataFrame(xx,columns=nums)
    if isgene:
        d['gene_id']=gg
    return d,seen


def same_rows(a,b,cols):
    out=np.ones(len(a),bool)
    for c in cols:
        if c=='gene_id':
            out &= a[c].fillna('').to_numpy()==b[c].fillna('').to_numpy()
        else:
            out &= np.isclose(a[c].to_numpy(float),b[c].to_numpy(float),equal_nan=True,rtol=1e-5,atol=1e-6)
    return out


def archived(paths,sites,cols,audit,tag):
    data,seen=overlap_table(paths[0],sites,cols)
    audit.append(dict(task=tag,source=str(paths[0]),covered=int(seen.sum()),added=int(seen.sum())))
    for p in paths[1:]:
        if seen.all() or not p.is_file():
            continue
        if not set(cols)<=set(pd.read_csv(p,nrows=0).columns):
            continue
        # Skip identical subsets before reading hundreds of feature columns again.
        extra=False
        for c in pd.read_csv(p,usecols=K,dtype={'chrom':str},chunksize=64000):
            ids=sites.get_indexer(rec.index(c))
            if (~seen[ids[ids>=0]]).any():
                extra=True
                break
        if not extra:
            continue
        other,found=overlap_table(p,sites,cols)
        use=found & ~seen
        overlap=found & seen
        agreement=same_rows(data.loc[overlap],other.loc[overlap],cols)
        accept=overlap.any() and agreement.all()
        audit.append(dict(task=tag,source=str(p),covered=int(found.sum()),overlap=int(overlap.sum()),
                          disagreements=int((~agreement).sum()),added=int(use.sum()) if accept else 0))
        if accept:
            for c in cols:
                data.loc[use,c]=other.loc[use,c].to_numpy()
            seen |= use
    return data,seen


def asset(root,override,defaults,kind,log):
    if override:
        p=Path(override).resolve()
        check(p.is_file(),f'Missing --{kind}: {p}')
        return p
    for name in defaults:
        for folder in [root/'data',root]:
            for suffix in ['', '.gz']:
                p=folder/(name+suffix)
                if p.is_file():
                    return p
    data=root/'data'
    endings=('.bed','.bed.gz') if kind=='bed' else ('.fa','.fa.gz','.fna','.fna.gz','.fasta','.fasta.gz')
    hits=[p for p in data.rglob('*') if p.name.lower().endswith(endings) and p.is_file()
          and any(s in str(p.relative_to(data)).lower() for s in ['hg38','grch38','human','pbmc'])
          and (('promot' in p.name.lower()) if kind=='bed' else ('promot' not in p.name.lower() and 'cdna' not in p.name.lower() and 'transcript' not in p.name.lower()))]
    log[kind+'_candidates']=[str(p) for p in hits]
    check(len(hits)==1,f'Need matching human reference --{kind}. Candidates: {hits}. Expected: {defaults}')
    return hits[0]


def genes(root,sites,base,feat,seqout,mi,a,audit,log):
    cols=['dist_to_TSS','gene_id']
    files=[base/'ALL_cells_union_CpG_long_table_with_gene.csv',seqout/'cpg_cell_with_gene_id.csv',
           seqout/'cpg_with_gene_and_promoter_5mC.csv',mi/'stage1_site_static_union.csv',mi/'stage1_site_multimodal_union.csv']
    old,seen=archived(files,sites,cols,audit,'gene')
    print(f'Gene annotation: {seen.sum():,} archived / {len(sites):,} reference sites.',flush=True)
    if seen.all():
        return old
    p=asset(root,a.bed,['human_hg38_promoter_500bp.bed'],'bed',log)
    log['bed']=str(p)
    bed=load_promoter_bed(p)
    bed['chrom']=bed.chrom.map(key_chrom)
    computed=assign_cpg_to_gene(sites.to_frame(index=False),build_tss_index(bed),'chrom','pos_based')
    computed['gene_id']=computed.gene_id.fillna('').astype(str).str.strip().str.split('.',n=1,regex=False).str[0]
    missing_chr=set(sites[~seen].get_level_values(0))-set(bed.chrom)
    # A missing contig is an unverified reference rather than an inferred nearest gene.
    check(not missing_chr,f'No promoter BED contig for new sites: {sorted(missing_chr)}')
    ok=same_rows(old.loc[seen],computed.loc[seen],cols)
    audit.append(dict(task='gene_BED_check',source=str(p),overlap=int(seen.sum()),disagreements=int((~ok).sum()),added=int((~seen).sum()) if ok.all() else 0))
    if not ok.all():
        bad=np.flatnonzero(seen)[~ok][:100]
        e=sites.to_frame(index=False).iloc[bad].copy()
        for c in cols:
            e['archived_'+c]=old.iloc[bad][c].to_numpy()
            e['rebuilt_'+c]=computed.iloc[bad][c].to_numpy()
        e.to_csv(Path(log['output'])/'gene_disagreement_examples.csv',index=False)
        raise ValueError(f'The selected BED and the archived gene/TSS mapping differ at {(~ok).sum()} shared sites. Check the BED release and TSS convention.')
    return computed[cols].copy()


def contigs(path,wanted):
    op=gzip.open if path.name.lower().endswith('.gz') else open
    name=None
    lines=bytearray()
    with op(path,'rb') as f:
        for line in f:
            if line.startswith(b'>'):
                if name in wanted:
                    yield name,lines.decode('ascii').upper()
                name=key_chrom(line[1:].split()[0].decode('ascii'))
                lines=bytearray()
            elif name in wanted:
                lines.extend(line.strip())
        if name in wanted:
            yield name,lines.decode('ascii').upper()


def seq_features(bases,names):
    num=seq_to_numeric(bases)
    values=[extract_bio_features(num),extract_positional_onehot(num,10),extract_kmer3_freq(num)]
    if 'kmer3c_AAA' in names:
        values.append(extract_kmer3_freq(num,90,111))
    if 'kmer2_AA' in names:
        values.append(extract_kmer2_freq(num))
    return np.concatenate(values)


def sequence(root,sites,feat,mi,a,catalog,audit,log):
    p=feat/'seq_features_from_union.csv'
    h=set(pd.read_csv(p,nrows=0).columns)
    names=bio_feature_names()+pos_feature_names(10)+kmer3_feature_names('kmer3')
    if 'kmer3c_AAA' in h:
        names+=kmer3_feature_names('kmer3c')
    if 'kmer2_AA' in h:
        names+=kmer2_feature_names()
    check(set(names)<=h,'Archived PBMC sequence header lacks expected feature columns')
    old,seen=archived([p,mi/'stage1_site_static_union.csv',mi/'stage1_site_multimodal_union.csv'],sites,names,audit,'sequence')
    print(f'Sequence features: {seen.sum():,} archived / {len(sites):,} reference sites.',flush=True)
    if seen.all():
        return old
    fa=asset(root,a.fasta,['hg38.fa','hg38.fasta','GRCh38.primary_assembly.genome.fa','GRCh38.genome.fa'],'fasta',log)
    log['fasta']=str(fa)
    arr=old.to_numpy(dtype=np.float32,copy=True)
    chrom=sites.get_level_values(0).to_numpy()
    pos=sites.get_level_values(1).to_numpy(int)
    needed=set(chrom[~seen])
    done=set()
    rng=np.random.default_rng(42)
    for c,dna in contigs(fa,needed):
        check(c not in done,f'Duplicate FASTA contig: {c}')
        held=np.flatnonzero((chrom==c)&seen)
        if len(held)>64:
            held=np.sort(rng.choice(held,64,replace=False))
        added=np.flatnonzero((chrom==c)&~seen)
        for i in np.r_[held,added]:
            check(0<pos[i]<len(dna),f'Out-of-range coordinate {c}:{pos[i]}')
            segment=get_flanking_seq({c:dna},c,pos[i],100)
            check(segment[100:102]=='CG',f'FASTA/coordinate disagreement: {c}:{pos[i]} does not center on a reference CpG')
            v=seq_features(segment,names)
            if seen[i]:
                check(np.allclose(v,arr[i],rtol=1e-5,atol=1e-6,equal_nan=True),f'FASTA/P2a feature disagreement on archived anchor {c}:{pos[i]}')
            else:
                arr[i]=v
        audit.append(dict(task='sequence_FASTA_check',source=str(fa),contig=c,overlap=len(held),disagreements=0,added=len(added)))
        done.add(c)
        print(f'  {c}: checked {len(held)} archived sequences, added {len(added):,}',flush=True)
    check(done==needed,f'Missing FASTA contigs: {sorted(needed-done)}')
    return pd.DataFrame(arr,columns=names)


def centers(sites,measured,feat,log):
    values=measured.copy()
    p=feat/'dynamic_site_mC_from_union.csv'
    count=0
    seen=np.zeros(values.shape,bool)
    if p.is_file():
        for d in pd.read_csv(p,usecols=K+['cell_type','mC_site_this_cell'],dtype={'chrom':str},chunksize=32000):
            ix=sites.get_indexer(rec.index(d))
            d=d.loc[ix>=0];ix=ix[ix>=0]
            ct=pd.Categorical(d.cell_type.str.strip(),categories=CELLS).codes
            check((ct>=0).all(),'Unknown PBMC cell type in P3a')
            check(not seen[ix,ct].any() and len(np.unique(ix*5+ct))==len(ix),'Duplicate P3a records')
            seen[ix,ct]=True
            x=pd.to_numeric(d.mC_site_this_cell,errors='raise').to_numpy(float)
            known=np.isfinite(x)&(x>=0)
            y=measured[ix,ct]
            both=known & np.isfinite(y)
            check(np.allclose(x[both],y[both],rtol=1e-5,atol=1e-4),'Stored 5mC and P3a values disagree')
            add=known & ~np.isfinite(y)
            values[ix[add],ct[add]]=x[add]
            count+=int(add.sum())
    log.update(paired_mC=int(np.isfinite(measured).sum()),additional_measured_P3a_centers=count,
               unavailable_mC=int((~np.isfinite(values)).sum()),sites_without_mC=int((~np.isfinite(values).any(1)).sum()))
    return values


def write_features(sites,center,stat,prom_values,catalog,out):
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
            stats['mC_site_top2gap']=np.subtract(ordered[:,-1],ordered[:,-2],out=np.full(len(ix),np.nan),where=stats.mC_site_non_nan_count.to_numpy()>=2)
            # Static features are retained for all CpGs, even if no cell has measured 5mC.
            # Missing cells never qualify as clear evaluation records.
            keep=np.isfinite(center[ix])
            keep[~keep.any(axis=1),0]=True
            sid,ct=np.where(keep)
            siteids=ix[sid]
            d=pd.concat([stats.iloc[sid].reset_index(drop=True),prom_values.iloc[siteids].reset_index(drop=True)],axis=1)
            d['cell_type']=np.asarray(CELLS)[ct]
            d['mC_site_this_cell']=d['5mc_signal']=center[siteids,ct]
            d=rec.add_computed(d,{'cell_mc_mean','cell_mc_std','cell_mc_q90'})
            d=rec._add_promoter_relative_features(d)
            d=rec._add_site_relative_features_from_p3a(d)
            d=rec._add_site_promoter_coupling_features(d)
            d=rec._add_stage2_interaction_features(d)
            d=rec.add_computed(d,{'mC_site_missing','mC_promoter_missing'})
            chunk=pd.concat([base.iloc[siteids].reset_index(drop=True),stat.iloc[siteids].reset_index(drop=True),
                             d[['cell_type']+dynamic]],axis=1)
            chunk.to_csv(f,index=False,header=start==0)
    tmp.replace(dest)
    return dest

def prepare(root,batch,out,a,log,audit):
    import run_pbmc_verified
    promoter=run_pbmc_verified.select(root)
    log['promoter']=str(promoter)
    base=root/'data/data_out/PBMC_CPG_ALL_UNION'
    feat=root/'feature_output/PBMC_CPG_ALL_UNION'
    mi=root/'model_input/PBMC_CPG_ALL_UNION'
    seqout=root/'sequence_output/PBMC_CPG_ALL_UNION'
    wide=base/'ALL_cells_union_CpG_4cols_high_conf_hmc5.csv'
    sites,measured=rec.wide_input(wide)
    log['reference_sites']=len(sites)
    catalog=pd.read_csv(batch/'allowed_features.csv')
    ga=genes(root,sites,base,feat,seqout,mi,a,audit,log)
    seq=sequence(root,sites,feat,mi,a,catalog,audit,log)
    motif=[c for c in catalog.feature if c.startswith('MA')]
    motifs=rec.gene_table(feat/'gene_TFlist_maxscore_topK100.csv',motif).reindex(ga.gene_id).reset_index(drop=True)
    prom=rec.gene_table(promoter,rec.MC_COLS).reindex(ga.gene_id).reset_index(drop=True)
    check(motifs.notna().any().any() and prom.notna().any().any(),'No matching motif or promoter records by gene ID')
    log.update(annotated_gene_sites=int(ga.gene_id.ne('').sum()),promoter_measured_sites=int(prom.notna().any(axis=1).sum()),
               motif_annotated_sites=int(motifs.notna().any(axis=1).sum()))
    stat=pd.concat([seq,ga[['dist_to_TSS']],motifs],axis=1)
    check(set(catalog.loc[catalog.archived_pbmc & catalog.role.eq('static'),'feature'])<=set(stat),'Missing static inputs')
    center=centers(sites,measured,feat,log)
    print(f'Writing inputs for {len(sites):,} CpGs; measured 5mC entries: {np.isfinite(center).sum():,}',flush=True)
    return wide,write_features(sites,center,stat,prom,catalog,out)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--root',default='.')
    p.add_argument('--fasta',help='Human hg38/GRCh38 FASTA used for the original sequence features')
    p.add_argument('--bed',help='Human promoter BED used for the original P2b annotation')
    p.add_argument('--prepare-only',action='store_true')
    a,other=p.parse_known_args()
    root=Path(a.root).resolve()
    batch=root/'pbmc_revision_batch'
    out=root/'revision_results/pbmc_full_annotation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    log=dict(output=str(out))
    audit=[]
    print('ANNOTATION OUTPUT:',out,flush=True)
    try:
        wide,features=prepare(root,batch,out,a,log,audit)
        log.update(status='ready',features=str(features),wide=str(wide))
    except Exception as e:
        log.update(status='blocked',reason=str(e),traceback=traceback.format_exc())
    (out/'annotation_status.json').write_text(json.dumps(log,indent=2,ensure_ascii=False),encoding='utf-8')
    pd.DataFrame(audit).to_csv(out/'annotation_coverage.csv',index=False)
    with zipfile.ZipFile(out/'pbmc_annotation_audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['annotation_status.json','annotation_coverage.csv','gene_disagreement_examples.csv']:
            if (out/name).exists():
                z.write(out/name,name)
    if log['status']=='blocked':
        print('ANNOTATION BLOCKED:',log['reason'],flush=True)
        print('DIAGNOSTIC ZIP:',out/'pbmc_annotation_audit.zip',flush=True)
        return 1
    print('ANNOTATION READY:',log['reference_sites'],'reference sites.',flush=True)
    if a.prepare_only:
        return 0
    cmd=[sys.executable,'-u',str(batch/'run_pbmc_batch.py'),'--root',str(root),'--wide',str(wide),'--features',str(features),
         '--threads','4','--seeds','42','43','44','--bootstrap','500','--spatial-kb','50','100','200',*other]
    return subprocess.run(cmd,cwd=root,check=False).returncode

if __name__=='__main__':
    sys.exit(main())
