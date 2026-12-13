"""Read-only audit of the GTF, promoter BED and FASTA used in 5hmC2Stage."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
from zipfile import ZipFile, ZIP_DEFLATED

NAMES = {
    "brain": dict(gtf=["gencode.vM25.annotation.gtf"], bed=["mouse_mm10_promoter_500bp.bed"],
                  genome=["GRCm38.fa"], promoters=["mm10_promoters_500bp.fa", "promoters_500bp.fa"]),
    "pbmc": dict(gtf=["gencode.v49.annotation.gtf"], bed=["human_hg38_promoter_500bp.bed"],
                 genome=["hg38.fa"], promoters=["hg38_promoters_500bp.fa"]),
}
CHR1_LENGTH = {195471971: "GRCm38/mm10", 195154279: "GRCm39/mm39", 248956422: "GRCh38/hg38"}
TRACE = re.compile(r"gencode\.|GRCm3[89]|mm10|mm39|hg38|promoter.{0,55}\.(?:bed|fa)|liftOver|CrossMap|\.chain\b|cpg_with_gene_and_promoter_5mC", re.I)
SECRET = re.compile(r"password|token|authorization|api[_-]?key|://[^ /]+:[^ /]+@|signature=|sig=", re.I)
GENE = re.compile(r'(?:^|;\s*)gene_id\s+"([^"]+)"')
NAME = re.compile(r'(?:^|;\s*)gene_name\s+"([^"]+)"')
SKIP = {".git","node_modules","__pycache__",".venv","venv","annotation_audit_results"}
RC = bytes.maketrans(b"ACGTN", b"TGCAN")

def stream(p):
    return gzip.open(p, "rb") if p.name.lower().endswith(".gz") else p.open("rb")

def plain_lines(p):
    return io.TextIOWrapper(stream(p), encoding="utf-8-sig", errors="replace")

def gtftable(p):
    # Reproduce A1_GTF_to_TSS.py, preserving versioned gene ID and first record metadata.
    genes, headers, transcripts = {}, [], 0
    with plain_lines(p) as f:
        for line in f:
            if line.startswith("#"):
                if len(headers) < 24:
                    headers.append(line.rstrip())
                continue
            row = line.rstrip("\r\n").split("\t")
            if len(row) != 9 or row[2] != "transcript":
                continue
            match = GENE.search(row[8])
            if not match:
                continue
            transcripts += 1
            gene = match[1]
            if gene not in genes:
                name = NAME.search(row[8])
                genes[gene] = [row[0], row[6], name[1] if name else gene, None, None]
            info = genes[gene]
            if row[6] == "+":
                start = int(row[3])
                info[3] = start if info[3] is None else min(info[3], start)
            elif row[6] == "-":
                end = int(row[4])
                info[4] = end if info[4] is None else max(info[4], end)
    expected = Counter()
    for gid,(chrom,strand,name,left,right) in genes.items():
        if strand == "+" and left is not None:
            end = left-1
            start = max(0,end-500)
        elif strand == "-" and right is not None:
            start = right-1
            end = start+500
        else:
            continue
        expected[(chrom,start,end,gid,name,strand)] += 1
    return expected, headers, transcripts

def read_bed(p):
    rows = Counter()
    bad = 0
    with plain_lines(p) as f:
        for line in f:
            if not line.strip() or line.startswith(("#","track ","browser ")):
                continue
            r = line.rstrip("\r\n").split("\t")
            try:
                if len(r)!=6 or r[5] not in {"+","-"}:
                    raise ValueError
                start,end = int(r[1]),int(r[2])
                if not 0 <= start <= end:
                    raise ValueError
                rows[(r[0],start,end,r[3],r[4],r[5])] += 1
            except ValueError:
                bad += 1
    return rows,bad

def compare(expected, actual, bad):
    def geometry(counter):
        coords = Counter()
        for (c,s,e,g,name,strand),count in counter.items():
            coords[c,s,e,g,strand] += count
        return coords
    missing, extra = expected-actual, actual-expected
    return dict(gtf_derived_rows=sum(expected.values()), bed_parsed_rows=sum(actual.values()),
                malformed_bed_lines=bad, all_six_fields_matched=sum((expected & actual).values()),
                coordinate_id_strand_matched=sum((geometry(expected)&geometry(actual)).values()),
                missing_rows=sum(missing.values()),extra_rows=sum(extra.values()),
                first_missing=list(missing.items())[:5],first_extra=list(extra.items())[:5],
                exact_row_multiset=bool(expected) and not bad and not missing and not extra)

def choose_sample(rows):
    rng = random.Random(42)
    selected = []
    for strand in ["+","-"]:
        pool = sorted(r for r in rows if r[5]==strand and r[1]<r[2])
        selected.extend(rng.sample(pool,min(150,len(pool))))
    return selected

def fasta_records(path, wanted):
    """Measure all primary sequences while buffering bases of one requested contig at a time."""
    key, header, length, buf = None, "", 0, None
    with stream(path) as f:
        for line in f:
            if line.startswith(b">"):
                if key is not None:
                    yield key,header,length,buf
                header = line[1:].strip().decode("utf8","replace")
                key = header.split()[0]
                length = 0
                buf = bytearray() if key in wanted else None
            else:
                seq = line.strip()
                if seq and key is None:
                    raise ValueError(f"Invalid FASTA header in {path}")
                length += len(seq)
                if buf is not None:
                    buf.extend(seq)
        if key is not None:
            yield key,header,length,buf

def promoter_header(row):
    chrom,s,e,gid,name,strand=row
    return f"{gid}|{name}|{chrom}:{s}-{e}({strand})"

def genome_check(p, rows):
    by_chrom = defaultdict(list)
    for row in choose_sample(rows):
        by_chrom[row[0]].append(row)
    seqs, lengths, outside = {}, {}, 0
    duplicates = []
    for key,header,n,bases in fasta_records(p,set(by_chrom)):
        if key in lengths:
            duplicates.append(key)
        lengths[key] = n
        for row in by_chrom.get(key,[]):
            _,start,end,_,_,strand = row
            if end > n:
                outside += 1
                continue
            seq=bytes(bases[start:end]).upper()
            seqs[promoter_header(row)] = seq if strand=="+" else seq.translate(RC)[::-1]
    keys = [k for k in ("chr1","1","NC_000067.6","NC_000067.7","NC_000001.11") if k in lengths]
    bad_chrom = sum(n for row,n in rows.items() if row[0] not in lengths)
    bad_end = sum(n for row,n in rows.items() if row[0] in lengths and row[2]>lengths[row[0]])
    return seqs,dict(chr1_length_evidence={k:dict(bp=lengths[k],compatible=CHR1_LENGTH.get(lengths[k],"unresolved")) for k in keys},
                     contig_count=len(lengths),duplicate_contig_ids=duplicates[:10],bed_missing_contig=bad_chrom,
                     bed_end_beyond_reference=bad_end,sampled=sum(map(len,by_chrom.values())),
                     sampled_sequences_extracted=len(seqs),sampled_end_beyond_reference=outside)

def check_product(path, expected):
    found=Counter()
    matches=set()
    for key,header,n,seq in fasta_records(path,expected):
        if key in expected:
            found[key]+=1
            if seq.upper()==expected[key]:
                matches.add(key)
    return dict(sampled_with_reference=len(expected),exact_headers_found=len(found),missing_headers=len(expected)-len(found),
                duplicate_sample_headers=sum(n>1 for n in found.values()),base_for_base_matches=len(matches),
                example_missing=sorted(expected.keys()-found.keys())[:3], example_mismatched=sorted(found.keys()-matches)[:3])

def filehash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--extra-root',type=Path,action='append',default=[])
    ap.add_argument('--dataset',choices=NAMES,default='brain')
    for role in ('gtf','bed','genome','promoters'):
        ap.add_argument('--'+role,type=Path,help='Explicit file; overrides discovery for this role')
    args=ap.parse_args()
    root=args.root.resolve()
    roots=[root]+[p.resolve() for p in args.extra_root]
    if not all(p.is_dir() for p in roots):
        ap.error('A search root does not exist.')
    files=set()
    issues=[]
    for base in roots:
        for directory,dirs,names in os.walk(base,onerror=lambda err:issues.append(str(err))):
            dirs[:]=[d for d in dirs if d.lower() not in SKIP]
            files.update(Path(directory)/n for n in names)
    files=sorted(files)
    names=NAMES[args.dataset]
    report={'dataset':args.dataset,'roots':list(map(str,roots)),'issues':issues,'inputs':{},'ambiguous':{}}
    selected={}
    for role,variants in names.items():
        explicit=getattr(args,role)
        if explicit is not None:
            resolved=explicit.resolve()
            if not resolved.is_file():
                ap.error(f'Explicit {role} file does not exist: {resolved}')
            selected[role]=[resolved]
        else:
            candidates=[p for p in files if p.name.lower().removesuffix('.gz') in [v.lower() for v in variants]]
            if role!='promoters' and len(candidates)>1:
                report['ambiguous'][role]=list(map(str,candidates))
                candidates=[]
            selected[role]=candidates
        report['inputs'][role]=[str(p) for p in selected[role]]
    def attempt(label,func,*args):
        try:
            return func(*args)
        except (OSError,ValueError,EOFError) as e:
            issues.append(f'{label}: {e}')
    rows,bad=Counter(),0
    if selected['bed']:
        parsed=attempt('BED',read_bed,selected['bed'][0])
        if parsed is not None:
            rows,bad=parsed
    report['gtf_tests']=[]
    other='gencode.vm33.annotation.gtf' if args.dataset=='brain' else 'gencode.v44.annotation.gtf'
    additional=[p for p in files if p.name.lower().removesuffix('.gz')==other]
    for gtf in dict.fromkeys(selected['gtf']+additional):
        print('Checking GTF',gtf,flush=True)
        out=attempt('GTF',gtftable,gtf)
        if out is not None:
            expected,headers,n=out
            result=dict(path=str(gtf),header=headers,transcripts=n)
            if rows:
                result['bed_reconstruction']=compare(expected,rows,bad)
            report['gtf_tests'].append(result)
    report['bed_check']=dict(parsed_rows=sum(rows.values()),malformed_lines=bad)
    if selected['genome']:
        print('Reading reference FASTA once',selected['genome'][0],flush=True)
        result=attempt('Genome FASTA',genome_check,selected['genome'][0],rows)
        if result is not None:
            seqs,report['genome_check']=result
            report['promoter_fasta_checks']={}
            for p in selected['promoters']:
                report['promoter_fasta_checks'][str(p)]=attempt('Promoter FASTA',check_product,p,seqs)
    refs=[]
    hits=[]
    for p in files:
        name=p.name.lower()
        if re.search(r'\.(?:gtf|gff3?|bed|fa|fna|fasta|fai|chain)(?:\.gz)?$',name):
            refs.append(str(p))
        if (p.suffix.lower() not in {'.py','.r','.sh','.ps1','.bat','.cmd','.log','.json','.yaml','.yml','.toml','.ini','.snakemake','.nf','.txt'} or p.resolve()==Path(__file__).resolve()):
            continue
        try:
            if p.stat().st_size>12*1024*1024:
                continue
            with plain_lines(p) as f:
                count=0
                for line_number,line in enumerate(f,1):
                    match=TRACE.search(line)
                    if not match or SECRET.search(line):
                        continue
                    start=max(0,match.start()-110)
                    hits.append((str(p),line_number,line.strip().startswith('#'),line[start:start+430].strip()))
                    count+=1
                    if count>=25:
                        break
        except (OSError,ValueError) as e:
            issues.append(f'{p}: {e}')
    report['hashes_of_gtf_and_bed_files']={str(p):attempt('File hash',filehash,p) for p in set(selected['gtf']+selected['bed']+additional)}
    report['interpretation']='A match reproduces the local files. A run manifest, executed command or archived training input must still connect these files to the fitted model. Code defaults, file timestamps and chain-file presence alone do not establish historical use.'
    folder=root/'annotation_audit_results'
    folder.mkdir(exist_ok=True)
    out=folder/(args.dataset+'_annotation_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.zip')
    lines=io.StringIO()
    writer=csv.writer(lines,delimiter='\t')
    writer.writerow(['path','line','comment_line','excerpt'])
    writer.writerows(hits)
    with ZipFile(out,'x',ZIP_DEFLATED) as z:
        z.writestr('audit.json',json.dumps(report,ensure_ascii=False,indent=2))
        z.writestr('candidate_references.txt','\n'.join(refs))
        z.writestr('workflow_evidence.tsv',lines.getvalue())
    print('Selected inputs:',report['inputs'])
    if report['ambiguous']:
        print('Multiple candidates; use explicit paths for:',', '.join(report['ambiguous']))
    print('RESULT ZIP:',out)

if __name__=='__main__':
    main()
