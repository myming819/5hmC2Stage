"""Export archived model inputs from the original local project; no classifier training."""
import argparse, gc, json, shutil, tempfile
from pathlib import Path
from threadpoolctl import threadpool_limits
from prepared_io import REF,config,file_sha,save_prepared,validate_reference
import run_ps_only_ablation as ab


def collect_predictions(root,out,ds,seed,ref):
    # Identify the original completed run by the exact archived GMM metrics file.
    expected=file_sha(ref/'gmm/metrics.csv')
    hits=[]
    for f in (root/'revision_results/targeted_finish').glob(f'*/{ds}/seed_{seed}/gmm/metrics.csv'):
        if file_sha(f)==expected:hits.append(f.parent.parent)
    if not hits:
        print('No exact matching prediction run:',ds,seed,flush=True);return []
    # Do not use an ambiguous set of predictions from distinct runs.
    from zipfile import ZipFile, ZIP_STORED
    files={}
    for folder in sorted(hits):
        for task in ('gmm','q75'):
            for n in ('development_predictions.csv.gz','reserved_predictions.csv.gz','calibrated_predictions.csv.gz'):
                f=folder/task/n
                if f.is_file():
                    key=f'{task}/{n}'
                    if key in files and file_sha(files[key])!=file_sha(f):raise ValueError(f'Ambiguous matching predictions: {key}')
                    files[key]=f
    if not files:return []
    dest=out/f'{ds}_seed_{seed}_predictions.zip'
    if dest.exists():raise FileExistsError(dest)
    with ZipFile(dest,'w',ZIP_STORED,allowZip64=True) as z:
        for key,f in files.items():z.write(f,key)
    print('Predictions:',dest,flush=True);return list(files)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--dataset',choices=['both','Brain','PBMC'],default='both');p.add_argument('--seeds',nargs='+',type=int,choices=[42,43,44],default=[42,43,44])
    p.add_argument('--predictions-only',action='store_true');p.add_argument('--skip-predictions',action='store_true')
    for x in ('pbmc-features','pbmc-wide','brain-fasta','pbmc-fasta','brain-gtf','pbmc-gtf','brain-wig-dir','pbmc-wig-dir','brain-cpg-islands','pbmc-cpg-islands','cache-dir'):p.add_argument('--'+x)
    a=p.parse_args();root=Path(a.root).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    overrides={k:v for k,v in vars(a).items() if k.endswith(('_features','_wide','_fasta','_gtf','_wig_dir','_cpg_islands')) or k=='cache_dir'}
    overrides={k:v for k,v in overrides.items() if v is not None};status={}
    for ds in (['Brain','PBMC'] if a.dataset=='both' else [a.dataset]):
        for seed in a.seeds:
            ref=REF/ds/f'seed_{seed}';key=f'{ds}/{seed}';status[key]={}
            try:
                if not a.predictions_only:
                    cfg=config(seed,**overrides)
                    with tempfile.TemporaryDirectory(dir=out) as tmp, threadpool_limits(limits=cfg.threads):
                        d,sx,stat,dx,names=ab.prepare(root,ds,cfg,Path(tmp),ref)
                        validate_reference(d,sx,stat,dx,names,ds,seed)
                        dest=out/f'{ds}_seed_{seed}_inputs.zip'
                        save_prepared(dest,d,sx,stat,dx,names,ds,seed)
                        print('INPUTS:',dest,flush=True);del d,sx,dx;gc.collect()
                        status[key]['inputs']=str(dest.name)
                if not a.skip_predictions:
                    status[key]['prediction_files']=collect_predictions(root,out,ds,seed,ref)
                status[key]['status']='complete'
            except Exception as e:
                status[key]['status']='blocked';status[key]['error']=str(e);print('BLOCKED:',key,e,flush=True)
            (out/'export_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    if any(x['status']!='complete' for x in status.values()):raise SystemExit(2)

if __name__=='__main__':main()
