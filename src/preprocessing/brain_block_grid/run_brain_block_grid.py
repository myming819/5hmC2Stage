"""Development-only Brain spatial sensitivity using the existing 10-kb outer manifests."""
import argparse
import json
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

from run_brain_next import FULL, MATCH, aucap, boolean, check, load_project, split_for

WIDTHS = (5, 10, 30, 50, 100, 200)
SEEDS = (42, 43, 44)


def blocks(frame, kb):
    return (frame.chrom.astype(str) + "|" + ((frame.pos_based - 1) // (kb * 1000)).astype(str)).to_numpy()


def training_arms(split, kb, seed):
    original = np.flatnonzero(split.split.eq("train"))
    val = np.flatnonzero(split.split.eq("val"))
    chrom = split.chrom.astype(str).to_numpy()
    group = blocks(split, kb)
    val_blocks = np.unique(group[val])
    spatial = original[~np.isin(group[original], val_blocks)]
    rng = np.random.default_rng(seed + 31001)
    draw = []
    for chromosome in np.unique(chrom[original]):
        candidates = original[chrom[original] == chromosome]
        target = np.count_nonzero(chrom[spatial] == chromosome)
        draw.extend(rng.permutation(candidates)[:target])
    random_fit = np.sort(np.asarray(draw, dtype=int))
    check(np.array_equal(np.sort(chrom[random_fit]), np.sort(chrom[spatial])), "Chromosome matching failed")
    info = dict(seed=seed, kb=kb, original_sites=len(original), retained_sites=len(spatial),
                removed_sites=len(original)-len(spatial), validation_sites=len(val),
                spatial_shared_blocks=len(np.intersect1d(group[spatial],val_blocks)),
                random_shared_blocks=len(np.intersect1d(group[random_fit],val_blocks)))
    check(info["spatial_shared_blocks"] == 0, "Outer purge failed")
    return info, original, val, spatial, random_fit


def archive_val(p, split, seed):
    archived = p.core.read(p.dev/f"seed_{seed}"/"validation_predictions.csv")
    index = p.d[p.core.KC].assign(input_row=np.arange(len(p.d)))
    q = archived.merge(index, on=p.core.KC, validate="one_to_one", how="left", sort=False)
    check(q.input_row.notna().all(), "Archived validation key missing from input")
    ids = q.input_row.to_numpy(int)
    sites = p.sid[ids]
    check(np.all(split.split.to_numpy()[sites]=="val"), "A scored row is outside development validation")
    check(np.array_equal(split.block.to_numpy()[sites],q.block), "Archived block mismatch")
    q["clear"] = boolean(q.clear)
    q["legacy"] = boolean(q.legacy)
    check(np.array_equal(q.legacy,split.legacy.to_numpy()[sites]),"Cohort mismatch")
    q["ci_block"] = blocks(split,200)[sites]
    q = q[q.clear].copy().reset_index(drop=True)
    check(set(q.y_true.unique()) == {0,1} and np.isfinite(q[[FULL,MATCH]]).all().all(), "Invalid archived data")
    return q


def fit_models(p, fit, val, row_ids, group, seed, args):
    # All outcomes outside the training pool are missing, including validation and reserved data.
    h = np.full_like(p.h, np.nan)
    h[fit] = p.h[fit]
    splitter = GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+500)
    f,v = next(splitter.split(fit,groups=group[fit]))
    inner_fit,inner_val = fit[f],fit[v]
    y_site = p.tr.site_labels(h,inner_fit,inner_val)
    ok = y_site >= 0
    check(set(y_site[ok]) == {0,1}, "Missing inner site class")
    search = []
    for ratio in p.tr.RATIOS:
        pred,_ = p.tr.fit_prior(p.x1,h,group,inner_fit,inner_val,ratio,seed,args)
        score = aucap(y_site[ok],pred[ok])
        search.append((score["auc"],score["ap"],ratio))
    ratio = max(search,key=lambda x:x[:2])[2]
    ps,audit_i = p.tr.make_ps(p.x1,h,group,inner_fit,inner_val,ratio,seed,args)
    y,_,tri,vai,_,_ = p.tr.row_data(h,p.sid,p.ct,inner_fit,inner_val)
    x = p.tr.build_X(p.x,p.v,p.ct,inner_fit)
    best,_ = p.tr.tune(p.tr.add_ps(x,ps,p.sid),y,tri,vai,seed,args)
    del x,ps
    ps,audit_o = p.tr.make_ps(p.x1,h,group,fit,val,ratio,seed,args)
    threshold,_ = p.core.thresholds(h,fit)
    labels = p.core.label(h,threshold)[p.sid,p.ct]
    usable = (labels==1) | ((labels==0)&(h[p.sid,p.ct]==0))
    train_rows = np.flatnonzero(usable & np.isin(p.sid,fit))
    y = np.where(np.isfinite(labels),labels,-1).astype(int)
    check(set(y[train_rows])=={0,1}, "Missing outer training class")
    x = p.tr.build_X(p.x,p.v,p.ct,fit)
    preds = {FULL:p.tr.refit(p.tr.add_ps(x,ps,p.sid),y,train_rows,row_ids,best,seed,args),
             MATCH:p.tr.refit(x,y,train_rows,row_ids,best,seed,args)}
    check(all(np.isfinite(v).all() for v in preds.values()), "Invalid predictions")
    check(all(r["overlap_blocks"]==0 for r in audit_i+audit_o), "10-kb OOF overlap")
    log = dict(training_records=len(train_rows),positive_training_records=int(y[train_rows].sum()),
               stage1_ratio=ratio,config=best["config"],iterations=best["iters"])
    return preds,log


def evaluate(q, conditions, seed, width, metric_class):
    metrics, intervals = [], []
    for cohort,mask in (("selected_sites",q.legacy),("full_paired",np.ones(len(q),bool)),("remaining_sites",~q.legacy)):
        frame = q.loc[mask]
        y = frame.y_true.to_numpy(int)
        check(set(y)=={0,1},f"Undefined metric, {cohort}")
        code,groups = pd.factorize(frame.ci_block,sort=True)
        for model in (FULL,MATCH):
            calculators = {arm:metric_class(y,pred[model][mask]) for arm,pred in conditions.items()}
            points = {arm:calc.calc(np.ones(len(y))) for arm,calc in calculators.items()}
            for arm,values in points.items():
                metrics.append(dict(seed=seed,kb=width,cohort=cohort,model=model,arm=arm,
                                    n=len(y),positive=int(y.sum()),auc=values[0],ap=values[1]))
            contrasts = [("purged","original"),("random","original"),("purged","random")]
            if not all(arm in points for arm in ("purged","random")):
                continue
            rng = np.random.default_rng(seed+977)
            draws = {pair:[] for pair in contrasts}
            for _ in range(500):
                weights=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[code]
                result={k:c.calc(weights) for k,c in calculators.items()}
                for left,right in contrasts:
                    draws[left,right].append(result[left]-result[right])
            for left,right in contrasts:
                for idx,name in enumerate(("auc","ap")):
                    arr=np.asarray(draws[left,right])[:,idx]
                    good=arr[np.isfinite(arr)]
                    lo,hi=np.quantile(good,[.025,.975]) if len(good) else (np.nan,np.nan)
                    intervals.append(dict(seed=seed,kb=width,cohort=cohort,model=model,contrast=f"{left}_minus_{right}",
                                          metric=name,delta=points[left][idx]-points[right][idx],ci_low=lo,
                                          ci_high=hi,valid_draws=len(good),bootstrap_kb=200))
    return metrics,intervals


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--fit-kb",nargs="*",type=int,choices=WIDTHS,default=[100],
                    help="Widths to fit. Use --fit-kb with no values for counts only.")
    ap.add_argument("--threads",type=int,default=4)
    a=ap.parse_args()
    if a.threads<1:
        ap.error("--threads must be positive")
    p=load_project(a.root.resolve())
    args=SimpleNamespace(**p.cfg)
    args.threads=a.threads
    out=p.base/"spatial_size_controls"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("OUTPUT:",out,flush=True)
    plan=dict(widths_kb=WIDTHS,seeds=SEEDS,fit_kb=a.fit_kb,validation="fixed archived clear development labels per split",
              arms="original 10-kb predictions; spatial purge; one chromosome- and site-count-matched random draw",
              fitting="original 10-kb grouped OOF and within-arm train-only tuning in both new arms",
              uncertainty="500 paired 200-kb bootstrap draws per development split; no pooled inference")
    (out/"protocol.json").write_text(json.dumps(plan,indent=2),encoding="utf8")
    rows,intervals,geometry,fits,failures=[],[],[],[],[]
    with threadpool_limits(limits=a.threads):
        for seed in SEEDS:
            split=split_for(p,seed)
            group=split.block.to_numpy()
            q=archive_val(p,split,seed)
            archived={m:q[m].to_numpy() for m in (FULL,MATCH)}
            for width in WIDTHS:
                info,orig,val,spatial,random_fit=training_arms(split,width,seed)
                geometry.append(info)
                pd.DataFrame(geometry).to_csv(out/"geometry.csv",index=False)
                if width not in a.fit_kb and width!=10:
                    continue
                conditions={"original":archived}
                try:
                    if len(spatial)==len(orig):
                        if width!=10:
                            print(f"Seed {seed}, {width} kb: training pool identical to 10 kb.",flush=True)
                        conditions.update(purged=archived,random=archived)
                    else:
                        for arm,ids in (("purged",spatial),("random",random_fit)):
                            print(f"Seed {seed}, {width} kb, {arm}: {len(ids)} CpGs",flush=True)
                            conditions[arm],log=fit_models(p,ids,val,q.input_row.to_numpy(int),group,seed,args)
                            fits.append(dict(seed=seed,kb=width,arm=arm,**log))
                    points,ci=evaluate(q,conditions,seed,width,p.ev.FastMetric)
                    rows.extend(points)
                    intervals.extend(ci)
                except Exception:
                    failures.append([seed,width])
                    (out/f"error_{seed}_{width}.txt").write_text(traceback.format_exc(),encoding="utf8")
                    traceback.print_exc()
                for name,records in (("metrics",rows),("paired_intervals",intervals),("training",fits)):
                    if records:
                        pd.DataFrame(records).to_csv(out/f"{name}.csv",index=False)
    (out/"status.json").write_text(json.dumps(dict(failed=failures)),encoding="utf8")
    dest=out/"brain_multiscale_results.zip"
    with ZipFile(dest,"w",ZIP_DEFLATED) as z:
        for path in sorted(out.iterdir()):
            if path!=dest: z.write(path,path.name)
    print("RESULT ZIP:",dest,flush=True)
    if failures: raise SystemExit(1)

if __name__=="__main__":
    main()
