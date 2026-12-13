# -*- coding: utf-8 -*-
"""Read GEO SIMPLE-seq 5mC WIG tracks and derive label-free neighborhood features.

Important: WIG records are modification-level observations, not read counts.
The feature `n_records` counts records present in the processed WIG track only.
"""
from __future__ import annotations
from array import array
from pathlib import Path
import gzip
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def canon_chrom(x):
    return re.sub(r"^chr", "", str(x).strip(), flags=re.I)


def _open_text(path):
    p = str(path).lower()
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if p.endswith(".gz") else open(path, "rt", encoding="utf-8", errors="replace")


def discover_wig(root: Path, dataset: str, cell: str, explicit_dir=None):
    root = Path(root)
    base = Path(explicit_dir) if explicit_dir else root / "data" / "GSE197740_RAW"
    if not base.is_absolute():
        base = root / base
    if not base.exists():
        raise FileNotFoundError(f"WIG search directory not found: {base}")
    expected = f"{dataset}_5mC_CPG_1_{cell}.bs_1.wig"
    candidates = [p for p in base.rglob("*") if p.is_file() and p.name.lower() in {expected.lower(), (expected + ".gz").lower()}]
    if not candidates:
        # Fallback accommodates harmless filename suffixes while retaining exact cell identity.
        candidates = [p for p in base.rglob("*") if p.is_file() and "5mc" in p.name.lower() and cell.lower() in p.name.lower() and p.name.lower().endswith((".wig", ".wig.gz"))]
    if not candidates:
        raise FileNotFoundError(f"Cannot locate {dataset} 5mC WIG for cell={cell} under {base}")
    candidates = sorted(candidates, key=lambda p: (p.stat().st_size, str(p)), reverse=True)
    chosen = candidates[0]
    return chosen, candidates


def parse_wig(path: Path, needed_chroms=None):
    """Parse variableStep/fixedStep WIG. Positions are retained as one-based WIG coordinates."""
    needed = None if needed_chroms is None else {canon_chrom(x) for x in needed_chroms}
    pbuf, vbuf = {}, {}
    mode = None
    chrom = None
    next_pos = None
    step = 1
    parsed = 0
    bad = 0
    with _open_text(path) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("#", "track", "browser")):
                continue
            if s.startswith("variableStep"):
                mode = "variable"
                m = re.search(r"(?:^|\s)chrom=([^\s]+)", s)
                chrom = canon_chrom(m.group(1).strip('"')) if m else None
                continue
            if s.startswith("fixedStep"):
                mode = "fixed"
                mc = re.search(r"(?:^|\s)chrom=([^\s]+)", s)
                ms = re.search(r"(?:^|\s)start=(\d+)", s)
                mt = re.search(r"(?:^|\s)step=(\d+)", s)
                chrom = canon_chrom(mc.group(1).strip('"')) if mc else None
                next_pos = int(ms.group(1)) if ms else None
                step = int(mt.group(1)) if mt else 1
                continue
            if mode is None or chrom is None or (needed is not None and chrom not in needed):
                continue
            z = s.split()
            try:
                if mode == "variable":
                    if len(z) < 2:
                        bad += 1
                        continue
                    pos = int(float(z[0]))
                    value = float(z[1])
                else:
                    if not z or next_pos is None:
                        bad += 1
                        continue
                    pos = next_pos
                    value = float(z[0])
                    next_pos += step
                if pos < 1 or not np.isfinite(value):
                    bad += 1
                    continue
                pbuf.setdefault(chrom, array("q")).append(pos)
                vbuf.setdefault(chrom, array("f")).append(value)
                parsed += 1
            except (ValueError, OverflowError):
                bad += 1
    tracks = {}
    duplicates = 0
    for c in pbuf:
        p = np.frombuffer(pbuf[c], dtype=np.int64).copy()
        v = np.frombuffer(vbuf[c], dtype=np.float32).copy()
        order = np.argsort(p, kind="mergesort")
        p, v = p[order], v[order]
        unique, first, counts = np.unique(p, return_index=True, return_counts=True)
        if len(unique) != len(p):
            duplicates += int(len(p) - len(unique))
            sums = np.add.reduceat(v, first)
            v = (sums / counts).astype(np.float32)
            p = unique
        tracks[c] = (p, v)
    vals = np.concatenate([x[1] for x in tracks.values()]) if tracks else np.array([], dtype=np.float32)
    stats = {
        "file": str(path), "records_parsed": int(parsed), "records_after_dedup": int(sum(len(x[0]) for x in tracks.values())),
        "duplicate_records_collapsed": int(duplicates), "bad_or_skipped_lines": int(bad),
        "chromosomes": int(len(tracks)), "zero_fraction_in_records": float(np.mean(vals == 0)) if len(vals) else np.nan,
        "value_min": float(np.min(vals)) if len(vals) else np.nan,
        "value_median": float(np.median(vals)) if len(vals) else np.nan,
        "value_max": float(np.max(vals)) if len(vals) else np.nan,
        "value_mean": float(np.mean(vals)) if len(vals) else np.nan,
    }
    return tracks, stats


def _lookup(track, query):
    p, v = track
    ix = np.searchsorted(p, query)
    ok = ix < len(p)
    hit = np.zeros(len(query), dtype=bool)
    hit[ok] = p[ix[ok]] == query[ok]
    out = np.full(len(query), np.nan, dtype=np.float32)
    out[hit] = v[ix[hit]]
    return out


def out_zero_match_rate(best):
    return best.get('zero_reference_match_rate', np.nan)


def _align_audit(sites, reference, tracks, cell, min_match_rate=0.70, min_rho=0.95, max_mae=0.25):
    chrom = np.asarray([canon_chrom(x) for x in sites.chrom])
    pos = pd.to_numeric(sites.pos_based, errors="raise").to_numpy(np.int64)
    ref = np.asarray(reference, dtype=float)
    finite = np.isfinite(ref)
    nref = int(finite.sum())
    candidates = []
    for offset in (-1, 0, 1):
        raw = np.full(len(sites), np.nan, dtype=np.float32)
        for c in np.unique(chrom):
            tr = tracks.get(c)
            if tr is None:
                continue
            ix = np.flatnonzero(chrom == c)
            raw[ix] = _lookup(tr, pos[ix] + offset)
        matched = finite & np.isfinite(raw)
        nz = finite & (ref > 0)
        nmatch = int(matched.sum())
        nzmatch = int((matched & (ref > 0)).sum())
        rho = spearmanr(ref[matched], raw[matched]).statistic if nmatch >= 3 and np.unique(ref[matched]).size > 1 and np.unique(raw[matched]).size > 1 else np.nan
        for scale in (1.0, 0.01, 100.0):
            if nmatch:
                delta = ref[matched] - raw[matched] * scale
                mae = float(np.median(np.abs(delta)))
                close = float(np.mean(np.isclose(ref[matched], raw[matched] * scale, rtol=1e-3, atol=1e-2)))
            else:
                mae, close = np.inf, 0.0
            candidates.append(dict(offset=offset, scale=scale, n_reference=nref, n_matched=nmatch,
                                   match_rate=nmatch / nref if nref else 0.0,
                                   nonzero_reference=int(nz.sum()), nonzero_matched=nzmatch,
                                   nonzero_match_rate=nzmatch / max(1, int(nz.sum())),
                                   spearman=float(rho) if np.isfinite(rho) else np.nan,
                                   median_abs_error=mae, close_rate=close,
                                   zero_reference_match_rate=(int(((finite & (ref == 0)) & np.isfinite(raw)).sum()) / max(1, int((finite & (ref == 0)).sum()))), _raw=raw))
    # Coordinate overlap is ranked first, then value agreement. Ties prefer offset=0 and scale=1.
    candidates.sort(key=lambda z: (max(z["match_rate"], z["nonzero_match_rate"]), z["close_rate"],
                                   z["spearman"] if np.isfinite(z["spearman"]) else -1,
                                   -z["median_abs_error"], z["offset"] == 0, z["scale"] == 1.0), reverse=True)
    best = candidates[0]
    rho_ok = ((np.isfinite(best["spearman"]) and best["spearman"] >= min_rho and best["close_rate"] >= 0.80) or (best["close_rate"] >= 0.99))
    usable_signal = (best["nonzero_match_rate"] >= min_match_rate and rho_ok and
                     best["median_abs_error"] <= max_mae)
    usable_all = (best["match_rate"] >= min_match_rate and rho_ok and
                  best["median_abs_error"] <= max_mae)
    # Never silently shift coordinates. A non-zero best offset requires manual review.
    accepted = bool(best["offset"] == 0 and (usable_all or usable_signal))
    out = {k: v for k, v in best.items() if k != "_raw"}
    out.update({"cell": cell, "accepted": accepted,
                "zero_reference_match_rate": (int(((finite & (ref == 0)) & np.isfinite(best["_raw"])).sum()) /
                                               max(1, int((finite & (ref == 0)).sum()))),
                "zero_representation": ("no_zero_reference_values" if best["nonzero_reference"] == best["n_reference"] else
                                        ("zeros_and_nonzeros_observed" if out_zero_match_rate(best) >= min_match_rate else
                                         "sparse_or_incomplete_zero_records")),
                "reason": ("pass" if accepted else ("best_offset_not_zero" if best["offset"] != 0 else "insufficient_value_or_overlap_agreement"))})
    return out, best["_raw"] * best["scale"] if accepted else None


def _window_features(sites, tracks, cell_index, cell_count, out_array, radii):
    chrom = np.asarray([canon_chrom(x) for x in sites.chrom])
    pos = pd.to_numeric(sites.pos_based, errors="raise").to_numpy(np.int64)
    names = []
    for r in radii:
        names.extend([f"wig5mc_{r}_mean_recorded", f"wig5mc_{r}_std_recorded",
                      f"wig5mc_{r}_zero_fraction_recorded", f"wig5mc_{r}_n_records"])
    for c in np.unique(chrom):
        tr = tracks.get(c)
        if tr is None:
            continue
        ix = np.flatnonzero(chrom == c)
        p, v = tr
        v = v.astype(np.float64, copy=False)
        # Prefix sums allow all target windows to be queried in O(log N) per site.
        s1 = np.r_[0.0, np.cumsum(v)]
        s2 = np.r_[0.0, np.cumsum(v * v)]
        sz = np.r_[0.0, np.cumsum((v == 0).astype(np.float64))]
        x = pos[ix]
        ci = np.searchsorted(p, x)
        valid_ci = ci < len(p)
        has_center = np.zeros(len(x), dtype=bool)
        has_center[valid_ci] = p[ci[valid_ci]] == x[valid_ci]
        center_v = np.zeros(len(x), dtype=np.float64)
        center_v[has_center] = v[ci[has_center]]
        for ri, r in enumerate(radii):
            lo = np.searchsorted(p, x - r, side="left")
            hi = np.searchsorted(p, x + r, side="right")
            count = (hi - lo).astype(np.float64) - has_center.astype(np.float64)
            total = s1[hi] - s1[lo] - center_v * has_center
            total2 = s2[hi] - s2[lo] - (center_v ** 2) * has_center
            zeros = sz[hi] - sz[lo] - ((center_v == 0) & has_center).astype(np.float64)
            mean = np.divide(total, count, out=np.full(len(x), np.nan), where=count > 0)
            var = np.divide(total2, count, out=np.full(len(x), np.nan), where=count > 0) - mean ** 2
            std = np.sqrt(np.maximum(var, 0))
            zero_frac = np.divide(zeros, count, out=np.full(len(x), np.nan), where=count > 0)
            base = ri * 4
            out_array[ix, cell_index, base] = mean.astype(np.float32)
            out_array[ix, cell_index, base + 1] = std.astype(np.float32)
            out_array[ix, cell_index, base + 2] = zero_frac.astype(np.float32)
            out_array[ix, cell_index, base + 3] = count.astype(np.float32)
    return names


def build_wig_features(root, dataset, sites, center, cells, out_dir, explicit_dir=None,
                       min_match_rate=0.70, min_rho=0.95, max_mae=1.0,
                       radii=(100, 500, 2000, 10000, 50000)):
    """Build (n_sites, n_cells, n_features) WIG neighborhood array after alignment audit.

    Features summarize records in the processed 5mC WIG track. They are not read depth.
    If any cell fails alignment, no partial feature tensor is returned.
    """
    n, k = center.shape
    feature_names = [f"wig5mc_{r}_{s}" for r in radii for s in
                     ("mean_recorded", "std_recorded", "zero_fraction_recorded", "n_records")]
    arr = np.full((n, k, len(feature_names)), np.nan, dtype=np.float32)
    file_rows, align_rows = [], []
    all_ok = True
    needed = set(canon_chrom(x) for x in sites.chrom)
    for j, cell in enumerate(cells):
        path, candidates = discover_wig(root, dataset, cell, explicit_dir)
        tracks, stats = parse_wig(path, needed)
        stats.update({"dataset": dataset, "cell": cell, "selected_file": str(path),
                      "candidate_files": ";".join(str(x) for x in candidates)})
        file_rows.append(stats)
        if not tracks:
            align_rows.append({"dataset": dataset, "cell": cell, "accepted": False, "reason": "no_target_chromosome_records"})
            all_ok = False
            continue
        audit, _ = _align_audit(sites, center[:, j], tracks, cell, min_match_rate, min_rho, max_mae)
        audit["dataset"] = dataset
        align_rows.append(audit)
        if not audit.get("accepted", False):
            all_ok = False
            continue
        # Apply the audited scale to the entire WIG track.
        scale = float(audit["scale"])
        if scale != 1.0:
            tracks = {c: (p, (v * scale).astype(np.float32)) for c, (p, v) in tracks.items()}
        _window_features(sites, tracks, j, k, arr, radii)
        del tracks
    pd.DataFrame(file_rows).to_csv(Path(out_dir) / "wig_file_qc.csv", index=False)
    pd.DataFrame(align_rows).to_csv(Path(out_dir) / "wig_alignment_qc.csv", index=False)
    if not all_ok:
        return None, [], {"status": "blocked_alignment", "cells_passed": int(sum(bool(x.get("accepted")) for x in align_rows)),
                           "cells_total": int(k), "radii": list(radii)}
    return arr, feature_names, {"status": "ready", "cells_passed": int(k), "cells_total": int(k), "radii": list(radii),
                                "semantics": "processed WIG neighborhood records; not read depth"}


def discover_cpg_islands(root, dataset, explicit=None):
    root = Path(root)
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = root / p
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    target = "mm10_cpgIslandExt.txt" if dataset == "Brain" else "hg38_cpgIslandExt.txt"
    hits = [p for p in (root / "data").rglob(target) if p.is_file()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        hits.sort(key=lambda p: p.stat().st_size, reverse=True)
        if len(hits) == 1 or hits[0].stat().st_size > hits[1].stat().st_size:
            return hits[0]
        raise RuntimeError(f"Ambiguous CpG island annotation: {hits}")
    raise FileNotFoundError(f"Cannot locate {target} under {root / 'data'}")


def load_cpg_islands(path):
    raw = pd.read_csv(path, sep="\t", header=None, comment="#", dtype=str, low_memory=False)
    if raw.shape[1] >= 11:
        chrom_col, start_col, end_col = 1, 2, 3
        meta = {"length": 5, "cpg_num": 6, "gc_num": 7, "per_cpg": 8, "per_gc": 9, "obs_exp": 10}
    elif raw.shape[1] >= 3:
        # BED-like fallback: chrom, start, end.
        chrom_col, start_col, end_col = 0, 1, 2
        meta = {}
    else:
        raise ValueError(f"Unrecognized CpG island table: {path}, columns={raw.shape[1]}")
    z = pd.DataFrame({"chrom": raw.iloc[:, chrom_col].map(canon_chrom),
                      "start": pd.to_numeric(raw.iloc[:, start_col], errors="coerce"),
                      "end": pd.to_numeric(raw.iloc[:, end_col], errors="coerce")})
    for name, col in meta.items():
        z[name] = pd.to_numeric(raw.iloc[:, col], errors="coerce")
    z = z.dropna(subset=["chrom", "start", "end"])
    z = z[(z.end > z.start) & (z.start >= 0)].copy()
    z["start"] = z.start.astype(np.int64)
    z["end"] = z.end.astype(np.int64)
    if "length" not in z:
        z["length"] = z.end - z.start
    return {c: (w.sort_values("start").reset_index(drop=True)) for c, w in z.groupby("chrom", sort=False)}


def cpg_island_features(sites, path, out_dir):
    """UCSC cpgIslandExt coordinates are BED-like 0-based, half-open."""
    islands = load_cpg_islands(path)
    n = len(sites)
    ann = pd.DataFrame({"cpg_region": np.full(n, "open_sea", dtype=object),
                        "cpg_island_distance_bp": np.full(n, np.nan),
                        "cpg_island_length": np.full(n, np.nan),
                        "cpg_island_per_cpg": np.full(n, np.nan),
                        "cpg_island_per_gc": np.full(n, np.nan),
                        "cpg_island_obs_exp": np.full(n, np.nan),
                        "cpg_island_overlap": np.zeros(n, dtype=np.float32)})
    chrom = np.asarray([canon_chrom(x) for x in sites.chrom])
    pos0 = pd.to_numeric(sites.pos_based, errors="raise").to_numpy(np.int64) - 1
    for c in np.unique(chrom):
        w = islands.get(c)
        if w is None or w.empty:
            continue
        ids = np.flatnonzero(chrom == c)
        x = pos0[ids]
        starts = w.start.to_numpy(np.int64)
        ends = w.end.to_numpy(np.int64)
        j = np.searchsorted(starts, x, side="right") - 1
        left_ok = j >= 0
        inside = np.zeros(len(x), dtype=bool)
        inside[left_ok] = x[left_ok] < ends[j[left_ok]]
        next_j = np.clip(j + 1, 0, len(w) - 1)
        left_dist = np.full(len(x), np.inf)
        left_dist[left_ok] = np.maximum(0, x[left_ok] - ends[j[left_ok]])
        right_dist = np.full(len(x), np.inf)
        right_ok = j + 1 < len(w)
        right_dist[right_ok] = np.maximum(0, starts[(j + 1)[right_ok]] - x[right_ok])
        dist = np.minimum(left_dist, right_dist)
        dist[inside] = 0
        region = np.where(inside, "island", np.where(dist <= 2000, "shore", np.where(dist <= 4000, "shelf", "open_sea")))
        ann.loc[ids, "cpg_region"] = region
        ann.loc[ids, "cpg_island_distance_bp"] = dist
        ann.loc[ids, "cpg_island_overlap"] = inside.astype(np.float32)
        nearest = np.where(inside, j, np.where(left_dist <= right_dist, j, j + 1))
        nearest = np.clip(nearest, 0, len(w) - 1)
        for field in ("length", "per_cpg", "per_gc", "obs_exp"):
            if field in w:
                ann.loc[ids, f"cpg_island_{field}"] = w[field].to_numpy()[nearest]
    cats = ["island", "shore", "shelf", "open_sea"]
    onehot = pd.DataFrame({f"cpg_region_{c}": (ann.cpg_region == c).astype(np.float32) for c in cats})
    numeric = ann[["cpg_island_overlap", "cpg_island_distance_bp", "cpg_island_length",
                   "cpg_island_per_cpg", "cpg_island_per_gc", "cpg_island_obs_exp"]].astype(np.float32)
    features = pd.concat([numeric, onehot], axis=1)
    ann.to_csv(Path(out_dir) / "cpg_island_annotation.csv.gz", index=False, compression="gzip")
    return features, ann
