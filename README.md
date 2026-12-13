# 5hmC2Stage

A two-stage framework for cell-type-specific 5-hydroxymethylcytosine (5hmC) prediction from paired single-cell methylome data.

## Revised analysis (v2.0.0)

The revised model uses CatBoost to learn a shared site-level propensity score (PS) from static genomic features. LightGBM combines the PS with cell-type-dependent 5mC features and six PS–5mC interaction terms. Stage-2 input dimensionality is 87 in mouse Brain and 77 in human PBMC.

The revised workflow is in [`revision_v2/`](revision_v2/README.md). The original `src/`, `examples/` and `results/` directories in the GitHub repository document the previous release; their model configurations and regional evaluation are superseded by the revised workflow. Please use `revision_v2/` for the revised manuscript.

## Data

The source dataset is GEO [GSE197740](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE197740). Mouse and human reference assemblies are GRCm38/mm10 and GRCh38/hg38, respectively. Reference resources must be obtained separately.

Revised supplementary tables, curves, site membership, partition manifests and recorded benchmark outputs are distributed in the revised Zenodo data release. The original processed-data archive is available at https://doi.org/10.5281/zenodo.21373461 (previous version). The original software archive is available at https://doi.org/10.5281/zenodo.21371456 (previous version). The revised version-specific DOI links should be added here once the corresponding Zenodo records are published.

## Quick start

From the repository root, using Python 3.9 and a suitable environment:

```bash
python -m pip install -r revision_v2/requirements.txt
python revision_v2/smoke_test_targeted.py
```

To reproduce a dataset/split from the corresponding prepared-input archive:

```bash
python revision_v2/reproduce_prepared.py --input /path/to/Brain_seed_42_inputs.zip --task locked
```

See the [revised workflow](revision_v2/README.md) for input preparation, additional comparisons and output definitions.

## Citation

Please cite the associated 5hmC2Stage manuscript and the software and data versions used for the analysis. See the version-specific Zenodo records for citation metadata.
