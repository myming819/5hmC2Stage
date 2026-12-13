# 5hmC2Stage — revised data and analysis outputs (v2.0.0)

Source data: GEO GSE197740. Reference assemblies: mouse GRCm38/mm10 and human GRCh38/hg38.

- `Supplementary/`: 92 CSV supplementary tables (S1–S16), six compressed site membership and split manifests, six compressed PR-curve point files, figure assets, configuration records and supplementary table descriptions.
- `5hmC2Stage_Supplementary_Tables.xlsx`: the same 92 tabular files consolidated into an Excel workbook.
- `Supplementary_Figures.pdf`: Supplementary Figures S1–S15.
- `Supplementary_Note_1.md` and `.docx`: evaluation procedures and details of supplementary analyses.
- `source_runs/`: archived primary and supplementary benchmark outputs, including all compared model families. Local path records, error logs and duplicate prediction archives are not included. The earlier regional validation and matched ablation runs are separate from the primary experiment.

Model identifier `lite_tuned` corresponds to the final 5hmC2Stage in the revised manuscript. `full_tuned` is the uncompressed comparator. `historical` denotes the HC-CpG reference subset, `core` denotes the CpG-island reference set, and `other_core` denotes remaining core sites. Unless marked as balanced, evaluation uses the observed class composition. Split-specific metrics and curves are retained.

The complete prepared numerical model-input arrays and per-record predictions must be added to the same Zenodo data record as separate archives exported from the original project. The supplied statistical outputs do not contain those complete arrays. The export and replay utilities are available in the revised software archive / GitHub `revision_v2/` directory. Raw GEO data, reference genomes and third-party motif databases are not redistributed here.

GitHub: https://github.com/myming819/5hmC2Stage
Previous data release: https://doi.org/10.5281/zenodo.21373461
Previous software release: https://doi.org/10.5281/zenodo.21371456
