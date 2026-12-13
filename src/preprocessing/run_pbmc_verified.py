"""Resolve the two archived PBMC promoter inputs and start the existing experiment batch."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


COLUMNS = ['mC_B', 'mC_Monocytes', 'mC_NK', 'mC_T_naive', 'mC_T_reg']


def gene_ids(series):
    return series.astype('string').str.strip().str.replace(r'\..*$', '', regex=True)


def promoter(path):
    df = pd.read_csv(path, usecols=['gene_id', *COLUMNS])
    df['gene_id'] = gene_ids(df.gene_id)
    df = df.dropna(subset=['gene_id']).loc[lambda v: v.gene_id.ne('')]
    df[COLUMNS] = df[COLUMNS].apply(pd.to_numeric, errors='raise')
    df = df.drop_duplicates()
    if df.gene_id.duplicated().any():
        raise ValueError(f'Conflicting duplicate gene IDs: {path}')
    return df.set_index('gene_id')[COLUMNS]


def equivalent(a, b):
    genes = a.index.union(b.index)
    return np.allclose(a.reindex(genes), b.reindex(genes), rtol=1e-6, atol=1e-6, equal_nan=True)


def select(root):
    base = root/'data/data_out/PBMC_CPG_ALL_UNION'
    paths = [base/'PBMC_gene_promoter_5mC.csv', base/'PBMC_gene_promoter_5mC_11celltypes.csv']
    frames = [promoter(path) for path in paths]
    if equivalent(*frames):
        print('Both promoter files agree by gene for all five PBMC types.', flush=True)
        return paths[0]

    ref = root/'sequence_output/PBMC_CPG_ALL_UNION/cpg_with_gene_and_promoter_5mC.csv'
    print('Comparing promoters with archived CpG-to-gene values:', ref, flush=True)
    disagreements = np.zeros((2,len(COLUMNS)), dtype='int64')
    evidence = np.zeros(len(COLUMNS), dtype='int64')
    for chunk in pd.read_csv(ref, usecols=['gene_id', *COLUMNS], chunksize=50000):
        chunk['gene_id'] = gene_ids(chunk.gene_id)
        chunk = chunk.dropna(subset=['gene_id']).loc[lambda v: v.gene_id.ne('')].drop_duplicates()
        truth = chunk[COLUMNS].apply(pd.to_numeric, errors='raise').to_numpy(float)
        measured = np.isfinite(truth)
        evidence += measured.sum(axis=0)
        for i, frame in enumerate(frames):
            pred = frame.reindex(chunk.gene_id).to_numpy(float)
            disagreements[i] += (measured & ~np.isclose(truth, pred, rtol=1e-6, atol=1e-6)).sum(axis=0)
    for path, counts in zip(paths, disagreements):
        print(path.name, 'discordant measured entries:', dict(zip(COLUMNS, map(int, counts))), flush=True)
    matches = np.flatnonzero((disagreements==0).all(axis=1))
    if (evidence > 0).all() and len(matches) == 1:
        return paths[int(matches[0])]
    if len(matches) == 2:
        gene_file = base/'ALL_cells_union_CpG_long_table_with_gene.csv'
        genes = gene_ids(pd.read_csv(gene_file,usecols=['gene_id']).gene_id).dropna().unique()
        if len(genes) and equivalent(*(frame.reindex(genes) for frame in frames)):
            print('Both files agree for all genes in the PBMC site annotation.', flush=True)
            return paths[0]
    raise ValueError('The available promoter records cannot distinguish one consistent input. '
                     'Send the two discordance lines and the final error.')


if __name__ == '__main__':
    root = Path.cwd()
    launcher = root/'recover_pbmc_and_run.py'
    if not launcher.is_file():
        sys.exit(f'Run from the project directory containing {launcher.name}')
    try:
        path = select(root)
    except (ValueError, OSError, KeyError) as e:
        sys.exit(f'PROMOTER CHECK: {e}')
    print('PROMOTER:', path, flush=True)
    sys.exit(subprocess.run([sys.executable, '-u', str(launcher), '--root', str(root),
                             '--promoter', str(path), *sys.argv[1:]], cwd=root).returncode)
