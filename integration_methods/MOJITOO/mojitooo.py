import argparse
import json
import resource
import time
import warnings
from importlib import metadata
from pathlib import Path
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from scipy import stats
from statsmodels.stats.multitest import multipletests
from typing import Iterable, List, Union, Optional, Set, Tuple, TypeVar
from collections import Counter
from anndata import AnnData
from mudata import MuData
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import mojitoo
import mudata as md
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

# Command-line settings (defaults reproduce the original run: all components)
#   python mojitooo.py --rna_dims var95 --atac_dims var95 --run_name mojitoo_var95
p = argparse.ArgumentParser()
p.add_argument("--rna_dims", default="all",
               help='"all", an integer, or "varXX" = components explaining XX%% of the variance of the computed components')
p.add_argument("--atac_dims", default="all", help="same as --rna_dims")
p.add_argument("--run_name", default="mojitoo_harmony_81k", help="output folder in MOJITOO/results")
args = p.parse_args()

# Defining PATHS
BASE = Path("/beegfs/scratch/ric.aiuti/ric.aiuti/AmelAnalyses/Redeem/Methods/MOJITOO/results") / args.run_name
INPUT = Path("/beegfs/scratch/ric.aiuti/ric.aiuti/AmelAnalyses/Redeem/notebook_objs/wnn_joint_annotated_sankaran_only.h5mu")
RNA_KEY = "X_pca_harmony"
ATAC_KEY = "X_pca_harmony"
REDUCTION_NAME = "X_mojitoo"

# Matches the defaults in your reference function.
FDR_METHOD = "fdr_bh"
CORR_PVAL = 0.05


def n_dims(setting, var):
    """Number of leading components to keep.
    setting: "all", an integer, or "varXX" -> smallest k whose components explain XX% of the
    variance of all COMPUTED components (not of the total gene/peak variance)."""
    if setting == "all":
        return len(var)
    if setting.startswith("var"):
        frac = int(setting[3:]) / 100
        cum = np.cumsum(var) / var.sum()     # ends at 1.0, so the target is always reached
        return int(np.searchsorted(cum, frac) + 1)
    k = int(setting)
    if not 1 <= k <= len(var):
        raise ValueError(f"dims must be between 1 and {len(var)}, got {k}")
    return k


# Step 2 : Defining mojitoo, will be called from main()
# definining mojitoo 
def integrate_two_modalities(rna, atac):
    """Return integrated cell embedding and per-component diagnostics."""
    if rna.shape[0] != atac.shape[0]:
        raise ValueError("RNA and ATAC need the same number of aligned cells")
    if rna.shape[0] < 3:
        raise ValueError("At least three paired cells are required")
    if not (np.isfinite(rna).all() and np.isfinite(atac).all()):
        raise ValueError("RNA/ATAC embeddings contain NaN or infinite values")

    #  select all reduced components, just as an empty dims_list does.
    rna_cols = list(range(rna.shape[1]))
    atac_cols = list(range(atac.shape[1]))
    rna_redu = rna[:, rna_cols]
    atac_redu = atac[:, atac_cols]
    print(f"RNA columns used: {len(rna_cols)} | ATAC columns used: {len(atac_cols)}")
        

# CCA fit, then transform both modalities to canonical scores.
    n_components = min(rna_redu.shape[1], atac_redu.shape[1], rna_redu.shape[0] - 1)
    if n_components < 1:
        raise ValueError("No dimensions are available for CCA")
    print(f"Fitting CCA with {n_components} candidate components...")
    cca = CCA(n_components=n_components)  # same sklearn defaults as reference
    cca.fit(rna_redu, atac_redu)
    rna_cc, atac_cc = cca.transform(rna_redu, atac_redu)

#  Pearson test on paired canonical components; BH correction.
    corr = np.empty(n_components)
    pvals = np.empty(n_components)
    for j in range(n_components):
        if np.std(rna_cc[:, j]) == 0 or np.std(atac_cc[:, j]) == 0:
            corr[j], pvals[j] = np.nan, 1.0
        else:
            result = stats.pearsonr(rna_cc[:, j], atac_cc[:, j])
            corr[j], pvals[j] = result.statistic, result.pvalue
            if not np.isfinite(pvals[j]):
                corr[j], pvals[j] = np.nan, 1.0

    keep, pvals_adj, _, _ = multipletests(
        pvals, alpha=CORR_PVAL, method=FDR_METHOD
    )
    print(f"1 round cc: {int(keep.sum())} / {n_components} retained")
    if not keep.any():
        raise RuntimeError("No significant canonical components were retained")

    # exactly as in the original two-modality function.
    mojitoo_embedding = rna_cc[:, keep] + atac_cc[:, keep]

    component_table = pd.DataFrame({
        "CC": np.arange(1, n_components + 1),
        "pearson_r": corr,
        "p_value": pvals,
        "p_value_fdr": pvals_adj,
        "retained": keep,
    })
    return mojitoo_embedding, component_table


def main(): # main reads input file, match cells, calls MOJITOO and saves results
    start = time.perf_counter()
    BASE.mkdir(parents=True, exist_ok=True)

    # STEP 1: read RNA and ATAC reductions from the h5mu file.
    # Use the INTERSECTION of cell names, ordered as in RNA, so rows match.
    mdata = md.read_h5mu(INPUT, backed="r")
    try:
        for modality, key in [("rna", RNA_KEY), ("atac", ATAC_KEY)]:
            if modality not in mdata.mod:
                raise KeyError(f"Modality {modality!r} missing in input file")
            if key not in mdata.mod[modality].obsm:
                raise KeyError(f"{key!r} missing in mdata.mod[{modality!r}].obsm")
# STEP 2 : cell names of each modality; keep the cells found in both, in the order of the RNA table
        rna_cells = pd.Index(mdata.mod["rna"].obs_names) #extract cell identifiers from both modalities, finding common cella
        atac_cells = pd.Index(mdata.mod["atac"].obs_names)
        if not rna_cells.is_unique or not atac_cells.is_unique:
            raise ValueError("Cell IDs must be unique within each modality")
        cells = rna_cells[rna_cells.isin(atac_cells)]
        if len(cells) == 0:
            raise ValueError("No overlapping cell IDs between RNA and ATAC")
# # STEP 3: load the two tables, then reorder their rows by cell NAME so row i is the same cell in both
        rna_all = np.asarray(mdata.mod["rna"].obsm[RNA_KEY]) # loads harmony embeddings
        atac_all = np.asarray(mdata.mod["atac"].obsm[ATAC_KEY])
        rna = rna_all[rna_cells.get_indexer(cells), :]
        atac = atac_all[atac_cells.get_indexer(cells), :]
        # variance per component, used to pick how many leading components to keep
        rna_var = np.asarray(mdata.mod["rna"].uns["pca"]["variance_ratio"])
        atac_var = np.asarray(mdata.mod["atac"].uns["lsi"]["stdev"]) ** 2
        k_rna, k_atac = n_dims(args.rna_dims, rna_var), n_dims(args.atac_dims, atac_var)
        assert len(rna_var) == rna.shape[1] and len(atac_var) == atac.shape[1]
        # components are ordered by variance (Harmony keeps the order) -> keep the first k
        rna, atac = rna[:, :k_rna], atac[:, :k_atac]
    finally:
        mdata.file.close()

    print(f"Shared cells: {len(cells)} , RNA: {rna.shape} , ATAC: {atac.shape}")
    print(f"Excluded RNA-only cells: {len(rna_cells) - len(cells)}")
    print(f"Excluded ATAC-only cells: {len(atac_cells) - len(cells)}")
#  STEPS 4-7: run the method (the function above)
    embedding, diagnostics = integrate_two_modalities(rna, atac)

    # STEP 7: save the integrated embedding with cell barcodes and QC stats.
# STEP 8: save. A small file holding only the cell names, the shared table and the settings
    out = AnnData(obs=pd.DataFrame(index=cells.copy()))
    out.obsm[REDUCTION_NAME] = embedding
    out.uns["mojitoo_settings"] = {
        "rna_reduction": RNA_KEY,
        "atac_reduction": ATAC_KEY,
        "rna_dims_setting": args.rna_dims,
        "rna_dims_used": int(k_rna),
        "atac_dims_setting": args.atac_dims,
        "atac_dims_used": int(k_atac),
        "fdr_method": FDR_METHOD,
        "corr_pval": CORR_PVAL,
        "n_retained_components": int(embedding.shape[1]),
    }
    out.write_h5ad(BASE / "mojitoo_embedding.h5ad")
    diagnostics.to_csv(BASE / "mojitoo_components.csv", index=False)

    print(f"Final embedding: {embedding.shape}")
    print(f"Saved: {BASE / 'mojitoo_embedding.h5ad'}")
    print(f"Saved: {BASE / 'mojitoo_components.csv'}")
    print(f"Elapsed time: {time.perf_counter() - start:.1f} seconds")



if __name__ == "__main__":
    main()

    