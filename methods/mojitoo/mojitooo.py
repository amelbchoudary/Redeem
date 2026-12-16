"""MOJITOO integration of paired RNA + ATAC reductions (CCA on Harmony-corrected PCs).

Input:  notebook_objs/wnn_joint_annotated_sankaran_only.h5mu
        (rna.obsm["X_pca_harmony"], atac.obsm["X_pca_harmony"])
Output: Methods/MOJITOO/results/<run_name>/mojitoo_embedding.h5ad  (obsm["X_mojitoo"])
        Methods/MOJITOO/results/<run_name>/mojitoo_components.csv  (per-component correlation and FDR)

Paths are relative to the project root: the environment variable REDEEM_ROOT, or the current directory.

Usage:
    python mojitooo.py                                   # all components (the run used in the benchmark)
    python mojitooo.py --rna_dims var95 --atac_dims var95 --run_name mojitoo_var95
"""
import argparse
import os
import time
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats
from sklearn.cross_decomposition import CCA
from statsmodels.stats.multitest import multipletests

# ------------------------------------------------------------------ command-line settings
p = argparse.ArgumentParser()
p.add_argument("--rna_dims", default="all",
               help='"all", an integer, or "varXX" = components explaining XX%% of the variance of the computed components')
p.add_argument("--atac_dims", default="all", help="same as --rna_dims")
p.add_argument("--run_name", default="mojitoo_harmony_81k", help="output folder in Methods/MOJITOO/results")
args = p.parse_args()

# ------------------------------------------------------------------ paths and settings
ROOT = Path(os.environ.get("REDEEM_ROOT", ".")).resolve()
INPUT = ROOT / "notebook_objs" / "wnn_joint_annotated_sankaran_only.h5mu"
BASE = ROOT / "Methods" / "MOJITOO" / "results" / args.run_name
RNA_KEY = "X_pca_harmony"
ATAC_KEY = "X_pca_harmony"
REDUCTION_NAME = "X_mojitoo"

# same defaults as the original MOJITOO implementation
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


def integrate_two_modalities(rna, atac):
    """MOJITOO for two modalities: CCA, keep canonical components with a significant RNA-ATAC correlation
    (Pearson, BH-corrected), embedding = RNA scores + ATAC scores of the kept components.
    Returns the cell embedding and a per-component diagnostics table."""
    if rna.shape[0] != atac.shape[0]:
        raise ValueError("RNA and ATAC need the same number of aligned cells")
    if rna.shape[0] < 3:
        raise ValueError("At least three paired cells are required")
    if not (np.isfinite(rna).all() and np.isfinite(atac).all()):
        raise ValueError("RNA/ATAC embeddings contain NaN or infinite values")
    print(f"RNA columns used: {rna.shape[1]} | ATAC columns used: {atac.shape[1]}")

    # CCA fit, then transform both modalities to canonical scores
    n_components = min(rna.shape[1], atac.shape[1], rna.shape[0] - 1)
    if n_components < 1:
        raise ValueError("No dimensions are available for CCA")
    print(f"Fitting CCA with {n_components} candidate components...")
    cca = CCA(n_components=n_components)  # sklearn defaults, as in the original implementation
    cca.fit(rna, atac)
    rna_cc, atac_cc = cca.transform(rna, atac)

    # Pearson test on each pair of canonical components; BH correction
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

    keep, pvals_adj, _, _ = multipletests(pvals, alpha=CORR_PVAL, method=FDR_METHOD)
    print(f"1 round cc: {int(keep.sum())} / {n_components} retained")
    if not keep.any():
        raise RuntimeError("No significant canonical components were retained")

    embedding = rna_cc[:, keep] + atac_cc[:, keep]
    component_table = pd.DataFrame({
        "CC": np.arange(1, n_components + 1),
        "pearson_r": corr,
        "p_value": pvals,
        "p_value_fdr": pvals_adj,
        "retained": keep,
    })
    return embedding, component_table


def main():
    start = time.perf_counter()
    BASE.mkdir(parents=True, exist_ok=True)

    # Step 1: read the RNA and ATAC reductions (backed mode: count matrices are not loaded)
    mdata = md.read_h5mu(INPUT, backed="r")
    try:
        for modality, key in [("rna", RNA_KEY), ("atac", ATAC_KEY)]:
            if modality not in mdata.mod:
                raise KeyError(f"Modality {modality!r} missing in input file")
            if key not in mdata.mod[modality].obsm:
                raise KeyError(f"{key!r} missing in mdata.mod[{modality!r}].obsm")

        # Step 2: keep the cells found in both modalities, in RNA order
        rna_cells = pd.Index(mdata.mod["rna"].obs_names)
        atac_cells = pd.Index(mdata.mod["atac"].obs_names)
        if not rna_cells.is_unique or not atac_cells.is_unique:
            raise ValueError("Cell IDs must be unique within each modality")
        cells = rna_cells[rna_cells.isin(atac_cells)]
        if len(cells) == 0:
            raise ValueError("No overlapping cell IDs between RNA and ATAC")

        # Step 3: load both reductions and reorder rows by cell name, so row i is the same cell in both
        rna_all = np.asarray(mdata.mod["rna"].obsm[RNA_KEY])
        atac_all = np.asarray(mdata.mod["atac"].obsm[ATAC_KEY])
        rna = rna_all[rna_cells.get_indexer(cells), :]
        atac = atac_all[atac_cells.get_indexer(cells), :]

        # Step 4: number of leading components to keep (components are ordered by variance; Harmony keeps the order)
        rna_var = np.asarray(mdata.mod["rna"].uns["pca"]["variance_ratio"])
        atac_var = np.asarray(mdata.mod["atac"].uns["lsi"]["stdev"]) ** 2
        assert len(rna_var) == rna.shape[1] and len(atac_var) == atac.shape[1]
        k_rna, k_atac = n_dims(args.rna_dims, rna_var), n_dims(args.atac_dims, atac_var)
        rna, atac = rna[:, :k_rna], atac[:, :k_atac]
    finally:
        mdata.file.close()

    print(f"Shared cells: {len(cells)} , RNA: {rna.shape} , ATAC: {atac.shape}")
    print(f"Excluded RNA-only cells: {len(rna_cells) - len(cells)}")
    print(f"Excluded ATAC-only cells: {len(atac_cells) - len(cells)}")

    # Step 5: run MOJITOO
    embedding, diagnostics = integrate_two_modalities(rna, atac)

    # Step 6: save a small file with only the cell names, the embedding and the settings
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
