"""Multigrate (MultiVAE) integration of paired RNA + ATAC, donor as categorical covariate.

Input:  notebook_objs/wnn_joint_annotated_sankaran_only.h5mu   (cells, HVG selection, ATAC counts layer)
        Methods/multigrade/rna_counts_final_cells.h5ad          (raw RNA counts)
Output: Methods/multigrade/results_81k/  multigrate_model/, Multigrate_latent.csv, Multigrate_labels.csv

Paths are relative to the project root: the environment variable REDEEM_ROOT, or the current directory.
Set MG_TEST=1 for a quick test run (5,000 cells, 5 epochs, separate output folder).
"""
import os
import time
import warnings
from pathlib import Path

import anndata as ad
import multigrate as mtg
import muon as mu
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch

warnings.filterwarnings("ignore")
scvi.settings.seed = 0
print("CUDA available:", torch.cuda.is_available())
t_start = time.time()

# ------------------------------------------------------------------ paths
ROOT = Path(os.environ.get("REDEEM_ROOT", ".")).resolve()
outdir = ROOT / "Methods" / "multigrade"
resdir = outdir / "results_81k"          # results for the 81k cells
BATCH_KEY = "donor"
TEST = os.environ.get("MG_TEST", "0") == "1"
print("TEST MODE:", TEST)
if TEST:
    resdir = outdir / "results_test_81k"  # test outputs never overwrite the real ones
resdir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ data
mdata = mu.read_h5mu(ROOT / "notebook_objs" / "wnn_joint_annotated_sankaran_only.h5mu")
rna_counts = ad.read_h5ad(outdir / "rna_counts_final_cells.h5ad")  # raw RNA counts
rna_counts = rna_counts[mdata.mod["rna"].obs_names].copy()         # 90k -> 81k cells, same order as rna
rna = mdata.mod["rna"]
atac = mdata.mod["atac"]

# cells must match and be in the same order in all three objects
assert rna.obs_names.equals(atac.obs_names)
assert rna.obs_names.equals(rna_counts.obs_names)
assert BATCH_KEY in rna.obs.columns, f"'{BATCH_KEY}' not found in rna.obs"

if TEST:
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(rna.n_obs, size=5000, replace=False))
    rna, atac, rna_counts = rna[keep].copy(), atac[keep].copy(), rna_counts[keep].copy()
    print("Cells per donor (test):", rna.obs[BATCH_KEY].value_counts().to_dict())

# RNA: the HVGs already selected during preprocessing (2,943 genes), raw counts
hvg_genes = rna.var_names[rna.var["highly_variable"].fillna(False).astype(bool).values]
assert len(hvg_genes.difference(rna_counts.var_names)) == 0, "some HVGs missing from rna_counts"
adata_RNA = rna_counts[:, hvg_genes].copy()
adata_RNA.layers["counts"] = adata_RNA.X.copy()
adata_RNA.obs[BATCH_KEY] = rna.obs[BATCH_KEY].values  # safe: cell order asserted above

# ATAC: start from the raw counts layer (atac.X holds processed values), select 30,000 peaks, log-normalize
adata_ATAC = ad.AnnData(X=atac.layers["counts"].copy(), obs=atac.obs.copy(), var=atac.var.copy())
sc.pp.highly_variable_genes(adata_ATAC, flavor="seurat_v3", n_top_genes=30000, batch_key=BATCH_KEY, subset=False)
sc.pp.normalize_total(adata_ATAC, target_sum=1e4)
sc.pp.log1p(adata_ATAC)
adata_ATAC = adata_ATAC[:, adata_ATAC.var["highly_variable"].values].copy()
adata_ATAC.layers["log-norm"] = adata_ATAC.X.copy()

# combined input in the format expected by MultiVAE (RNA features first, then ATAC)
adata = mtg.data.organize_multimodal_anndatas(
    adatas=[[adata_RNA], [adata_ATAC]],
    layers=[["counts"], ["log-norm"]],
)
assert BATCH_KEY in adata.obs.columns, f"'{BATCH_KEY}' lost during organize step"

# ------------------------------------------------------------------ model
mtg.model.MultiVAE.setup_anndata(
    adata,
    categorical_covariate_keys=[BATCH_KEY],
    rna_indices_end=adata_RNA.n_vars,      # where the RNA features end
)
model = mtg.model.MultiVAE(
    adata,
    losses=["nb", "mse"],                  # negative binomial for RNA counts, MSE for log-normalized ATAC
    loss_coefs={"kl": 1e-1},               # weight of the KL regularization of the latent distribution
)

t_train = time.time()
model.train(max_epochs=5 if TEST else 200)
model.get_model_output()
print(f"Training time: {(time.time() - t_train) / 60:.1f} min")

# ------------------------------------------------------------------ save
model.save(str(resdir / "multigrate_model"), overwrite=True)
latent = pd.DataFrame(adata.obsm["X_multigrate"], index=adata.obs_names)
latent.to_csv(resdir / "Multigrate_latent.csv")
rna.obs.loc[adata.obs_names, ["donor", "celltype", "celltype_hsc", "lineage_authors"]].to_csv(resdir / "Multigrate_labels.csv")

print(f"Total runtime: {(time.time() - t_start) / 60:.1f} min")
