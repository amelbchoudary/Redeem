import multigrate as mtg
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import muon as mu
import time
import os
import sys
import scvi
import torch
import warnings
warnings.filterwarnings("ignore")
scvi.settings.seed = 0
print("CUDA available:", torch.cuda.is_available())
# for LOGS and PATH
t_start = time.time()
base = "/beegfs/scratch/ric.aiuti/ric.aiuti/AmelAnalyses/Redeem"
outdir = f"{base}/Methods/multigrade"
outdir = f"{base}/Methods/multigrade"
resdir = f"{outdir}/results_81k"  # results folder for the 81k cells

os.makedirs(f"{outdir}/logs", exist_ok=True)
os.makedirs(resdir, exist_ok=True)


mdata = mu.read_h5mu(f"{base}/notebook_objs/wnn_joint_annotated_sankaran_only.h5mu")
rna_counts = ad.read_h5ad(f"{outdir}/rna_counts_final_cells.h5ad") # contains raw counts for RNA
rna_counts = rna_counts[mdata.mod["rna"].obs_names].copy()   # 90k -> 81k, same order as rna
rna = mdata.mod["rna"]
atac = mdata.mod["atac"]
BATCH_KEY = "donor" 


#test 
TEST = os.environ.get("MG_TEST", "0") == "1"
print("TEST MODE:", TEST)

# checking that cells match, appear in the samee exact order 
assert rna.obs_names.equals(atac.obs_names)
assert rna.obs_names.equals(rna_counts.obs_names)
assert BATCH_KEY in rna.obs.columns, f"'{BATCH_KEY}' not found in rna.obs"
#test
if TEST:
    rng = np.random.default_rng(0)
    keep = np.sort(rng.choice(rna.n_obs, size=5000, replace=False))
    rna, atac, rna_counts = rna[keep].copy(), atac[keep].copy(), rna_counts[keep].copy()
    resdir = f"{outdir}/results_test_81k"   # test outputs never overwrite the real ones
    os.makedirs(resdir, exist_ok=True)
    print("Cells per donor (test):", rna.obs[BATCH_KEY].value_counts().to_dict())

# Reuse the RNA HVGs already selected during preprocessing (2,943 genes)
hvg_genes = rna.var_names[rna.var["highly_variable"].fillna(False).astype(bool).values]
assert len(hvg_genes.difference(rna_counts.var_names)) == 0, "some HVGs missing from rna_counts"

# retrieve raw counts for those genes
adata_RNA = rna_counts[:, hvg_genes].copy()
adata_RNA.layers["counts"] = adata_RNA.X.copy()
adata_RNA.obs[BATCH_KEY] = rna.obs[BATCH_KEY].values  # safe: cell order asserted above

# Select 30,000 ATAC peaks from counts, then log-normalize as in the benchmark.
##This creates a new ATAC AnnData object using the original ATAC counts.
#We do this because your atac.X contains processed values, and we want to prepare the model's ATAC input directly from counts.
adata_ATAC = ad.AnnData(
    X=atac.layers["counts"].copy(),
    obs=atac.obs.copy(),
    var=atac.var.copy(),
)
sc.pp.highly_variable_genes(
    adata_ATAC, flavor="seurat_v3", n_top_genes=30000, batch_key=BATCH_KEY, subset=False
)
sc.pp.normalize_total(adata_ATAC, target_sum=1e4)
sc.pp.log1p(adata_ATAC)
adata_ATAC = adata_ATAC[:, adata_ATAC.var["highly_variable"].values].copy()
adata_ATAC.layers["log-norm"] = adata_ATAC.X.copy()

# It prepares a combined input object in the format expected by MultiVAE.
adata = mtg.data.organize_multimodal_anndatas(
    adatas=[[adata_RNA], [adata_ATAC]],
    layers=[["counts"], ["log-norm"]],
)

assert BATCH_KEY in adata.obs.columns, f"'{BATCH_KEY}' lost during organize step"

##In the organized input, the features are arranged with RNA first, followed by ATAC.
#Multigrate therefore needs to know where the RNA portion end
mtg.model.MultiVAE.setup_anndata(
    adata,
    categorical_covariate_keys=[BATCH_KEY],
    rna_indices_end=adata_RNA.n_vars,
)
model = mtg.model.MultiVAE(
    adata,
    losses=["nb", "mse"],
    loss_coefs={"kl": 1e-1},  # regularization of the latent distribution
)
# 0.1	Controls regularization of the learned latent distributions
# 3000	Coefficient for the model's integration-loss component
t_train = time.time()
#test 
model.train(max_epochs=5 if TEST else 200)
model.get_model_output()
print(f"Training time: {(time.time() - t_train) / 60:.1f} min")

model.save(f"{resdir}/multigrate_model", overwrite=True)
pd.DataFrame(adata.obsm["X_multigrate"], index=adata.obs_names).to_csv(f"{resdir}/Multigrate_latent.csv")
latent = pd.DataFrame(adata.obsm["X_multigrate"], index=adata.obs_names)
latent.to_csv(f"{resdir}/Multigrate_latent.csv")
rna.obs.loc[adata.obs_names, ["donor", "celltype", "celltype_hsc", "lineage_authors"]].to_csv(f"{resdir}/Multigrate_labels.csv")

print(f"Total runtime: {(time.time() - t_start) / 60:.1f} min")