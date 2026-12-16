"""MultiVI training on paired RNA + ATAC counts, donor as categorical covariate.

Input:  Methods/multivi/results/redeem_multivi_input.h5mu
Output: Methods/multivi/results/<run_name>/  model/, latent.npy, obs_names.csv, history_*.csv,
        training_curves.png, run_config.json

Paths are relative to the project root: the environment variable REDEEM_ROOT, or the current directory.

Usage (the benchmark used the default latent size):
    python train_multi.py --run_name multivi_full
"""
import argparse
import inspect
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots without a display
import matplotlib.pyplot as plt
import muon as mu
import numpy as np
import pandas as pd
import rich.pretty  # noqa: F401  (scvi's summary printing needs this submodule loaded)
import scvi
import torch

# ------------------------------------------------------------------ paths
ROOT = Path(os.environ.get("REDEEM_ROOT", ".")).resolve()
BASE = ROOT / "Methods" / "multivi"
INPUT = BASE / "results" / "redeem_multivi_input.h5mu"

# ------------------------------------------------------------------ command-line options
p = argparse.ArgumentParser()
p.add_argument("--max_epochs", type=int, default=500, help="maximum number of epochs (early stopping can end sooner)")
p.add_argument("--n_latent", type=int, default=None, help="latent dimensions (default: scvi-tools default)")
p.add_argument("--run_name", default="multivi", help="name of the results folder")
p.add_argument("--num_workers", type=int, default=0, help="data-loading worker processes (0 = main process only)")
args = p.parse_args()

out = BASE / "results" / args.run_name
out.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ settings and hardware
scvi.settings.seed = 0
scvi.settings.dl_num_workers = args.num_workers
torch.set_float32_matmul_precision("high")
print("scvi-tools", scvi.__version__, "| torch", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU visible; training will be very slow.")

# ------------------------------------------------------------------ data
t0 = time.time()
mdata = mu.read_h5mu(INPUT)
print(f"loaded {INPUT.name} in {time.time() - t0:.0f} s")
print(mdata)

scvi.model.MULTIVI.setup_mudata(
    mdata,
    modalities={"rna_layer": "rna", "atac_layer": "atac"},
    batch_key=None,
    categorical_covariate_keys=["donor"],
)

# ------------------------------------------------------------------ model
kwargs = dict(
    n_genes=mdata.mod["rna"].n_vars,
    n_regions=mdata.mod["atac"].n_vars,
    gene_likelihood="nb",  # negative binomial
)
if args.n_latent is not None:
    kwargs["n_latent"] = args.n_latent
model = scvi.model.MULTIVI(mdata, **kwargs)
print(model)
n_params = sum(p.numel() for p in model.module.parameters())
print(f"trainable parameters: {n_params:,}")
print("train() signature:", inspect.signature(model.train))  # every training setting and its default

# ------------------------------------------------------------------ train (all settings except max_epochs: library defaults)
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
t0 = time.time()
model.train(max_epochs=args.max_epochs)
elapsed = time.time() - t0

history = model.history
n_epochs = int(len(history["elbo_train"])) if "elbo_train" in history else args.max_epochs
print(f"\nTRAINING DONE: {n_epochs} epochs in {elapsed:.0f} s -> {elapsed / max(n_epochs, 1):.1f} s per epoch")
if torch.cuda.is_available():
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

# ------------------------------------------------------------------ save
model.save(out / "model", overwrite=True)
latent = model.get_latent_representation()
np.save(out / "latent.npy", latent)
pd.Series(mdata.obs_names, name="obs_name").to_csv(out / "obs_names.csv", index=False)  # row order of latent.npy
print("latent shape:", latent.shape)

try:
    for k, v in history.items():
        v.to_csv(out / f"history_{k}.csv")
except Exception as e:
    print("could not save history:", e)

# training curves (best effort: a plotting problem must not stop the script after the results are saved)
try:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["elbo", "reconstruction_loss"]):
        for split in ["train", "validation"]:
            k = f"{key}_{split}"
            if k in history:
                ax.plot(history[k].index, history[k].values.ravel(), label=split)
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
except Exception as e:
    print("could not plot training curves:", e)

# record how this run was made
with open(out / "run_config.json", "w") as f:
    json.dump({**vars(args), "scvi_version": scvi.__version__, "epochs_trained": n_epochs,
               "seconds_total": round(elapsed), "n_cells": int(mdata.n_obs),
               "n_genes": int(kwargs["n_genes"]), "n_regions": int(kwargs["n_regions"]),
               "n_parameters": int(n_params)}, f, indent=2)
print("Done:", out)
