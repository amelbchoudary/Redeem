                                                                        ##### MULTIVI TRAINING SCRIPT ######
## STEP 0: Imports
import argparse
import inspect
import json
import time
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg") # allows matplotlib to save plots without graphical display
import matplotlib.pyplot as plt
import muon as mu
import numpy as np
import pandas as pd
import rich.pretty  # scvi's summary printing needs this submodule loaded
import scvi
import torch

## STEP 1 : PATHS 
BASE = Path("/beegfs/scratch/ric.aiuti/ric.aiuti/AmelAnalyses/Redeem/Methods/multivi")
INPUT = BASE / "results" / "redeem_multivi_input.h5mu"

## STEP 2 : COMMAND LINE OPTIONS(allow me to modify settings from SLURM w/o editing python file
# These are the words typed after the script name (the sbatch file passes them on).
# Each has a default that is used if nothing is typed.
p = argparse.ArgumentParser()
p.add_argument("--max_epochs", type=int, default=500)                          # maximum passes through the cells
p.add_argument("--n_latent", type=int, default=None, help="default: scvi-tools default")   # size of the cell summary (None = library default)
p.add_argument("--run_name", default=None)  # name of the results folder                                                    # read what was actually typed
p.add_argument("--num_workers", type=int, default=0,
               help="data-loading worker processes (0 = main process only)")   # helpers that load data for the GPU
args = p.parse_args()     
## STEP 3: Results folder
run_name = args.run_name or f"multivi_{args.batch_key}"
out = BASE / "results" / run_name
out.mkdir(parents=True, exist_ok=True)    # create the results folder; no error if it exists
 
# STEP 4: Settings and a look at the machine
scvi.settings.seed = 0                         # fixed random seed: a rerun gives (nearly) the same result
scvi.settings.dl_num_workers = args.num_workers   # how many helpers load data for the GPU

torch.set_float32_matmul_precision("high")     # lets the GPU use a faster way of multiplying numbers
print("scvi-tools", scvi.__version__, "| torch", torch.__version__)   # versions go into the log 
print("CUDA available:", torch.cuda.is_available())                  
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("WARNING: no GPU visible; training will be very slow.")

## STEP 5 : Load the data 
t0 = time.time()         # start a stopwatch
mdata = mu.read_h5mu(INPUT)   # read the whole file into memory
print(f"loaded {INPUT.name} in {time.time() - t0:.0f} s")
print(mdata)
 
##  STEP 6: Register the data with MultiVI 
# Tells MultiVI WHERE things are 
scvi.model.MULTIVI.setup_mudata(
    mdata,
    modalities={
        "rna_layer": "rna",
        "atac_layer": "atac"
    },
    batch_key=None,
    categorical_covariate_keys=["donor"]
)
 
## STEP 7: Build the model
kwargs = dict(
    n_genes=mdata.mod["rna"].n_vars,
    n_regions=mdata.mod["atac"].n_vars,
    gene_likelihood="nb", #negaative binomial
)
if args.n_latent is not None:
    kwargs["n_latent"] = args.n_latent
model = scvi.model.MULTIVI(mdata, **kwargs)
print(model)
n_params = sum(p.numel() for p in model.module.parameters())  # count the numbers the network can adjust
print(f"trainable parameters: {n_params:,}")

print("train() signature:", inspect.signature(model.train))  # prints every training setting and its default
 
## STEP 8 : Train
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()    # start counting GPU memory use from zero
t0 = time.time()                            # stopwatch for training only
model.train(max_epochs=args.max_epochs)     # THE ACTUAL LEARNING: up to max_epochs passes through the cells;
                                            # all other settings use the library defaults
elapsed = time.time() - t0                  # seconds spent training


## STEP 9: Report how the training went
history = model.history    # the table of scores the model recorded after each epoch
n_epochs = int(len(history["elbo_train"])) if "elbo_train" in history else args.max_epochs   # how many epochs really ran (early stopping can end sooner)
print(f"\nTRAINING DONE: {n_epochs} epochs in {elapsed:.0f} s -> {elapsed / max(n_epochs, 1):.1f} s per epoch")
if torch.cuda.is_available():
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

# STEP 1O : save
model.save(out / "model", overwrite=True)      # the trained network, so it can be reloaded later without retraining
latent = model.get_latent_representation()     # THE RESULT
np.save(out / "latent.npy", latent)            # save it as a numpy file
pd.Series(mdata.obs_names, name="obs_name").to_csv(out / "obs_names.csv", index=False)   # the cell names IN THE SAME ORDER, so I know which row is which cell
print("latent shape:", latent.shape)           


# STEP 10b: save the training history as csv files (to replot )
try:
    for k, v in history.items():
        v.to_csv(out / f"history_{k}.csv")
except Exception as e:
    print("could not save history:", e)

# STEP 11: Training curves (best effort) 
# Plots how the scores changed over the epochs. Inside "try" so that a plotting
# problem cannot stop the script after everything important is already saved.
try:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["elbo", "reconstruction_loss"]):    # one panel per score
        for split in ["train", "validation"]:                     # cells used for learning vs held out cells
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
 
# STEP 12: Settings file 
# Records what this run was, so that months later I know how the result was made.
json.dump(
    {**vars(args), "scvi_version": scvi.__version__, "epochs_trained": n_epochs,   # **vars(args) copies all the command-line options
     "seconds_total": round(elapsed), "n_cells": int(mdata.n_obs),
     "n_genes": int(kwargs["n_genes"]), "n_regions": int(kwargs["n_regions"]),
     "n_parameters": int(n_params)},
    open(out / "run_config.json", "w"), indent=2)
print("Done:", out)    # the last line: if I see it in the log, the script finished