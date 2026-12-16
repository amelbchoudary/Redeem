# Redeem integration benchmark

Benchmark of four methods for integrating paired single-cell RNA and ATAC data (10x Multiome) from human bone marrow, carried out for the Redeem project at SR-TIGET. The aim is to choose the joint representation used for downstream analysis (clustering, differential expression and accessibility, peak–gene links, HSC subclustering).

## Data

- 81,049 cells with published cell-type annotations (19 cell types) from the ReDeeM study (Weng et al. 2024, *Nature* 627:389–398)
- 4 donors: 2 young, 2 aged; 13 samples
- Raw and processed data are **not** included in this repository

## Methods compared

| Method | Input | How RNA and ATAC are combined | Donor correction | Output |
| --- | --- | --- | --- | --- |
| WNN (muon) | Harmony RNA PCs (51) + ATAC LSI (49) | Per-cell modality weights → weighted kNN graph | Harmony on inputs | Graph (30-dim diffusion map used for distance-based metrics) |
| MOJITOO | Same as WNN | Canonical correlation analysis | Harmony on inputs | 49-dim embedding |
| MultiVI (scvi-tools) | RNA counts + ATAC peaks | VAE; NB (RNA), Bernoulli (ATAC) | Donor covariate | 11-dim latent |
| Multigrate | RNA counts + ATAC peaks | VAE, product of experts; NB (RNA), MSE (ATAC) | Donor covariate | 16-dim latent |

## Evaluation

**Biological conservation** (Bio score = mean of 4): Leiden NMI and ARI at a fixed 19 clusters, cell-type silhouette (cASW), cLISI.

**Batch correction** (Batch score = mean of 3): graph connectivity, iLISI and BRAS. iLISI and BRAS are computed within age group (Young1 vs Young2, Aged1 vs Aged2) and averaged, so that young–aged differences are treated as biology.

**Reported, not scored**: PCR comparison and LMPP isolated-label F1; best-cluster F1 for every cell type.

**Robustness**: 1,000 random and 1,000 stratified subsamples of 20% of cells (without replacement). Embeddings and Leiden labels are fixed; metrics are recomputed on the same cells for all methods.

Metrics use `scib-metrics` and `scikit-learn`.

## Main results (all 81,049 cells)

| Method | Bio | Batch | NMI | ARI | cASW | cLISI | GC | iLISI | BRAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WNN | **0.740** | 0.803 | 0.759 | **0.627** | **0.584** | 0.990 | **0.987** | **0.747** | 0.672 |
| MOJITOO | 0.722 | 0.830 | **0.761** | 0.621 | 0.515 | 0.993 | 0.983 | 0.650 | **0.857** |
| MultiVI | 0.736 | 0.763 | 0.754 | 0.621 | 0.574 | **0.994** | 0.981 | 0.523 | 0.784 |
| Multigrate | 0.722 | **0.845** | 0.737 | 0.606 | 0.558 | 0.988 | 0.972 | 0.716 | 0.847 |

- No method is best on both scores: WNN and MultiVI conserve cell-type structure best; Multigrate and MOJITOO correct donor effects best.
- Rankings are stable across subsamples; Multigrate and MOJITOO are tied on the overall score.
- Differences concentrate in progenitors (MOJITOO best for CMP, MKP, cDC, LMPP; MultiVI for CLP, ProB). No method separates HSC from MPP.

WNN values for cASW, cLISI, iLISI and BRAS are computed on a diffusion map of its graph and are an approximation.

## Repository structure

```
integration_methods/   the four integration methods and their results
  WNN/  MOJITOO/  MultiVI/  Multigrate/
  results/tables/      summary tables (CSV)
  results/figures/     figures (PDF)
benchmarking/          benchmarking.ipynb: the evaluation (metrics, subsampling, figures)
```

## Reproducing

1. Run each integration method (`integration_methods/`) to produce its embedding; each method uses its own environment.
2. Open `benchmarking/benchmarking.ipynb` for the evaluation and figures.

Paths in the notebook and scripts point to the SR-TIGET HPC file system and need adapting.

## References

- Weng C. et al. (2024) Deciphering cell states and genealogies of human haematopoiesis. *Nature* 627:389–398.
- Hao Y. et al. (2021) Integrated analysis of multimodal single-cell data. *Cell* 184:3573–3587.
- Cheng M., Li Z., Costa I.G. (2022) MOJITOO: a fast and universal method for integration of multimodal single-cell data. *Bioinformatics* 38(Suppl 1):i282–i289.
- Ashuach T. et al. (2023) MultiVI: deep generative model for the integration of multimodal data. *Nature Methods* 20:1222–1231.
- Lotfollahi M., Litinetskaya A., Theis F.J. (2022) Multigrate: single-cell multi-omic data integration. *bioRxiv*, doi:10.1101/2022.03.16.484643.
- Luecken M.D. et al. (2022) Benchmarking atlas-level data integration in single-cell genomics. *Nature Methods* 19:41–50.
- Rautenstrauch P., Ohler U. (2025) Shortcomings of silhouette in single-cell integration benchmarking. *Nature Biotechnology*.

## Author

Amel Choudary — Master's thesis project, HCAI programme (Università degli Studi di Milano), internship at SR-TIGET, Milan.
