# Benchmarking single-cell multi-omic integration methods

Benchmark of four methods for integrating paired single-cell RNA and ATAC data (10x Multiome) from healthy donors in the ReDeeM dataset (Weng et al. 2024, *Nature* 627:389–398, [doi:10.1038/s41586-024-07066-z](https://doi.org/10.1038/s41586-024-07066-z)), carried out as a part of my master thesis at SR-TIGET. The aim is to compare and benchmark WNN, MOJITOO, MultiVI and Multigrate on how well each preserves cell-type structure and removes donor effects.
The data consistsof BMMC, HSPC and HSC cells.
## Overview

| | |
| --- | --- |
| **Data** | 81,049 cells, 4 healthy donors (2 young, 2 aged), paired RNA + ATAC |
| **Ground truth** | 19 cell types annotated in the ReDeeM paper |
| **Methods** | WNN, MOJITOO, MultiVI, Multigrate |
| **Evaluation** | 4 biological conservation metrics, 3 batch correction metrics |
| **Robustness** | 1,000 random + 1,000 stratified subsamples of 20% of the cells |

Raw and processed data are **not** included in this repository.

## Methods compared

| Method | Input | How RNA and ATAC are combined | Donor correction | Output |
| --- | --- | --- | --- | --- |
| **WNN** (muon) | Harmony RNA PCs (51) + ATAC LSI (49) | Per-cell modality weights, weighted kNN graph | Harmony on inputs | Graph (30-dim diffusion map for distance-based metrics) |
| **MOJITOO** | Same as WNN | Canonical correlation analysis (CCA) | Harmony on inputs | 49-dim embedding |
| **MultiVI** (scvi-tools) | RNA counts + ATAC peaks | Variational autoencoder; negative binomial (RNA), Bernoulli (ATAC) | Donor covariate | 11-dim latent |
| **Multigrate** | RNA counts + ATAC peaks | Variational autoencoder, product of experts; negative binomial (RNA), MSE (ATAC) | Donor covariate | 16-dim latent |

## Evaluation metrics

**Biological conservation** (Bio score = mean of 4)

| Metric | What it measures |
| --- | --- |
| Leiden NMI (19 clusters) | How much a cell's cluster tells us about its cell type |
| Leiden ARI (19 clusters) | Whether pairs of cells are grouped the same way as their true types |
| cASW | Whether cell types are compact and well separated (cell-type silhouette) |
| cLISI | How pure each cell's local neighbourhood is |

**Batch correction** (Batch score = mean of 3; iLISI and BRAS are computed within age group)

| Metric | What it measures |
| --- | --- |
| Graph connectivity | Whether cells of one type stay connected in the neighbour graph |
| iLISI | How many donors are mixed in each cell's neighbourhood |
| BRAS | Whether donors are still separated within a cell type |

**Reported, not scored:** PCR comparison (donor variance before vs after integration), LMPP isolated-label F1, and best-cluster F1 for each of the 19 cell types.

**Aggregate scores:** Bio = mean of the 4 biological metrics, Batch = mean of the 3 batch metrics, Overall = 0.6 × Bio + 0.4 × Batch. iLISI and BRAS are computed within each age group (Young1 vs Young2, Aged1 vs Aged2) and averaged, so that differences between young and aged donors are treated as biology and not as a batch effect.

**Robustness:** cells are drawn without replacement, so this is subsampling and not bootstrapping. Embeddings and Leiden labels are computed once on all cells and metrics are recomputed on the same cells for all four methods.

Metrics are computed with `scib-metrics` and `scikit-learn`.

## Main results (all 81,049 cells)

| Method | Bio | Batch | NMI | ARI | cASW | cLISI | GC | iLISI | BRAS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WNN | **0.740** | 0.803 | 0.759 | **0.627** | **0.584** | 0.990 | **0.987** | **0.747** | 0.672 |
| MOJITOO | 0.722 | 0.830 | **0.761** | 0.621 | 0.515 | 0.993 | 0.983 | 0.650 | **0.857** |
| MultiVI | 0.736 | 0.763 | 0.754 | 0.621 | 0.574 | **0.994** | 0.981 | 0.523 | 0.784 |
| Multigrate | 0.722 | **0.845** | 0.737 | 0.606 | 0.558 | 0.988 | 0.972 | 0.716 | 0.847 |

GC = graph connectivity. WNN values for cASW, cLISI, iLISI and BRAS are computed on a diffusion map of its graph and are an approximation.

**Main findings**

- No method is best on both scores. WNN and MultiVI conserve cell-type structure best; Multigrate and MOJITOO remove donor effects best.
- The metric decides the winner: local versus global separation (cLISI vs cASW) and neighbourhood versus within-type donor mixing (iLISI vs BRAS) rank the methods differently.
- Rankings are stable across subsamples; Multigrate and MOJITOO are tied on the overall score.
- Differences concentrate in small progenitor types (MOJITOO is best for CMP and MKP, MultiVI for CLP and ProB), and no method cleanly separates HSC from MPP.

## Repository structure

```
methods/        the four integration methods and their results
  WNN/  MOJITOO/  MultiVI/  Multigrate/
benchmarking/
```


## Limitations

- One dataset with four donors; results may not hold for other donors or tissues.
- The methods produce embeddings of different sizes (11–49 dimensions), which affects distance-based metrics such as cASW and BRAS.
- Reference labels are broad (19 types), so the clustering-based metrics have a ceiling.

## References

- Weng C. et al. (2024) Deciphering cell states and genealogies of human haematopoiesis. *Nature* 627:389–398. doi:10.1038/s41586-024-07066-z
- Hao Y. et al. (2021) Integrated analysis of multimodal single-cell data. *Cell* 184:3573–3587.
- Cheng M., Li Z., Costa I.G. (2022) MOJITOO: a fast and universal method for integration of multimodal single-cell data. *Bioinformatics* 38(Suppl 1):i282–i289.
- Ashuach T. et al. (2023) MultiVI: deep generative model for the integration of multimodal data. *Nature Methods* 20:1222–1231.
- Lotfollahi M., Litinetskaya A., Theis F.J. (2022) Multigrate: single-cell multi-omic data integration. *bioRxiv*, doi:10.1101/2022.03.16.484643.
- Luecken M.D. et al. (2022) Benchmarking atlas-level data integration in single-cell genomics. *Nature Methods* 19:41–50.
- Korsunsky I. et al. (2019) Fast, sensitive and accurate integration of single-cell data with Harmony. *Nature Methods* 16:1289–1296.
- Rautenstrauch P., Ohler U. (2025) Shortcomings of silhouette in single-cell integration benchmarking. *Nature Biotechnology*.

## Author

Amel Choudary. Master's thesis project, HCAI programme (Università degli Studi di Milano), internship at SR-TIGET, Milan.
