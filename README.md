# Stress architecture: evaluating network topology as a scale-independent metric for chemical perturbation

Code and data for the Master's thesis of **Robert Neugebauer**, Chair of Ecotoxicology and Environmental Risk Assessment, RWTH Aachen University (2026): co-occurrence networks of micropollutants in five European river basins.

The thesis builds partial-correlation co-occurrence networks of 182 organic micropollutants measured at
European stream sites (Finckh et al., 2023), finds their communities with the Leiden algorithm, tests
them against strength-preserving null models, compares them with compound attributes ("lenses":
emission source, use, chemical structure, ecotoxicology, environmental fate) and with predicted
mixture risk (toxic units from TRIDENT predictions).

## Repository layout

| Folder | Content |
|---|---|
| `networks/` | Network inference, community detection, all network analyses and the figures (thesis Sections 2.1–2.4, 2.6–2.11, 3.1–3.6, and the stress gradient of 2.5/3.6) |
| `networks/inputs/` | All input data (see [Data sources](#data-sources)) |
| `mixture_risk/` | Toxic units, mixture risk and its extensions (Sections 2.5, 3.7; Figures 12, S12–S15; Table 6) |
| `mixture_risk/trident_input/` | The SMILES files that were submitted to the TRIDENT model |
| `results/` | The result tables behind every table and figure of the thesis, exactly as reported |
| `figures/` | The final thesis figures (`main/` Figures 1–12, `SI/` Figures S1–S15) |

Running the pipeline writes to `networks/outputs/` and `mixture_risk/results/` (not tracked by git), so the
published `results/` and `figures/` stay untouched and can be compared with a fresh run.

## Installation

```
pip install -r requirements.txt          # Python 3.12
Rscript install_R_packages.R             # R 4.5 (readxl, huge, igraph)
```

## Running

```
bash run_all.sh --quick      # smoke test: seed 42 only, 10 surrogates (about 1.5 h)
bash run_all.sh              # full run, about 30 core-hours (JOBS=8 bash run_all.sh to use 8 cores)
```

Or step by step (each command from inside its folder):

| Step | Command (folder) | What it does | Run time |
|---|---|---|---|
| 1 | `Rscript 01_networks.R` (`networks/`) | Data preparation (MDL/2 for non-detects, node set), the 13 spatial units, glasso + StARS networks for seed 42 and seeds 1–9, covariate-adjusted networks, toxic units, Table 1 | 3–4 h, resumable |
| 2 | `python 01b_partitions_leiden.py` | Leiden reference partitions (best of 200 seeded runs) | minutes |
| 3 | `python 02_analyses.py --jobs 6` | Lens table, strength-preserving surrogates, modularity and VI nulls, optimiser/seed/estimator comparisons, lens tests, enrichment, parent–TP co-assignment, robustness analyses, source vs. fate, topology and node roles, stress gradient | ~30 core-h |
| 4 | `python analysis.py`, `ecotox_extensions.py`, `multiendpoint.py` (`mixture_risk/`) | Mixture risk, risk by community and route, removal curves, mode of action, TPs, taxa, applicability domain; `multiendpoint.py` is an extra multi-species check that is not reported in the thesis | minutes |
| 5 | `python 04_extra_figures.py`, `05_fig_source_fate_v2.py`, `06_fig_degree_by_route.py`, `03_figures.py` (`networks/`) | All figures; the last command collects the thesis set in `networks/outputs/figures_thesis/` | < 1 min |

`02_analyses.py --steps lens_test,enrichment` runs selected steps only; the step names and the thesis
section of each step are listed at the top of the script. If R runs out of memory, fit the units one at a
time: `Rscript 01_networks.R --units=Basin_Elbe`.

## Figures and scripts

| Figure | Script |
|---|---|
| 1, 3–7, 9–11, S1–S3, S5, S6 | `networks/03_figures.py` |
| 2 (workflow) | drawn in Canva; image in `networks/inputs/fig02_workflow_canva.png` |
| 8 | `networks/05_fig_source_fate_v2.py` |
| 12 | `mixture_risk/analysis.py` |
| S4, S8, S9–S11 | `networks/04_extra_figures.py` |
| S7 | `networks/06_fig_degree_by_route.py` |
| S12–S15 | `mixture_risk/ecotox_extensions.py` |

## Data sources

| File in `networks/inputs/` | Source |
|---|---|
| `Finckh_Carmona_2023_PANGAEA_R1.xlsx` | Concentrations of 504 micropollutants at 445 European stream sites. Finckh, S., Carmona, E., Borchardt, D., et al. (2023), PANGAEA, https://doi.org/10.1594/PANGAEA.960272 (CC BY 4.0) |
| `MDL_CECs_summary.csv` | Method detection limits per compound, compiled from the laboratory target-screening files |
| `TRIDENT_prediction_results_EC10_GRO.csv`, `TRIDENT2_aquatic_1-3.csv`, `Danube_TRIDENT_mapping.csv` | EC10 predictions of the TRIDENT model (Gustavsson et al., 2024) for the SMILES in `mixture_risk/trident_input/` |
| `compound_pathways.csv` | Emission source, use group, parent–TP relations and mode of action per compound (curated for this thesis) |
| `classyfire_lookup.csv`, `compound_smiles.csv` | ClassyFire classes (Djoumbou Feunang et al., 2016) and SMILES per InChIKey |
| `lens_table.csv` | The 21 compound lenses as used in the thesis (frozen copy, see below) |
| `CCD-Batch-Search_2026-10-01_05_51_43.csv` | CompTox Chemicals Dashboard batch export, US EPA (see below) |
| `PubChem_all_transformations_wExtraInfo.csv` | PubChem transformations list (see below) |
| `ne_110m_admin_0_countries.geojson` | Country borders, Natural Earth (public domain) |

### The lens table

`02_analyses.py` (step `lenses`) builds the lens table from `compound_pathways.csv`, the PANGAEA file,
ClassyFire and two external exports, both included in `networks/inputs/`:

1. `CCD-Batch-Search_2026-10-01_05_51_43.csv`: batch search of the 182 DTXSIDs
   (`comptox_batch_search_DTXSIDs.txt`) in the [CompTox Chemicals Dashboard](https://comptox.epa.gov/dashboard/batch-search)
   on 1 October 2026, with the OPERA predictions (logP, Koc, pKa), ready biodegradability and ToxPrint chemotypes.
2. `PubChem_all_transformations_wExtraInfo.csv`: all transformations recorded in PubChem (Kim et al., 2023),
   with extra compound information.

`inputs/lens_table.csv` is a frozen copy of the table used for the thesis results; the rebuild from the two
exports reproduces it exactly (all 21 lenses, all 182 compounds). It is used only if the exports are removed.
To check a rebuild after updating the exports, run `python compare_lens_tables.py` after
`python 02_analyses.py --steps lenses`.

## Notes on reproducibility

- All random steps use fixed seeds (networks: 42 and 1–9; surrogates: 20260920 + b; Leiden: 0–199).
- Non-detects are imputed with MDL/2 for network inference only; every toxic-unit calculation sets them to 0
  (`ND_PRIMARY` in `mixture_risk/analysis.py`), with MDL/2 as a sensitivity check (`*_sensitivity_mdl2.csv`).
- Stress axis (gradient test, Figure 10): all compounds with an EC10. Risk axis (Figures 11–12, Table 6):
  the 182 network compounds. Corrected axis: DEET and methocarbamol excluded, caffeine EC10 = 10 mg/L.
- Spatial units: 5 basins (main text) and 10 non-overlapping units (8 river sections + Tajo + Basque Country)
  for comparisons across units; networks are estimated for all 13 distinct units.

## Citation

Neugebauer, R. (2026). *Stress architecture: evaluating network topology as a scale-independent metric for chemical perturbation*. Master's thesis, RWTH Aachen University. See `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). The input data remain under the licences of their original sources (table above).
