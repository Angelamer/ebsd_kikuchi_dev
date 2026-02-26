# generalized_orientation_model Workflow (UMAP + DI + ROI)

This document summarizes the following scripts:
- `generalized_orientation_model/sampling_train_umap_ipf.py`
- `generalized_orientation_model/embed_experi_index.py`
- `generalized_orientation_model/umap_sampling_retrain.py`
- `generalized_orientation_model/roi_misorientation_report.py`

Goal: clarify each script's purpose, inputs/outputs, dependencies, and call logic for module management and reproducibility.

All scripts now read runtime parameters from:
- `generalized_orientation_model/config.json`
- via shared loader `generalized_orientation_model/config_loader.py`

## 1. End-to-end pipeline

1. `sampling_train_umap_ipf.py`
   - Generates simulated EBSP dictionary PNGs.
   - Trains a simulated-only UMAP model and saves a `joblib` bundle.
   - Exports experimental PNGs (for visualization/debug).
2. `di_processing.py` (dependency script)
   - Produces `di_results.csv` with `x,y,di_phi1,di_Phi,di_phi2,...`.
3. `embed_experi_index.py`
   - Transforms all experimental patterns with the simulated-only UMAP model.
   - Performs nearest-neighbor dictionary indexing in latent space.
   - Writes results into `di_results_with_umap.csv`.
4. `umap_sampling_retrain.py`
   - Computes ROI reliability scores using the base sim-only model.
   - Selects reliable ROI samples and retrains UMAP on `simulated + selected ROI`.
   - Saves retrained model and ROI reliability artifacts.
5. `roi_misorientation_report.py`
   - Computes ROI misorientation statistics and saves histogram/map/summary.

## 2. Directory and file contracts

- Default root: `simulated_sampling_nickel_t3/`
- Main subfolders:
  - `simulated_sampling_nickel_t3/patterns_png/`
  - `simulated_sampling_nickel_t3/models/`
  - `simulated_sampling_nickel_t3/figures/`
  - `simulated_sampling_nickel_t3/experimental_results/`
- Key artifacts:
  - `simulated_sampling_nickel_t3/models/umap_ni_sim_ipf.joblib`
  - `simulated_sampling_nickel_t3/experimental_results/di_results.csv`
  - `simulated_sampling_nickel_t3/experimental_results/di_results_with_umap.csv`

## 3. Script details

### A) `sampling_train_umap_ipf.py`

Purpose:
- Build simulated dictionary patterns and train the baseline UMAP model on simulated data.
- !Development: supports **supervised UMAP** using orientation labels (`y`) derived from rotations (default target representation: `rotvec`).

Inputs:
- `kp.data.nickel_ebsd_large()` (used for detector shape and optional experimental PNG export).
- `kp.data.nickel_ebsd_master_pattern_small()` (Ni master pattern).
- Config groups:
  - Sampling: `SAMPLING_METHOD`, `SAMPLING_RESOLUTION`
  - Geometry: `ENERGY`, `SAMPLE_TILT`, `PC`
  - UMAP: `UMAP_N_COMPONENTS`, `UMAP_N_NEIGHBORS`, `UMAP_MIN_DIST`, `UMAP_METRIC`
    - supervised options (from config): `supervised`, `target_weight`, `target_rep`
  - Masking: `USE_CIRCULAR_MASK`, `MASK_KIND`

Outputs:
- Simulated PNG dictionary: `patterns_png/*.png` (Euler encoded in filename)
- Model bundle: `models/umap_ni_sim_ipf.joblib`
- Figures:
  - `figures/ipf_colorkey_tsl_x.png`
  - `figures/ipf_colorkey_tsl_y.png`
  - `figures/ipf_colorkey_tsl_z.png`
  - `figures/umap3d_simulated_ni_ipfcolored.png`
  - `figures/pca3_of_umap12_simulated_ni_interactive.html`
- Experimental PNG export: `experimental_png/*.png`

Call flow:
1. `main()`
2. `generate_and_save_simulated_patterns()`
   - `sampling.get_sample_fundamental(...)`
   - `mp.get_patterns(...)`
   - `rotations_to_euler_deg()` and `save_pattern_png()`
3. `export_experimental_patterns_png(...)`
4. `train_umap_and_plot_ipf(ni)`
   - parse/load PNG features
   - build supervision target `y` from orientations (default `rotvec`) when supervised mode is enabled
   - `StandardScaler.fit_transform`
   - `umap.UMAP.fit_transform(Xs, y=y)` in supervised mode (otherwise unsupervised)
   - `PCA(n_components=3)` for visualization
   - IPF coloring and plotting
   - `joblib.dump(...)`

Bundle keys (critical):
- `scaler`, `umap`, `pca3`
- `mask2d`
- `X_sim`, `Z_sim`, `V_sim`
- `rotations_sim`, `eulers_deg`
- `point_group`, `umap_params`
- supervised metadata:
  - `supervised`
  - `target_weight`
  - `target_rep`

Development improvements in current version:
- Configurable output model filename via `config.json` (`files.model_bundle`)
- Configurable IPF colorkey export directions (`x/y/z`)
- Optional supervised UMAP training using rotation-derived labels (`rotvec` target by default)

### B) `embed_experi_index.py`

Purpose:
- Apply UMAP indexing to the full experimental map (default sim-only model; optional model override) and compare against DI orientation.

Inputs:
- Model:
  - default `models/umap_ni_sim_ipf.joblib`
  - optional override via `embed_experi_index.model_override` in `config.json`
- DI CSV: `experimental_results/di_results.csv`
- Experimental data: `kp.data.nickel_ebsd_large()`

Outputs:
- Updated CSV: `experimental_results/di_results_with_umap.csv`
- IPF maps: `experimental_results/ipf_<dir>_<RUN_ID>.png` (`dir` in `x|y|z`)
- Distance map: `experimental_results/dist1_<RUN_ID>.png`
- Spatial deviation CSV: `experimental_results/spatial_deviation_<RUN_ID>.csv`
- Spatial mean misorientation map: `experimental_results/spatial_misorientation_map_<RUN_ID>.png`
- Spatial mean UMAP-neighbor distance map: `experimental_results/spatial_umap_neighbor_distance_map_<RUN_ID>.png`
- Reliability maps (when enabled):
  - `reliability_R_<RUN_ID>.png`
  - `reliability_agree_<RUN_ID>.png`
  - `reliability_mean_mis_deg_<RUN_ID>.png`
  - `reliability_m_lat_<RUN_ID>.png`
  - `reliability_m_ncc_<RUN_ID>.png` (only when NCC refine is active)

Columns written (prefixed by `RUN_ID`):
- `<RUN_ID>_phi1`
- `<RUN_ID>_Phi`
- `<RUN_ID>_phi2`
- `<RUN_ID>_dict_idx`
- `<RUN_ID>_mis_umap_vs_di_deg`
- Reliability columns (when enabled):
  - `<RUN_ID>_R`
  - `<RUN_ID>_m_lat`
  - `<RUN_ID>_m_ncc`
  - `<RUN_ID>_agree`
  - `<RUN_ID>_mean_mis_deg`

Call flow:
1. `main()`
2. Load model bundle (`X_sim`, `rotations_sim`, `scaler`, `umap`; `Z_sim` optional/fallback computed)
3. Load and preprocess experimental patterns (prefer `mask2d` from bundle)
4. `scaler.transform(X_exp)` -> `umap.transform(...)` -> `Z_exp`
5. Latent top-k NN search: `NearestNeighbors(Z_sim).kneighbors(Z_exp, TOPK)`
6. Optional top-k NCC refinement (`cosine_sim_matrix`)
7. Assign dictionary rotations and convert to Euler
8. Compute spatial 8-neighbor metrics (misorientation + latent distance)
9. Optional reliability scoring and maps
10. Compute misorientation vs DI and write `di_results_with_umap.csv`
11. Export IPF/distance/spatial-deviation outputs

### C) `umap_sampling_retrain.py`

Purpose:
- Build ROI reliability from sim-only indexing, select reliable ROI samples, and retrain UMAP on `simulated + selected ROI`.

Inputs:
- Base model: `models/umap_ni_sim_ipf.joblib` (`X_sim`, `rotations_sim`, `scaler`, `umap`)
- ROI config: `ROI_XRANGE`, `ROI_YRANGE`

Outputs:
- Retrained model: `models/umap_retrained_<RUN_ID>.joblib`
- Sampling CSV: `experimental_results/sampling_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.csv`
- Reliability maps (ROI):
  - `reliability_R_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.png`
  - `reliability_agree_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.png`
  - `reliability_mean_mis_deg_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.png`
  - `reliability_m_lat_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.png`
  - `reliability_m_ncc_<RUN_ID>_roi_<x0>-<x1>_<y0>-<y1>.png` (optional)
- Retrain scatter: `experimental_results/scatter_selectedexp_<RUN_ID>_pca3_of_umap<UMAP_N_COMPONENTS>.png`

Call flow:
1. `main()`
2. Load base sim-only model and ROI patterns
3. Sim-only latent top-k NN on ROI (+ optional NCC) to build reliability inputs
4. Compute `R` map in ROI and select samples by `R` quantile
5. Save sampling CSV + reliability maps
6. Retrain scaler + UMAP on `X_all = [X_sim; X_roi_selected]`
7. Save retrained bundle + PCA scatter

Retrained bundle keys:
- `scaler`, `umap`, `pca3`
- `X_sim`, `Z_sim`
- `rotations_sim`, `point_group`, `mask2d`
- `roi_xrange`, `roi_yrange`
- `coords_used`, `n_exp_candidates`, `n_exp_selected`
- `reliability_params`, `umap_params`

### D) `roi_misorientation_report.py`

Purpose:
- Report ROI misorientation distribution for a selected run.

Inputs:
- `experimental_results/di_results_with_umap.csv`
- `RUN_ID`
- `ROI_XRANGE`, `ROI_YRANGE`

Outputs:
- Histogram: `<RUN_ID>_roi_misorientation_hist_x..._y....png`
- Spatial map: `<RUN_ID>_roi_misorientation_map_x..._y....png`
- Summary file: `<RUN_ID>_roi_misorientation_summary.txt`

Call flow:
1. `main()`
2. Validate column `<RUN_ID>_mis_umap_vs_di_deg`
3. Apply ROI mask and finite-value mask
4. Compute `mean`, `median`, `p90`, `p95`
5. Save plots + summary

## 4. Dependency list

Core packages:
- `numpy`, `pandas`, `matplotlib`, `joblib`
- `Pillow`
- `scikit-learn` (`StandardScaler`, `NearestNeighbors`, `PCA`)
- `umap-learn`
- `kikuchipy`
- `orix`
- `plotly` (interactive figure in training script)

Notes:
- Scripts rely on `kikuchipy` dataset download (`allow_download=True`).
- For offline reproducibility, pre-cache dataset assets or replace loaders with local paths.

## 5. Shared config mapping

This is the active mapping used by `config.json`.

| Parameter Group | `sampling_train_umap_ipf.py` | `embed_experi_index.py` | `umap_sampling_retrain.py` | `roi_misorientation_report.py` |
|---|---|---|---|---|
| Root path | `OUT_ROOT` | `OUT_ROOT` | `OUT_ROOT` | `OUT_ROOT` |
| Base model path | writes `umap_ni_sim_ipf.joblib` | reads `MODEL_PATH` | reads `MODEL_PATH` | N/A |
| DI CSV input | N/A | `DI_CSV_IN` | N/A | reads `CSV_PATH` (= with UMAP) |
| UMAP dimensions | `UMAP_N_COMPONENTS` | inherited from model | `UMAP_N_COMPONENTS` (retrain) | N/A |
| UMAP neighbors | `UMAP_N_NEIGHBORS` | inherited from model | `UMAP_N_NEIGHBORS` | N/A |
| UMAP min_dist | `UMAP_MIN_DIST` | inherited from model | `UMAP_MIN_DIST` | N/A |
| UMAP metric | `UMAP_METRIC` | inherited from model | `UMAP_METRIC` | N/A |
| `RANDOM_STATE` | used | N/A | used | N/A |
| Top-k indexing | N/A | `TOPK` | `TOPK` | N/A |
| NCC refine flag | N/A | `USE_NCC_REFINE` | `USE_NCC_REFINE` | N/A |
| ROI range | N/A | full map | `ROI_XRANGE`, `ROI_YRANGE` | `ROI_XRANGE`, `ROI_YRANGE` |
| Run label | N/A | `RUN_ID` | `RUN_ID` | `RUN_ID` |

Editing guidance:
1. Change values in `config.json` only (instead of editing each script).
2. Keep model/CSV key names stable to preserve backward compatibility.
3. Validate config and required files at each script entrypoint.

## 6. Minimal reproducible runs

From `generalized_orientation_model`:

```bash
python sampling_train_umap_ipf.py
python di_processing.py
python embed_experi_index.py
python roi_misorientation_report.py
```

For ROI retraining flow:

```bash
python umap_sampling_retrain.py
```

Use retrained model for full-map embedding:

1. Set `embed_experi_index.model_override` in `config.json` to:
   - `models/umap_retrained_<RUN_ID>.joblib`
2. Run:

```bash
python embed_experi_index.py
```

## 7. Reproducibility contracts (must not break)

- Coordinate convention:
  - Navigation is treated as `(y, x)` in map space; flat index commonly uses `flat = y * nx + x`.
- CSV schema contract:
  - DI input must contain: `x,y,di_phi1,di_Phi,di_phi2`.
- Feature consistency:
  - `embed_experi_index.py` should reuse `mask2d` from training bundle to keep feature dimensions aligned.
- Run isolation:
  - Change `RUN_ID` for each run to keep multiple result columns side-by-side.
- Misorientation definition:
  - Quaternion angle difference with no symmetry reduction in current implementation.

## 8. LLM reconstruction checklist

If an LLM recreates this module structure, require at least:

1. Same file responsibilities:
   - `sampling_train_umap_ipf.py`: simulate + train + save model
   - `embed_experi_index.py`: full-map embedding/indexing + reliability + spatial deviation
   - `umap_sampling_retrain.py`: ROI reliability-based sample selection + retraining
   - `roi_misorientation_report.py`: ROI metrics and plots
2. Compatible training bundle keys:
   - `scaler`, `umap`, `mask2d`, `X_sim`, `Z_sim`, `rotations_sim`, `point_group`
3. Compatible CSV IO:
   - input `di_results.csv`, output `di_results_with_umap.csv`, per-run columns prefixed by `RUN_ID`
4. Fixed indexing sequence:
   - normalization -> UMAP transform -> latent top-k NN -> optional NCC refine -> assign orientation -> misorientation (+ optional reliability)
5. Fixed ROI behavior:
   - inclusive ROI bounds `[x0, x1]`, `[y0, y1]` and output filenames containing both ROI range and `RUN_ID`
