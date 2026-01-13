# cNMF EBSD/Kikuchi Workflow

This repository contains a set of scripts for segmenting EBSD Kikuchi patterns with constrained NMF, PCA, and clustering, plus utilities for visualisation and evaluation. The main entry point is `cnmf_segmentation.py`, which wires the other modules together.

## Workflow at a Glance
- Configure data paths and ROI in `cnmf_segmentation.py` (Kikuchi image folder, phase map image, EDS CSV, processed EBSD CSV, ROI bounds, image size/slices).
- Build the grid and ROI:
  - `visualize_grid.read_data` parses image filenames to coordinates and plots the full grid on the phase map.
  - `visualize_grid.set_ROI` selects the ROI files/coordinates; `set_component` gathers 3×3 tiles for reference components.
- Preprocess signals:
  - `cNMF.build_inputs` reads ROI EBSPs (and optionally EDS features) into a feature matrix.
  - `data_processing.get_components` converts the selected component tiles into fixed basis vectors for cNMF.
- Unsupervised analysis:
  - `PCA.run_PCA` reduces dimensionality of EBSP features; `cluster_analysis.gmm_clustering` clusters PCA scores.
  - `PCA.detect_anomalies_pca` flags outliers; `cluster_analysis.calculate_cluster_metrics` and `plot_cluster_distances_ranking` derive reference windows.
  - `cNMF.run_cNMF` fits weights with fixed components; a second GMM clusters the weights.
- Evaluation and visualisation:
  - `cluster_analysis.evaluate_clustering_metrics` compares learned clusters to ground-truth phases (from `data_processing.coord_phase_dict_from_dataframe`).
  - Weight/cluster maps, histograms, and boundary overlays are produced via `cNMF` plotting helpers and `process_indexing_data.plot_phase_heatmap` / `plot_kam_with_learning_boundary`.
  - Boundary detection uses `cNMF.get_weight_map`, `get_intersection_points_x/y`, and `find_all_intersections_xy`.

Run the pipeline with:
```
python cnmf_segmentation.py
```
Adjust file paths, ROI ranges, and feature slicing before execution. Outputs are written under `output_figure/...`.

## Module Reference
- `cnmf_segmentation.py` — Orchestrates the full workflow: ROI setup, input building, PCA + GMM clustering, anomaly detection, component selection, cNMF fitting, boundary finding, and plotting/evaluation exports.
- `cNMF.py` — Constrained NMF utilities: deterministic setup, EBSP/EDS input assembly (`build_inputs`), fixed-component NMF (`run_cNMF`), boundary detection helpers, weight map visualisation, and projection plots.
- `data_processing.py` — EBSP signal processing (cropping, background removal, normalisation), component/basis construction, EDS averaging, phase-id dictionary building, and noise augmentation helpers.
- `PCA.py` — PCA on preprocessed signals (`run_PCA`), explained-variance knee selection, PCA component/score visualisations, and PCA-based anomaly detection.
- `cluster_analysis.py` — GMM/DBSCAN clustering, cluster metrics (Mahalanobis variation, silhouettes), heatmaps, distance rankings, reference window selection, intra-cluster variation maps, clustering-to-phase evaluation, and weight projections.
- `visualize_grid.py` — Extracts spatial coordinates from Kikuchi filenames, plots the full grid, and selects ROIs or component tiles against a phase map.
- `process_indexing_data.py` — EBSD indexing post-processing: misorientation/phase maps, phase heatmaps with learned boundaries/anomalies, and KAM overlays for comparison to learned boundaries.
- `plot_roi_loc.py` — Utility to draw multiple ROI boxes on an image for reporting.
- `apply_journal_style.py` — Matplotlib style presets for publication-ready figures.
- `Nat_sort.py` — Natural sorting utilities used for ordered filename parsing.
- `utils.py` — Shared plotting helpers (grid/ROI/component overlays, safe figure saving).
- `cluster_analysis.py`, `PCA.py`, `cNMF.py`, `process_indexing_data.py` also expose plotting helpers; see in-code docstrings for parameters and expected inputs.

## Inputs and Assumptions
- Kikuchi patterns: image filenames encode coordinates (e.g., `x_12_y_34.tiff` or `34_12.jpg` interpreted as y_x). Paths and ROI bounds are set near the top of `cnmf_segmentation.py`.
- Phase map image: used for grid/ROI overlays.
- EDS data: CSV with `x`, `y`, and element columns; consumed by `build_inputs` and `get_region_element_averages`.
- EBSD indexing CSV: must contain `x_indice`, `y_indice`, `phase_id` (and KAM/GB columns for `plot_kam_with_learning_boundary`).

## Extending or Reusing
- Swap in different ROIs or components by updating the ranges passed to `set_ROI` / `set_component`.
- To include EDS in NMF, pass `use_eds=True` and supply `df_element` to `build_inputs` (see commented alternative `run_cNMF_with_eds` logic in `cnmf_segmentation.py`).
- Use `cluster_analysis.evaluate_clustering_metrics` with your own label maps to compare clustering outputs to any categorical ground truth.
