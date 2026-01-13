from data_prepare import KikuchiH5Dataset, FilterByCoordsDataset,coord_phase_dict_from_dataframe, load_keep_xy_from_bandcontrast
import torch
from torch.utils.data import DataLoader
from vae_cnn import VAE
from reconstruct_visualization import get_latent_features, visualize_latent_maps, collect_latents_to_dict, read_all_coords, assemble_full_latents, latent_quantile_bands_map_from_L, latent_histogram_from_L
import pandas as pd
from latent_map_selection import (load_feature_csv, load_elements_csv, run_latent_vs_pca_cnmf_gmm, run_latent_vs_elements,
                                load_bandcontrast_csv, run_latent_vs_bandcontrast, plot_variance_curve, combined_variance_and_f_test, build_supervised_xy, plot_f_stat_curve, plot_synthetic_element_map_with_coords,save_bandcontrast_roi)
import numpy as np
import os
import pandas as pd
from apply_journal_style import apply_journal_style
from spatial_correlation_latent import export_top_moran_features
from latent_cluster_full_map import cluster_all_latents_and_plot, export_all_latent_maps
from cluster_latent_ele import cluster_latent_two_dims
if __name__ == "__main__":
    # select the Kikuchi Patterns within ROI
    # selected_files = filter_files_by_coordinates(
    #     folder_path="/home/users/zhangqn8/storage/Partially reduced oxides 20 minutes Arbeitsbereich 3 Elementverteilungsdaten 5/Images_Valid/",
    #     x_range=(250,300),
    #     y_range=(30,70)
    # )
    # print(f"{len(selected_files)} Figures are selected within the ROI")
    # slice_x = (236,436)
    # slice_y = (206,306)
    # dataset = KikuchiDataset(selected_files, transform=None, step=0.0263, slice_x=slice_x, slice_y=slice_y)
    # print(f"The size of the dataset: {len(dataset)}")
    
    # coord, image= dataset.__getitem__(1)
    # print(np.shape(image))
    df = pd.read_csv("~/workflow/process_experiment_data/ebsd_processed_with_grain_boundary.csv")
    coord_phase_dict = coord_phase_dict_from_dataframe(df)
    # Hyperparameter setting
    latent_dim = 512
    batch_size = 64
    # epochs = 40
    learning_rate = 1e-3
    kikuchi_p = "/home/users/zhangqn8/storage/20min_processed_signals_fullimage.h5"
    # H, W = 400,500
    # roi_xrange = (250,300)
    # roi_yrange = (30,70)
    ds = KikuchiH5Dataset(kikuchi_p, normalize='minus_one_one')
    keep_xy = load_keep_xy_from_bandcontrast("~/workflow/process_experiment_data/20min_bandcontrast.csv", threshold=45, keep_below=False)
    ds = KikuchiH5Dataset(kikuchi_p, normalize='minus_one_one')
    ds_p = FilterByCoordsDataset(ds, keep_xy)
    
    dataloader = DataLoader(
        ds_p,
        batch_size=batch_size,
        shuffle=True,              # works now (map-style dataset)
        num_workers=4,             # tune for your I/O
        pin_memory=True,
        persistent_workers=True
    )
    
    # device options
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    print(f"Using device: {device}")
    
    # --- Model instance ---
    model = VAE(latent_dim=latent_dim).to(device)
    print("--- Model Architecture (LeakyReLU + Tanh Output) ---")
    print(model)
    print("----------------------------------------------------")
    
    # warm-up to init FC
    with torch.no_grad():
        _, warm_batch = next(iter(dataloader))
        warm_batch = warm_batch.to(device, dtype=torch.float32, non_blocking=True)
        _ = model(warm_batch)

    # # load weights
    state = torch.load("vae_model_for_filtered_bc_data_dim_512.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    
    
    # kikuchi Pattern reconstruction and display part of them
    # reconstruct_and_visualize(model, device, dataloader, 5)
    
    
    # latents, all_labels, all_x_indices, all_y_indices =get_latent_features(model, dataloader, device, coord_phase_dict, None, False)
    # Collect latents only for trained coords
    latent_dict = collect_latents_to_dict(model, dataloader, device)

    # # Assemble full-field latents (NaN elsewhere)
    all_coords = read_all_coords(ds.h5_path)
    xs_all = [x for x,y in all_coords]
    ys_all = [y for x,y in all_coords]
    L = assemble_full_latents(latent_dict, all_coords, latent_dim=model.latent_dim, fill_value=np.nan)
    
    # # Cluster all pixels in latent space and export scatter + label map
    # res = cluster_all_latents_and_plot(
    #     out_dir="out_spatial_clustering/cluster_all_latents",
    #     L=L, xs_all=np.asarray(xs_all), ys_all=np.asarray(ys_all),
    #     method="kmeans",           # "kmeans", "gmm", "dbscan", "hdbscan"
    #     k_select="auto",           # or "fixed"
    #     # k=45,                   # if k_select="fixed"
    #     kmin=3, kmax=10,          # search range for auto
    #     embed_method="auto",       # tries umap -> tsne -> pca
    #     embed_subsample=20000,     # speed safety; set None to embed all
    #     random_state=0,
    #     labelmap_title=None,
    #     scatter_title=None
    # )
    # print(res)
    
    # univariate F-test to select the top-k features 
    # y: labels/targets (optional; if None, only variance pre-filtering is run)
    # 1) Inspect variance and save a curve (line for variance, dashed line for cumulative share).
    elem_coords_all, elem_values_all, elem_names = load_elements_csv("~/workflow/process_experiment_data/20min_element_map_valid.csv")
    bc_coords_all, bc_values_all = load_bandcontrast_csv(
        "/home/users/zhangqn8/workflow/process_experiment_data/20min_bandcontrast.csv"
    )

    
    # idx_top_var = plot_variance_curve(
    #     L,
    #     percentile=20,                 # or k=..., choose one
    #     logy=False,
    #     save_path="latent_var_curve.pdf",
    #     print_top=10,
    # )  # returns indices of the top-variance features

    roi_xrange = (0, 465)
    roi_yrange = (0, 266)
    
    
    # The above code is defining two ranges using tuples in Python. `roi_xrange` is a tuple containing
    # the values 230 and 300, while `roi_yrange` is a tuple containing the values 20 and 90. These
    # ranges can be used to specify a region of interest in a two-dimensional space, such as an image
    # or a graph.
    # roi_xrange = (230, 300)
    # roi_yrange = (20, 90)
    
    # roi_xrange = (350, 420)
    # roi_yrange = (70, 140)
    
    # roi_xrange = (20, 40)
    # roi_yrange = (190, 210)
    # roi_xrange = (20, 90)
    # roi_yrange = (190, 260)
    
    # roi_xrange = (250, 270)
    # roi_yrange = (40, 60)
    
    # roi_xrange = (365, 385)
    # roi_yrange = (115, 135)
    out = save_bandcontrast_roi(
        out_dir="out_bandcontrast",
        tag="x0_465_y0_266_no_axes",
        bc_coords_all=elem_coords_all,   # or your bandcontrast coords
        bc_values_all=bc_values_all,     # bandcontrast values
        roi_xrange=roi_xrange,
        roi_yrange=roi_yrange,
        cmap="gray",
        fmt="png",                       # vector for draw.io/LaTeX
        cbar_label=None
    )
    # X_el, y_el, mask_el, idx_el = build_supervised_xy(
    #     L, xs_all, ys_all,
    #     y_coords_all=elem_coords_all, y_values_all=elem_values_all,
    #     y_channel="O",           # or an int index
    #     y_names=elem_names,
    #     roi_xrange=roi_xrange, roi_yrange=roi_yrange,
    # )
    
    # # Feed into your combined variance + F-test selector:
    # sel = combined_variance_and_f_test(
    #     X_el, y_el,
    #     unsup_percentile=20,      # or unsup_k=...
    #     task="auto",              # "reg" for numeric, "clf" for categorical, "auto" tries to infer
    #     mode="kbest",
    #     k=30
    # )
    # idx_final = sel["idx_final"]
    # print(idx_final)
    
    # L: (n_samples, n_features) latent features, y: labels/targets
    # idx_keep, (f_sorted, idx_sorted, p_sorted, df1_sorted, df2_sorted, eta2_sorted) = plot_f_stat_curve(
    #     X_el, y_el,
    #     task="auto",
    #     percentile=20,                  # or k=50
    #     logy=True,
    #     annotate=True,
    #     save_path="f_stat_curve_top20pct_oxygen_r1.pdf",
    #     print_top=20
    # )

    
    # res = cluster_latent_two_dims(L, (1, 235), xs=xs_all, ys=ys_all,
    #                         method="kmeans", auto_k=True,
    #                         # dbscan_eps=None, dbscan_min_samples=100,
    #                         out_dir="cluster_2dim_ele_related", tag="elemX")
    # print(res["scatter_pdf"], res["spatial_pdf"])
    
    # Export all latent feature maps as PDFs
    # maps = export_all_latent_maps(
    #     out_dir="out_spatial_clustering/all_latent_maps",
    #     xs_all=np.asarray(xs_all),
    #     ys_all=np.asarray(ys_all),
    #     L=L,
    #     cmap="gray",     # or "RdBu", "viridis", ...
    #     robust=True      # use 2–98% quantiles
    # )
    # print(maps["count"], "PDFs written.")
    # -------------------------------
    # Spatially correlated feature maps
    # -------------------------------
    # L: (N, D) with NaNs for missing pixels
    # summary = export_top_moran_features(
    #     out_dir="out_spatial_clustering/top_moran_kmeans_fixed_dim_512",
    #     L=L,
    #     xs_all=xs_all,
    #     ys_all=ys_all,
    #     top_n=3,            # <-- top three
    #     feature_names=[f"d{i}" for i in range(L.shape[1])],  # optional
    #     dpi=300,
    #     seed=0,
    #     # >>> Bigger patches come from stronger spatial pull + pre-smoothing <<<
    #     spatial_weight=2.5,              # ↑ was 1.0; makes clusters prefer spatial coherence
    #     pre_smooth_latent=True,          # NEW (see patch B1 below)
    #     pre_smooth_mode="gaussian",      # "gaussian" or "bilateral"
    #     pre_smooth_sigma_xy=1.6,         # ~1.5–2.0 works well on 465×266
    #     # pre_smooth_sigma_v=1.0,        # (only used if pre_smooth_mode="bilateral")
    #     cluster_method="kmeans",
    #     k_select="fixed",
    #     cluster_K=45,
    #     # kmin=30,
    #     # kmax=50,
    #     # dbscan_min_samples=500,
    #     # dbscan_eps=None,
    #     # label denoising
    #     post_majority=True,
    #     majority_radius=3,               # NEW (see patch B2 below) 5×5 window
    #     majority_iters=4,                # ↑ was 4; keep 3–5
    #     min_component=3000,              # ↑ was 3000; removes tiny islands at your image scale

    #     # Potts / CRF
    #     use_potts=True,
    #     potts_lambda=5.0,                # ↑ was 4; stronger smoothness
    #     potts_iters=16,                  # ↑ iterations
    #     potts_neigh="8",

    # )

    # print("Ranking CSV:", summary["ranking_csv"])
    # for f in summary["features"]:
    #     print(f["name"], f["moransI"], f["pdf"], f["assign_csv"])

    # res = latent_histogram_from_L(
    #     L, 1, xs=xs_all, ys=ys_all,
    #     roi_xrange=roi_xrange, roi_yrange=roi_yrange,
    #     bins=20, density=True, norm="minmax",
    #     clip_quantiles=(0.01, 0.99),
    #     out_path="out_spatial_clustering/all_latent_maps/hist_d235_x_350_420_y_70_140_roi_minmax.svg"
    # )
    # res = latent_quantile_bands_map_from_L(
    #     L=L,
    #     dim=40,                   # plot latent d235
    #     xs=xs_all,
    #     ys=ys_all,
    #     n_bands=2,
    #     cmap="gray-bands",
    #     roi_xrange=roi_xrange,
    #     roi_yrange=roi_yrange,
    #     out_path="out_spatial_clustering/all_latent_maps/latent_x_20_90_y_190_260_d40_bands.svg",
    #     title=None
    # )
    # print(res["edges"])
    
    
    # pca_coords, pca_feats, pca_cols = load_feature_csv("/home/users/zhangqn8/workflow/ebsd_kikuchi/20min_pca_scores.csv", prefix="PCA_")

    # x_t = roi_xrange[0]
    # x_b = roi_xrange[1]
    # y_t = roi_yrange[0]
    # y_b = roi_yrange[1]
    # out_dir = f"filtered_vae_selected_dim_{latent_dim}_x_{x_t}_{x_b}_y_{y_t}_{y_b}/"
    # os.makedirs(out_dir, exist_ok=True)

    # figs1, rep1 = run_latent_vs_pca_cnmf_gmm(
    #     out_dir=out_dir,
    #     latents=L,
    #     xs_all=np.asarray(xs_all, dtype=int),
    #     ys_all=np.asarray(ys_all, dtype=int),
    #     roi_coords=pca_coords,
    #     roi_feats=pca_feats,
    #     kmin=2, kmax=12, criterion="bic", metric="ari", topn=3, seed=0
    # )
    # print(rep1)
    
    # cnmf_coords, cnmf_feats, cnmf_cols = load_feature_csv("/home/users/zhangqn8/workflow/ebsd_kikuchi/20min_cnmf_weights.csv", prefix="cNMF_")
    # figs2, rep2 = run_latent_vs_pca_cnmf_gmm(
    #     out_dir=out_dir,
    #     latents=latents,
    #     xs_all=np.asarray(xs_all, dtype=int),
    #     ys_all=np.asarray(ys_all, dtype=int),
    #     roi_coords=cnmf_coords,
    #     roi_feats=cnmf_feats,
    #     kmin=2, kmax=12, criterion="bic", metric="ari", topn=3, seed=0
    # )
    # print(rep2)
    
    
    # -------------------------------
    # Element vs latent features
    # -------------------------------
    # elem_coords_all, elem_values_all, elem_names = load_elements_csv("~/workflow/process_experiment_data/20min_element_map_valid.csv")
    
    # report = plot_synthetic_element_map_with_coords(
    #     coords_all=elem_coords_all,
    #     elem_values_all=elem_values_all,
    #     elem_names=elem_names,
    #     mode="rgb",
    #     rgb_elements=["Fe", "Al", "O"],   
    #     roi_xrange=roi_xrange,              
    #     roi_yrange=roi_yrange,
    #     normalize_each=True,
    #     save_path="out_spatial_clustering/ele_maps/ele_x_350_420_y_70_140.svg"
    # )
    # print(report)
    
    
    # (i) SUM mode: normalized per-channel, then (optionally weighted) sum
    # figs3, rep3 = run_latent_vs_elements(
    #     out_dir=out_dir,
    #     latents=L,
    #     xs_all=np.asarray(xs_all, dtype=int),
    #     ys_all=np.asarray(ys_all, dtype=int),
    #     elem_coords_all=elem_coords_all,
    #     elem_values_all=elem_values_all,   # shape (N,E)
    #     elem_names=elem_names,
    #     roi_xrange=roi_xrange,
    #     roi_yrange=roi_yrange,
    #     synth_mode="sum",
    #     weights=None,rgb_elements=None,                      # or np.array of length E if you want to emphasize some elements
    #     topn=3
    # )
    # print(rep3)
    
    
    # (ii) RGB mode (optional): e.g., Fe->R, Ni->G, O->B (provide indices into elem_names)
    # Example: find indices quickly
    # elem_idx = {name:i for i,name in enumerate(elem_names)}
    # rgb_ids = [elem_idx["Fe"], elem_idx["Al"], elem_idx["O"]]
    # figs4, rep4 = run_latent_vs_elements(
    #     out_dir=out_dir, latents=L,
    #     xs_all=np.asarray(xs_all, dtype=int), ys_all=np.asarray(ys_all, dtype=int),
    #     elem_coords_all=elem_coords_all, elem_values_all=elem_values_all, elem_names=elem_names,
    #     roi_xrange=roi_xrange, roi_yrange=roi_yrange,
    #     synth_mode="rgb", rgb_elements=rgb_ids, topn=3,
    #     metric_caps={"hsic": 4000, "dcorr": 4000, "kendall": 15000, "mi": 15000, "pp_spatial": 15000},
    #     plot_scatter_cap=50000,
    #     seed=0
    # )
    # print(rep4)
    
    # (iii) single-element mode (optional): e.g., Fe, O (provide indices or element names)
    # figs5, rep5 = run_latent_vs_elements(
    #     out_dir=out_dir,
    #     latents=L, xs_all=xs_all, ys_all=ys_all,
    #     elem_coords_all=elem_coords_all, elem_values_all=elem_values_all, elem_names=elem_names,
    #     roi_xrange=roi_xrange, roi_yrange=roi_yrange,
    #     synth_mode="single",
    #     single_element="O",         # or "iron" if your names include that
    #     normalize_single=True,
    #     topn=3,
    #     metric_caps={"hsic": 4000, "dcorr": 4000, "kendall": 15000, "mi": 15000, "pp_spatial": 15000},
    #     plot_scatter_cap=50000,
    #     seed=0
    # )
    # print(rep5)
    # # -------------------------------
    # # BandContrast vs latent features
    # # -------------------------------
    # bc_coords_all, bc_values_all = load_bandcontrast_csv(
    #     "/home/users/zhangqn8/workflow/process_experiment_data/20min_bandcontrast.csv"
    # )

    # figs_bc, rep_bc = run_latent_vs_bandcontrast(
    #     out_dir=out_dir,
    #     latents=L,                                # (N_all, D) with NaNs for untrained
    #     xs_all=np.asarray(xs_all, dtype=int),
    #     ys_all=np.asarray(ys_all, dtype=int),
    #     bc_coords_all=bc_coords_all,
    #     bc_values_all=bc_values_all,
    #     roi_xrange=roi_xrange,
    #     roi_yrange=roi_yrange,
    #     topn=3,
    #     metrics=("pearson","spearman","kendall","mi","dcorr","hsic","pp_spatial"),
    #     bad_color="black",
    #     metric_caps={"hsic": 4000, "dcorr": 4000, "kendall": 15000, "mi": 15000, "pp_spatial": 15000},
    #     plot_scatter_cap=50000,
    #     seed=0
    # )
    # print(rep_bc)


    
    
    
