import os, json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.feature_selection import (mutual_info_regression, SelectKBest, SelectPercentile, GenericUnivariateSelect, f_classif, f_regression, VarianceThreshold,
                                    SelectFpr, SelectFdr, SelectFwe)

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import math
import random

# -----------------------------
# ROI helpers
# -----------------------------
def roi_mask_from_ranges(xs, ys, x_range=None, y_range=None):
    """
    Return a boolean mask selecting samples with x in [x_min,x_max] and y in [y_min,y_max].
    If x_range or y_range is None, that axis is not filtered.
    """
    xs = np.asarray(xs); ys = np.asarray(ys)
    mask = np.ones(len(xs), dtype=bool)
    if x_range is not None:
        xmin, xmax = x_range
        mask &= (xs >= xmin) & (xs < xmax)
    if y_range is not None:
        ymin, ymax = y_range
        mask &= (ys >= ymin) & (ys < ymax)
    return mask

def align_indices_by_coords(src_x, src_y, tgt_coords):
    """
    Build mapping from src coords to target order.
    Returns: src_idx_for_tgt (M,), valid_mask (M,)
    """
    idx_map = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(src_x, src_y))}
    src_idx = np.array([idx_map.get((int(x), int(y)), -1) for x, y in tgt_coords], dtype=int)
    valid = src_idx >= 0
    return src_idx, valid

def _subsample_indices(n, cap, seed=0):
    """Return indices [0..n) or a random subset of size `cap` if n>cap."""
    if cap is None or cap <= 0 or n <= cap:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=cap, replace=False)

def _cap_pair(x, y, xs=None, ys=None, cap=None, seed=0):
    """
    Align, drop NaNs via _safe_pair logic, then subsample to <= cap points.
    Returns x2, y2, xs2, ys2 (xs/ys may be None).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if xs is not None: xs = np.asarray(xs, dtype=np.float64).ravel()
    if ys is not None: ys = np.asarray(ys, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if xs is not None: m &= np.isfinite(xs)
    if ys is not None: m &= np.isfinite(ys)
    x, y = x[m], y[m]
    if xs is not None: xs = xs[m]
    if ys is not None: ys = ys[m]
    idx = _subsample_indices(len(x), cap, seed)
    x2, y2 = x[idx], y[idx]
    xs2 = xs[idx] if xs is not None else None
    ys2 = ys[idx] if ys is not None else None
    return x2, y2, xs2, ys2

def _cap_for_metric(metric, caps):
    """
    caps: dict like {'hsic':5000,'dcorr':5000,'kendall':20000,'mi':20000,'pp_spatial':20000,'scatter':50000}
    Returns None for unlimited.
    """
    return caps.get(metric, None)
# -----------------------------
# CSV loaders
# -----------------------------
def load_feature_csv(csv_path, prefix="PCA_"):
    """
    Load (x,y) and feature columns that start with prefix, e.g. 'PCA_' or 'cNMF_'.
    Returns:
    coords : (M,2) int
    feats  : (M,d) float32
    names  : list of feature column names
    """
    df = pd.read_csv(csv_path)
    if not {"x", "y"}.issubset(df.columns):
        raise ValueError("CSV must contain columns 'x' and 'y'.")
    feat_cols = [c for c in df.columns if c.startswith(prefix)]
    if len(feat_cols) == 0:
        raise ValueError(f"No columns start with prefix '{prefix}'.")
    coords = df[["x", "y"]].to_numpy(dtype=int)
    feats = df[feat_cols].to_numpy(dtype=np.float32)
    return coords, feats, feat_cols

def load_elements_csv(csv_path, element_cols=None):
    """
    Load (x,y) and multiple element percentage columns from one CSV (whole field).
    If element_cols is None, auto-detect as all columns except x,y.
    Returns:
    coords : (N,2) int
    elem   : (N,E) float32
    names  : list of element column names
    """
    df = pd.read_csv(csv_path)
    if not {"x", "y"}.issubset(df.columns):
        raise ValueError("CSV must contain 'x' and 'y'.")
    if element_cols is None:
        element_cols = [c for c in df.columns if c not in ("x", "y")]
    if len(element_cols) == 0:
        raise ValueError("No element columns found.")
    coords = df[["x", "y"]].to_numpy(dtype=int)
    elem = df[element_cols].to_numpy(dtype=np.float32)
    return coords, elem, element_cols
def load_bandcontrast_csv(csv_path):
    """
    Load (x,y,bandcontrast) from CSV. Column names are case/space insensitive.
    Returns:
    coords : (N,2) int
    values : (N,) float32
    """
    df = pd.read_csv(csv_path)
    norm = {c: c.strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=norm)

    # candidates
    def pick(*cands):
        for c in cands:
            if c in df.columns:
                return c
        raise KeyError(f"Required column not found among: {cands}. Got columns: {list(df.columns)}")

    cx = pick("x")
    cy = pick("y")
    cb = pick("bandcontrast")

    df = df[[cx, cy, cb]].copy()
    df.columns = ["x", "y", "bandcontrast"]
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df["bandcontrast"] = pd.to_numeric(df["bandcontrast"], errors="coerce")
    df = df.dropna(subset=["x","y","bandcontrast"])
    coords = df[["x","y"]].to_numpy(dtype=int)
    values = df["bandcontrast"].to_numpy(dtype=np.float32)
    return coords, values
# -----------------------------
# Plotting (publication friendly)
# -----------------------------
def _grid_or_scatter(ax, xs, ys, values, title, cmap="RdBu", s=6):
    """
    Heatmap with top-left at (min x, min y):
      - full grid -> imshow(origin='upper')
      - otherwise -> scatter + invert_yaxis()
    """
    xs = np.asarray(xs); ys = np.asarray(ys); values = np.asarray(values)
    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

    if full:
        Xsorted = np.sort(Xuniq)
        Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.zeros((H, W), dtype=float)
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        for x, y, v in zip(xs, ys, values):
            grid[y_pos[int(y)], x_pos[int(x)]] = v
        im = ax.imshow(grid, origin="upper", cmap=cmap, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        sc = ax.scatter(xs, ys, c=values, s=s, cmap=cmap, linewidths=0, rasterized=True)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')

# -----------------------------
# GMM clustering with auto-k
# -----------------------------
def gmm_auto_k(X, k_min=2, k_max=12, criterion="bic", random_state=0, covariance_type="full"):
    """
    Fit GMMs for k=k_min..k_max and pick the model with lowest BIC/AIC.
    Returns: labels (N,), best_k, best_model
    """
    X = np.asarray(X, dtype=np.float32)
    best_score = np.inf
    best_model = None
    best_k = None
    for k in range(k_min, k_max + 1):
        gm = GaussianMixture(
            n_components=k, covariance_type=covariance_type, random_state=random_state
        )
        gm.fit(X)
        score = gm.bic(X) if criterion.lower() == "bic" else gm.aic(X)
        if score < best_score:
            best_score, best_model, best_k = score, gm, k
    labels = best_model.predict(X)
    return labels, best_k, best_model

def gmm_auto_k_1d(values, **kwargs):
    """1D convenience wrapper."""
    v = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return gmm_auto_k(v, **kwargs)

# -----------------------------
# Clustering similarity
# -----------------------------
def clustering_similarity(a, b, metric="ari"):
    return normalized_mutual_info_score(a, b) if metric == "nmi" else adjusted_rand_score(a, b)
def save_full_latent_map(save_dir, tag, xs_all, ys_all, values_full, cmap="RdBu", bad_color="black"):
    """
    Renders NaNs as a solid 'bad_color' (e.g., 'black' or 'white').
    """
    os.makedirs(save_dir, exist_ok=True)
    xs = np.asarray(xs_all, dtype=int)
    ys = np.asarray(ys_all, dtype=int)
    v  = np.asarray(values_full, dtype=np.float32)

    # Mask invalid values
    vmask = np.ma.masked_invalid(v)
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(bad_color)  # <- key line

    # Decide grid vs scatter
    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full_grid = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

    fig, ax = plt.subplots(1, 1, figsize=(7, 6), dpi=300)
    if full_grid:
        Xsorted = np.sort(Xuniq); Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.full((H, W), np.nan, dtype=np.float32)
        x_pos = {x:i for i,x in enumerate(Xsorted)}
        y_pos = {y:i for i,y in enumerate(Ysorted)}
        for x, y, val in zip(xs, ys, v):
            grid[y_pos[int(y)], x_pos[int(x)]] = val
        im = ax.imshow(np.ma.masked_invalid(grid), origin="upper", cmap=cmap_obj, aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        sc = ax.scatter(xs, ys, c=vmask, s=4, cmap=cmap_obj, linewidths=0)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.invert_yaxis()

    ax.set_title(f"Latent map (full) — {tag}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    out = os.path.join(save_dir, f"latent_full_{tag}.pdf")
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close(fig)

    # Also CSV if you like
    df = pd.DataFrame({"x": xs, "y": ys, f"latent_{tag}": v})
    df.to_csv(os.path.join(save_dir, f"latent_full_{tag}.csv"), index=False)
    return out

# def save_full_latent_map(save_dir, tag, xs_all, ys_all, values_full, cmap="RdBu"):
#     """
#     Save a full-field latent map as PNG (dpi=300) + CSV.
#     Orientation: smallest x/y appear in the TOP-LEFT.
#     """
#     os.makedirs(save_dir, exist_ok=True)
#     xs = np.asarray(xs_all, dtype=int)
#     ys = np.asarray(ys_all, dtype=int)
#     v  = np.asarray(values_full, dtype=np.float32)
#     assert v.shape[0] == xs.shape[0] == ys.shape[0], "Length mismatch."

#     # Decide grid vs scatter
#     Xuniq = np.unique(xs); Yuniq = np.unique(ys)
#     all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
#     coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
#     full_grid = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

#     # --- Figure ---
#     fig, ax = plt.subplots(1, 1, figsize=(7, 6), dpi=300)
#     if full_grid:
#         Xsorted = np.sort(Xuniq)
#         Ysorted = np.sort(Yuniq)
#         H, W = len(Ysorted), len(Xsorted)
#         grid = np.zeros((H, W), dtype=np.float32)
#         x_pos = {x: i for i, x in enumerate(Xsorted)}
#         y_pos = {y: i for i, y in enumerate(Ysorted)}
#         for x, y, val in zip(xs, ys, v):
#             grid[y_pos[int(y)], x_pos[int(x)]] = val
#         im = ax.imshow(grid, origin="upper", cmap=cmap, aspect="auto")
#         plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     else:
#         sc = ax.scatter(xs, ys, c=v, s=4, cmap=cmap, linewidths=0)
#         plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
#         ax.invert_yaxis()
#     ax.set_title(f"Latent map (full) — {tag}")
#     ax.set_xlabel("x"); ax.set_ylabel("y")
#     ax.set_aspect('equal', adjustable='box')
#     fig.tight_layout()
#     png_path = os.path.join(save_dir, f"latent_full_{tag}.png")
#     fig.savefig(png_path, bbox_inches="tight")
#     plt.close(fig)

#     # --- CSV ---
#     import pandas as pd
#     df = pd.DataFrame({"x": xs, "y": ys, f"latent_{tag}": v})
#     csv_path = os.path.join(save_dir, f"latent_full_{tag}.csv")
#     df.to_csv(csv_path, index=False)

#     return png_path, csv_path

# -----------------------------
# Latent vs reference (PCA/cNMF) via GMM
# -----------------------------
def pick_latent_by_clustering_gmm(
    latents, xs_all, ys_all,
    roi_coords, roi_feats,  # ROI-only features (PCA/cNMF)
    k_range=(2, 12), criterion="bic", metric="ari", topn=3, seed=0
):
    """
    1) Cluster ROI PCA/cNMF features with GMM (auto-k via BIC/AIC).
    2) For each latent dimension: cluster its ROI values with GMM (auto-k).
    3) Score similarity (ARI/NMI); return top-n latent dims.
    """
    # Align ROI to latent order
    src_idx, mask = align_indices_by_coords(xs_all, ys_all, roi_coords)
    if mask.sum() == 0:
        raise RuntimeError("No coordinate overlap between latent coords and ROI coords.")
    roi_feats = np.asarray(roi_feats, dtype=np.float32)
    lab_ref, k_ref, _ = gmm_auto_k(roi_feats[mask], k_min=k_range[0], k_max=k_range[1],
                                   criterion=criterion, random_state=seed)

    scores, details = [], []
    for d in range(latents.shape[1]):
        v = latents[src_idx[mask], d]
        lab_lat, k_lat, _ = gmm_auto_k_1d(v, k_min=k_range[0], k_max=k_range[1],
                                          criterion=criterion, random_state=seed)
        s = clustering_similarity(lab_lat, lab_ref, metric=metric)
        scores.append((d, float(s), int(k_lat), int(k_ref)))
        details.append((d, s, v.copy(), lab_lat.copy(), lab_ref.copy(), mask.copy(), src_idx.copy()))
    scores.sort(key=lambda t: t[1], reverse=True)
    topdims = [dim for dim, *_ in scores[:topn]]
    details = [d for d in details if d[0] in topdims]
    details.sort(key=lambda t: dict((x[0], x[1]) for x in scores)[t[0]], reverse=True)
    return scores[:topn], details

def plot_latent_vs_ref(save_dir, tag, xs_roi, ys_roi,
                       latent_vals_roi, labels_ref_roi, title_ref="Reference clusters (ROI)"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)
    _grid_or_scatter(axes[0], xs_roi, ys_roi, latent_vals_roi, "Latent map (ROI)", cmap="RdBu")
    sc = axes[1].scatter(xs_roi, ys_roi, c=labels_ref_roi, s=6, cmap="tab20", linewidths=0, rasterized=True)
    axes[1].invert_yaxis()
    plt.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(title_ref)
    for ax in axes:
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.tight_layout()
    out = os.path.join(save_dir, f"latent_vs_ref_{tag}.pdf")
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close(fig)
    return out
# -----------------------------
# Synthetic element maps
# -----------------------------

def plot_synthetic_element_map_with_coords(
    coords_all,               # (N,2) int, from load_elements_csv
    elem_values_all,          # (N,E) float32
    elem_names,               # list of length E
    *,
    mode="single",            # 'single' or 'rgb'
    single_element=None,      # index or name, for mode='single'
    rgb_elements=None,        # list/tuple of 1–3 indices/names, for mode='rgb'
    roi_xrange=None,          # (xmin, xmax) half-open in coordinate space, e.g. (20, 90)
    roi_yrange=None,          # (ymin, ymax) half-open
    normalize_each=True,      # normalize selected channels within ROI to [0,1]
    cmap_single="viridis",    # colormap for single-channel map
    figsize=(6, 5),
    dpi=300,
    title=None,
    save_path=None
):
    """
    Plot a synthetic element map (single channel or RGB) over (x,y) coordinates.

    Parameters
    ----------
    coords_all : array-like, shape (N,2)
        Integer coordinates [x,y] for each pixel.
    elem_values_all : array-like, shape (N,E)
        Element values for each pixel (e.g. wt% or at%).
    elem_names : list of str
        Names of element columns, same order as elem_values_all columns.
    mode : {'single', 'rgb'}
        'single' -> plot one element channel as a scalar map (with colorbar).
        'rgb'    -> combine up to 3 channels into an RGB map.
    single_element : int or str
        Index or name of the element to plot when mode='single'.
    rgb_elements : list/tuple of 1–3 (int or str)
        Indices or names of elements used as (R,G,B) when mode='rgb'.
    roi_xrange : (xmin,xmax) or None
        Half-open range in x (coords). If None, use full range in data.
    roi_yrange : (ymin,ymax) or None
        Half-open range in y (coords). If None, use full range in data.
    normalize_each : bool
        If True, normalize each selected channel within ROI to [0,1].
    cmap_single : str or Colormap
        Colormap for single-channel mode.
    figsize, dpi : figure settings.
    title : str or None
        Optional title for the plot.
    save_path : str or None
        If provided, save the figure to this path (pdf/png/svg, etc.).

    Returns
    -------
    dict with keys:
        'mode' : 'single' or 'rgb'
        'used_elements' : list of element names used
        'roi_bounds' : (xmin, xmax, ymin, ymax)
        'figure' : path or None
    """
    coords_all = np.asarray(coords_all, int)
    V_all = np.asarray(elem_values_all, float)
    if coords_all.ndim != 2 or coords_all.shape[1] != 2:
        raise ValueError("coords_all must be shape (N,2)")
    if V_all.ndim != 2:
        raise ValueError("elem_values_all must be shape (N,E)")
    if V_all.shape[0] != coords_all.shape[0]:
        raise ValueError("coords_all and elem_values_all must have same number of rows (N).")

    xs_all = coords_all[:, 0]
    ys_all = coords_all[:, 1]

    # --- ROI mask ---
    m = np.ones(xs_all.shape[0], dtype=bool)
    if roi_xrange is not None:
        xmin, xmax = roi_xrange
        m &= (xs_all >= int(xmin)) & (xs_all < int(xmax))
    if roi_yrange is not None:
        ymin, ymax = roi_yrange
        m &= (ys_all >= int(ymin)) & (ys_all < int(ymax))

    if not np.any(m):
        raise ValueError("No points left after applying ROI ranges.")

    xs = xs_all[m]
    ys = ys_all[m]
    V = V_all[m, :]   # (M, E) in ROI

    # --- build grid from ROI coords ---
    Xuniq = np.sort(np.unique(xs))
    Yuniq = np.sort(np.unique(ys))
    W = len(Xuniq)
    H = len(Yuniq)
    x_to_col = {x: i for i, x in enumerate(Xuniq)}
    y_to_row = {y: i for i, y in enumerate(Yuniq)}

    # convenience: bounds for plotting
    x_min, x_max = Xuniq[0], Xuniq[-1]
    y_min, y_max = Yuniq[0], Yuniq[-1]

    used_elements = []

    if mode == "single":
        if single_element is None:
            raise ValueError("mode='single' requires single_element (index or name).")
        idx = _resolve_element_index(single_element, elem_names)
        used_elements = [elem_names[idx]]

        vals = V[:, idx].astype(float)  # (M,)
        if normalize_each:
            finite = np.isfinite(vals)
            if finite.any():
                vmin = np.nanmin(vals[finite])
                vmax = np.nanmax(vals[finite])
                if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                    vals = (vals - vmin) / (vmax - vmin + 1e-8)

        # fill grid with NaN then assign pixels
        grid = np.full((H, W), np.nan, dtype=float)
        for x, y, v in zip(xs, ys, vals):
            col = x_to_col[int(x)]
            row = y_to_row[int(y)]
            grid[row, col] = v

        # mask NaNs so they appear as background
        grid_masked = np.ma.masked_invalid(grid)

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        # extent: make axes show real coordinates
        extent = (x_min - 0.5, x_max + 0.5, y_max + 0.5, y_min - 0.5)
        im = ax.imshow(
            grid_masked,
            origin="upper",
            cmap=cmap_single,
            interpolation="nearest",
            extent=extent
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if title is None:
            ax.set_title(f"Element map: {elem_names[idx]}")
        else:
            ax.set_title(title)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(elem_names[idx])

    elif mode == "rgb":
        if rgb_elements is None or len(rgb_elements) == 0:
            raise ValueError("mode='rgb' requires rgb_elements (1–3 indices or names).")
        specs = list(rgb_elements)[:3]

        chan_idx = [_resolve_element_index(s, elem_names) for s in specs]
        used_elements = [elem_names[i] for i in chan_idx]

        # extract channels
        C = len(chan_idx)
        V_sel = V[:, chan_idx].astype(float)  # (M, C)

        if normalize_each:
            vmin = np.nanmin(V_sel, axis=0, keepdims=True)
            vmax = np.nanmax(V_sel, axis=0, keepdims=True)
            denom = np.maximum(vmax - vmin, 1e-8)
            V_sel = (V_sel - vmin) / denom

        # build (M,3) RGB array
        rgb_flat = np.zeros((V_sel.shape[0], 3), dtype=float)
        for i, ch in enumerate(range(C)):
            rgb_flat[:, i] = V_sel[:, ch]

        if C == 1:
            rgb_flat[:, 1] = rgb_flat[:, 0]
            rgb_flat[:, 2] = rgb_flat[:, 0]
        elif C == 2:
            rgb_flat[:, 2] = 0.5 * (rgb_flat[:, 0] + rgb_flat[:, 1])

        rgb_flat = np.clip(rgb_flat, 0.0, 1.0)

        # fill RGB grid
        grid_rgb = np.zeros((H, W, 3), dtype=float)
        grid_rgb[:] = np.nan
        for x, y, rgb in zip(xs, ys, rgb_flat):
            col = x_to_col[int(x)]
            row = y_to_row[int(y)]
            grid_rgb[row, col, :] = rgb

        # mask missing (NaN) pixels by setting them to black
        mask_nan = ~np.isfinite(grid_rgb).all(axis=2)
        grid_rgb[mask_nan] = 0.0  # black

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        extent = (x_min - 0.5, x_max + 0.5, y_max + 0.5, y_min - 0.5)
        ax.imshow(
            grid_rgb,
            origin="upper",
            interpolation="nearest",
            extent=extent
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        # if title is None:
        #     ax.set_title(f"Synthetic RGB element map: {used_elements}")
        # else:
        #     ax.set_title(title)
        if title is not None:
            ax.set_title(title)
        # (No colorbar for RGB)
    else:
        raise ValueError("mode must be 'single' or 'rgb'.")

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    return {
        "mode": mode,
        "used_elements": used_elements,
        "roi_bounds": (int(x_min), int(x_max), int(y_min), int(y_max)),
        "figure": save_path
    }
    
def synthetic_element_map(
    elem_values_roi,              # (M,E) in ROI order
    mode="sum",
    weights=None,                 # None or length-E array (for sum)
    rgb_elements=None,            # list/tuple of 1-3 indices (for rgb)
    normalize_each=True
):
    """
    Build a synthetic element map from multiple element channels (ROI only).

    mode="sum":
      Optionally normalize each channel to [0,1] (per ROI) then weighted sum.
      If weights is None, equal weights.

    mode="rgb":
      Use up to 3 channels as (R,G,B). Return (M,3) float32 in [0,1] for saving as color image.

    Returns:
      map_1d : (M,) if mode="sum"
      or
      map_rgb: (M,3) if mode="rgb"
    """
    V = np.asarray(elem_values_roi, dtype=np.float32)
    if normalize_each:
        vmin = np.nanmin(V, axis=0, keepdims=True)
        vmax = np.nanmax(V, axis=0, keepdims=True)
        denom = np.maximum(vmax - vmin, 1e-8)
        V = (V - vmin) / denom

    if mode == "sum":
        if weights is None:
            weights = np.ones(V.shape[1], dtype=np.float32) / float(V.shape[1])
        else:
            weights = np.asarray(weights, dtype=np.float32)
            weights = weights / (np.sum(weights) + 1e-8)
        m = V @ weights
        return m.astype(np.float32)
    elif mode == "rgb":
        if rgb_elements is None or len(rgb_elements) == 0:
            raise ValueError("rgb_elements must be 1–3 channel indices for mode='rgb'.")
        rgb_e = list(rgb_elements)[:3]
        C = len(rgb_e)
        out = np.zeros((V.shape[0], 3), dtype=np.float32)
        for i, ch in enumerate(rgb_e):
            out[:, i] = V[:, ch]
        if C == 1:
            out[:, 1] = out[:, 0]  # gray
            out[:, 2] = out[:, 0]
        elif C == 2:
            out[:, 2] = 0.5 * (out[:, 0] + out[:, 1])
        return np.clip(out, 0.0, 1.0)
    else:
        raise ValueError("mode must be 'sum' or 'rgb'.")

def plot_latent_vs_element(save_dir, tag, xs_roi, ys_roi,
                        latent_vals_roi, elem_vals_roi, elem_name, cmap = "gray"):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300)
    _grid_or_scatter(axes[0], xs_roi, ys_roi, latent_vals_roi, "Latent map (ROI)", cmap=cmap)
    axes[1].scatter(latent_vals_roi, elem_vals_roi, s=6, alpha=0.7, rasterized=True)
    axes[1].set_xlabel("latent value"); axes[1].set_ylabel(elem_name)
    good = np.isfinite(latent_vals_roi) & np.isfinite(elem_vals_roi)
    if good.sum() >= 5:
        r, _ = pearsonr(latent_vals_roi[good], elem_vals_roi[good])
        axes[1].set_title(f"Latent vs {elem_name} (Pearson r={r:.3f})")
    else:
        axes[1].set_title(f"Latent vs {elem_name} (insufficient valid points)")
    fig.tight_layout()
    out = os.path.join(save_dir, f"latent_vs_{elem_name}_{tag}.pdf")
    fig.savefig(out, bbox_inches="tight",format="pdf")
    plt.close(fig)
    return out

def save_rgb_map_png(save_dir, tag, xs_roi, ys_roi, rgb_flat):
    """
    Save an RGB element map (ROI) as PNG (dpi=300) with our orientation rule.
    """
    os.makedirs(save_dir, exist_ok=True)
    xs = np.asarray(xs_roi); ys = np.asarray(ys_roi)
    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

    fig, ax = plt.subplots(1, 1, figsize=(5, 4.5), dpi=300)
    if full:
        Xsorted = np.sort(Xuniq)
        Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.zeros((H, W, 3), dtype=np.float32)
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        for (x, y), rgb in zip(zip(xs, ys), rgb_flat):
            grid[y_pos[int(y)], x_pos[int(x)]] = rgb
        ax.imshow(grid, origin="upper", aspect="auto")
    else:
        ax.scatter(xs, ys, c=rgb_flat, s=6, rasterized=True)
        ax.invert_yaxis()
    ax.set_title("Synthetic element RGB (ROI)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    out = os.path.join(save_dir, f"element_rgb_{tag}.pdf")
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close(fig)
    return out

def save_single_element_map_png(
    save_dir,
    tag,
    xs_roi,
    ys_roi,
    elem_vals_roi,
    cmap="RdBu",
    bad_color="black",
    add_colorbar=True,
    vmin=None,
    vmax=None,
    robust=False,
    q_low=0.02,
    q_high=0.98,
    title=None,
):
    """
    Save a single-element scalar map (ROI) as PNG (dpi=300) with the same orientation rule as others.
    If you want to match a feature map's color *palette*, pass the same `cmap` name.
    If you also want to match the *scale*, pass the same `vmin`/`vmax`.

    Args
    ----
    save_dir : str
    tag      : str, used in filename e.g. 'Fe_roi'
    xs_roi, ys_roi : arrays of int coordinates (same length)
    elem_vals_roi  : array of float values (same length)
    cmap     : str, e.g. "RdBu", "gray", ...
    bad_color: "black" | "white" (applies to grid mode for NaNs)
    add_colorbar : bool
    vmin, vmax : float or None (if None and robust=True, use quantiles; else min/max)
    robust  : bool, use quantile-based limits if True
    q_low, q_high : float in [0,1], quantiles for robust limits
    title   : optional str for the figure title
    """
    import numpy as np
    import os
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    xs = np.asarray(xs_roi, dtype=int)
    ys = np.asarray(ys_roi, dtype=int)
    vals = np.asarray(elem_vals_roi, dtype=np.float32)

    # Decide color limits
    finite = np.isfinite(vals)
    if not np.any(finite):
        raise ValueError("All element values are NaN/inf; cannot plot.")
    if vmin is None or vmax is None:
        if robust:
            lo = np.quantile(vals[finite], q_low)
            hi = np.quantile(vals[finite], q_high)
        else:
            lo = np.nanmin(vals)
            hi = np.nanmax(vals)
        if vmin is None: vmin = float(lo)
        if vmax is None: vmax = float(hi)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            vmin, vmax = float(lo), float(hi)

    # Full grid or scatter?
    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

    fig, ax = plt.subplots(1, 1, figsize=(5, 4.5), dpi=300)
    if full:
        Xsorted = np.sort(Xuniq); Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.full((H, W), np.nan, dtype=np.float32)
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        for x, y, v in zip(xs, ys, vals):
            grid[y_pos[int(y)], x_pos[int(x)]] = v

        cmap_obj = plt.get_cmap(cmap).copy()
        if bad_color in ("black", "white"):
            cmap_obj.set_bad(bad_color)
        im = ax.imshow(np.ma.masked_invalid(grid), origin="upper", cmap=cmap_obj,
                    aspect="auto", vmin=vmin, vmax=vmax)
        if add_colorbar:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        sc = ax.scatter(xs, ys, c=vals, s=6, cmap=cmap, linewidths=0, vmin=vmin, vmax=vmax, rasterized=True)
        if add_colorbar:
            plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.invert_yaxis()  # keep (0,0) at top-left for scatter

    ax.set_title(title or f"Element map (ROI) — {tag}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()

    out = os.path.join(save_dir, f"element_single_{tag}.pdf")
    fig.savefig(out, bbox_inches="tight", format="pdf")
    plt.close(fig)
    return out, {"vmin": float(vmin), "vmax": float(vmax)}

# -----------------------------
# Orchestration
# -----------------------------
def run_latent_vs_pca_cnmf_gmm(
    out_dir,
    latents, xs_all, ys_all,
    roi_coords, roi_feats,
    kmin=2, kmax=12, criterion="bic", metric="ari", topn=3, seed=0
):
    """
    Select latent dims (top-n) whose ROI GMM clusters best match ROI PCA/cNMF GMM clusters.
    Saves per-latent ROI arrays and figures.
    """
    os.makedirs(out_dir, exist_ok=True)
    top, details = pick_latent_by_clustering_gmm(
        latents, xs_all, ys_all, roi_coords, roi_feats,
        k_range=(kmin, kmax), criterion=criterion, metric=metric, topn=topn, seed=seed
    )
    figs = []
    for (d, score, v_roi, lab_lat, lab_ref, mask, src_idx) in details:
        xs_roi = roi_coords[:, 0][mask].astype(int)
        ys_roi = roi_coords[:, 1][mask].astype(int)
        tag = f"d{d}_{metric}{score:.3f}"
        figs.append(
            plot_latent_vs_ref(out_dir, tag, xs_roi, ys_roi, v_roi, lab_ref, title_ref="ROI reference clusters")
        )
        np.save(os.path.join(out_dir, f"latent_d{d}_roi.npy"), v_roi.astype(np.float32))
        np.save(os.path.join(out_dir, f"latent_d{d}_full.npy"), latents[:, d].astype(np.float32))
        save_full_latent_map(out_dir, f"d{d}", xs_all, ys_all, latents[:, d], cmap="RdBu")
    report = {"top_latent_by_cluster": [{"dim": int(d), "score": float(s), "k_lat": int(kl), "k_ref": int(kr)}
                                        for (d, s, kl, kr) in top]}
    with open(os.path.join(out_dir, "report_cluster.json"), "w") as f:
        json.dump(report, f, indent=2)
    return figs, report

# -----------------------------
# Metrics for correlation between element and latent features
# -----------------------------
def _safe_pair(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m], int(m.sum())

def score_pearson(x, y):
    x, y, n = _safe_pair(x, y)
    if n < 5: return np.nan
    r, _ = pearsonr(x, y)
    return float(r)

def score_spearman(x, y):
    x, y, n = _safe_pair(x, y)
    if n < 5: return np.nan
    r, _ = spearmanr(x, y)
    return float(r)

def score_kendall(x, y):
    x, y, n = _safe_pair(x, y)
    if n < 5: return np.nan
    r, _ = kendalltau(x, y, variant="b")
    return float(r)

def score_mutual_info(x, y, n_neighbors=7, random_state=0):
    # Nonlinear dependency measure (>=0)
    x, y, n = _safe_pair(x, y)
    if n < 20: return np.nan
    X = x.reshape(-1, 1)
    mi = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=random_state)
    return float(mi[0])

def score_distance_correlation(x, y):
    # Székely–Rizzo distance correlation ∈[0,1]; 0 means independence (in the overall sense)
    x, y, n = _safe_pair(x, y)
    if n < 5: return np.nan
    X = x[:, None]; Y = y[:, None]
    a = np.abs(X - X.T)
    b = np.abs(Y - Y.T)
    A = a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()
    B = b - b.mean(0, keepdims=True) - b.mean(1, keepdims=True) + b.mean()
    dCov2 = (A * B).mean()
    dVarX = (A * A).mean()
    dVarY = (B * B).mean()
    if dVarX <= 0 or dVarY <= 0: return 0.0
    return float(np.sqrt(max(dCov2, 0.0) / np.sqrt(dVarX * dVarY)))

def _rbf_kernel(v, sigma=None):
    v = np.asarray(v, dtype=np.float64).reshape(-1, 1)
    if sigma is None:
        pd = np.abs(v - v.T)
        med = np.median(pd[pd > 0]) if np.any(pd > 0) else 1.0
        sigma = med if med > 0 else 1.0
    K = np.exp(- (v - v.T)**2 / (2.0 * sigma**2 + 1e-12))
    return K

def score_hsic(x, y, sigma_x=None, sigma_y=None):
    # Unbiased HSIC (RBF), >=0; the larger the value, the stronger the dependence.
    x, y, n = _safe_pair(x, y)
    if n < 5: return np.nan
    K = _rbf_kernel(x, sigma_x)
    L = _rbf_kernel(y, sigma_y)
    H = np.eye(n) - np.ones((n, n))/n
    KH = K @ H; LH = L @ H
    hsic = np.trace(KH @ LH) / ((n-1)**2)
    return float(max(hsic, 0.0))

def score_partial_pearson_spatial(x, y, xs, ys, poly_deg=1):
    """
    After removing the spatial trend using a polynomial regression of (x,y), the Pearson regression is then calculated.
    poly_deg=1/2/3 corresponds to the linear/quadratic/cubic terms, respectively.
    """
    x = np.asarray(x, float); y = np.asarray(y, float)
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(xs) & np.isfinite(ys)
    x = x[m]; y = y[m]; xs = xs[m]; ys = ys[m]
    if x.size < 10: return np.nan
    cols = [np.ones_like(xs)]
    if poly_deg >= 1: cols += [xs, ys]
    if poly_deg >= 2: cols += [xs**2, xs*ys, ys**2]
    if poly_deg >= 3: cols += [xs**3, (xs**2)*ys, xs*(ys**2), ys**3]
    Xd = np.vstack(cols).T
    beta_x, *_ = np.linalg.lstsq(Xd, x, rcond=None)
    beta_y, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    rx = x - Xd @ beta_x
    ry = y - Xd @ beta_y
    r, _ = pearsonr(rx, ry)
    return float(r)

def _slug(s: str) -> str:
    """Safe tag for filenames."""
    return (
        str(s)
        .replace(" ", "")
        .replace("/", "-")
        .replace("\\", "-")
        .replace(",", "_")
        .replace(";", "_")
        .replace(":", "_")
    )
def _resolve_element_index(single_element, elem_names):
    """
    Map an element spec (int index or string name/partial) to a valid channel index.
    Raises a clear ValueError if not found.
    """
    if isinstance(single_element, int):
        if 0 <= single_element < len(elem_names):
            return single_element
        raise ValueError(f"single_element index {single_element} out of range [0, {len(elem_names)-1}]")
    if isinstance(single_element, str):
        target = single_element.strip().lower()
        # exact (case-insensitive) match first
        for i, nm in enumerate(elem_names):
            if nm.lower() == target:
                return i
        # fallback: substring match
        cands = [i for i, nm in enumerate(elem_names) if target in nm.lower()]
        if len(cands) == 1:
            return cands[0]
        elif len(cands) > 1:
            raise ValueError(f"Ambiguous element name '{single_element}'. Candidates: {[elem_names[i] for i in cands]}")
        else:
            raise ValueError(f"Element '{single_element}' not found in elem_names: {elem_names}")
    raise TypeError("single_element must be an int (index) or str (name).")

def run_latent_vs_elements(
    out_dir,
    latents, xs_all, ys_all,
    elem_coords_all, elem_values_all, elem_names,
    roi_xrange=None, roi_yrange=None,
    synth_mode="sum", weights=None, rgb_elements=None,
    cmap="RdBu",
    topn=3,
    metrics=("pearson","spearman","kendall","mi","dcorr","hsic","pp_spatial"),
    bad_color="black",
    single_element=None,
    normalize_single=True,
    metric_caps=None,          # NEW: dict of caps per metric
    plot_scatter_cap=50000,    # NEW: cap for plot scatters to keep PDFs light
    seed=0
):
    """
    Batch-friendly version: caps heavy metrics & rasterizes/subsamples plots.
    Default caps: {'hsic':5000, 'dcorr':5000, 'kendall':20000, 'mi':20000, 'pp_spatial':20000}
    """
    # sensible defaults for big-O metrics
    if metric_caps is None:
        metric_caps = {"hsic": 5000, "dcorr": 5000, "kendall": 20000, "mi": 20000, "pp_spatial": 20000}

    os.makedirs(out_dir, exist_ok=True)
    xs_all = np.asarray(xs_all, dtype=int)
    ys_all = np.asarray(ys_all, dtype=int)

    # Align to latent order
    src_idx, valid = align_indices_by_coords(xs_all, ys_all, elem_coords_all)
    xs_elem = elem_coords_all[:, 0].astype(int)
    ys_elem = elem_coords_all[:, 1].astype(int)

    # Synthesis tag
    if synth_mode.lower() == "rgb":
        if rgb_elements is None or len(rgb_elements) != 3:
            raise ValueError("For synth_mode='rgb', provide rgb_elements as a 3-tuple of element names.")
        r, g, b = rgb_elements
        synth_tag = f"rgb-{_slug(r)}_{_slug(g)}_{_slug(b)}"
    elif synth_mode.lower() == "single":
        if single_element is None:
            raise ValueError("For synth_mode='single', provide single_element (name or index).")
        e_idx = _resolve_element_index(single_element, elem_names)
        synth_tag = f"single-{_slug(str(elem_names[e_idx]))}"
    else:
        synth_tag = "sum-auto" if weights is None else f"sum-{_slug('_'.join([f'{w:.3f}' for w in np.asarray(weights).ravel().tolist()]))}"

    # ROI
    roi_mask = roi_mask_from_ranges(xs_elem, ys_elem, roi_xrange, roi_yrange)
    roi_mask &= valid
    if roi_mask.sum() == 0:
        raise RuntimeError("ROI selection returned zero valid samples.")
    idx = src_idx[roi_mask]
    elem_roi = elem_values_all[roi_mask]
    xs_roi = xs_elem[roi_mask]
    ys_roi = ys_elem[roi_mask]

    # Build synthetic/element map
    if synth_mode == "rgb":
        synth = synthetic_element_map(elem_roi, mode="rgb", rgb_elements=rgb_elements, normalize_each=True)
        luminance = 0.2126 * synth[:, 0] + 0.7152 * synth[:, 1] + 0.0722 * synth[:, 2]
        scalar_map = luminance.astype(np.float32)
        elem_label_for_plot = f"synthetic({synth_mode})"
    elif synth_mode.lower() == "single":
        e_idx = _resolve_element_index(single_element, elem_names)
        v = elem_roi[:, e_idx].astype(np.float32)
        if normalize_single:
            vmin = np.nanmin(v); vmax = np.nanmax(v)
            if np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
                v = (v - vmin) / (vmax - vmin)
        scalar_map = v
        elem_label_for_plot = elem_names[e_idx]
        single_fig_path, single_limits = save_single_element_map_png(
            save_dir=out_dir, tag=f"{_slug(elem_label_for_plot)}_roi",
            xs_roi=xs_roi, ys_roi=ys_roi, elem_vals_roi=scalar_map,
            cmap=cmap, bad_color=bad_color, add_colorbar=True,
            robust=True, q_low=0.02, q_high=0.98,
            title=f"Element map (ROI) — {elem_label_for_plot}"
        )
    else:
        synth = synthetic_element_map(elem_roi, mode="sum", weights=weights, normalize_each=True)
        scalar_map = synth
        elem_label_for_plot = f"synthetic({synth_mode})"

    # ----- Score each latent (with metric-specific caps) -----
    records = []
    for d in range(latents.shape[1]):
        v_lat_full = latents[idx, d]

        rec = {"dim": int(d)}
        for m in metrics:
            cap = _cap_for_metric(m, metric_caps)
            if m == "pp_spatial":
                x2, y2, xs2, ys2 = _cap_pair(v_lat_full, scalar_map, xs_roi, ys_roi, cap=cap, seed=seed)
                s = score_partial_pearson_spatial(x2, y2, xs2, ys2, poly_deg=1)
            else:
                x2, y2, _, _ = _cap_pair(v_lat_full, scalar_map, None, None, cap=cap, seed=seed)
                if m == "pearson":   s = score_pearson(x2, y2)
                elif m == "spearman":s = score_spearman(x2, y2)
                elif m == "kendall": s = score_kendall(x2, y2)
                elif m == "mi":      s = score_mutual_info(x2, y2, n_neighbors=7, random_state=seed)
                elif m == "dcorr":   s = score_distance_correlation(x2, y2)
                elif m == "hsic":    s = score_hsic(x2, y2)
                else:                s = np.nan
            rec[m] = s
        records.append(rec)

    # Rankings
    rankings = {}
    for m in metrics:
        vals = []
        for r in records:
            s = r.get(m, np.nan)
            key = (np.abs(s) if m in ("pearson","spearman","kendall","pp_spatial") else s)
            key = -np.inf if not np.isfinite(key) else key
            vals.append((r["dim"], s, key))
        vals.sort(key=lambda t: t[2], reverse=True)
        rankings[m] = vals[:topn]

    # ----- Save figures/arrays (avoid duplicates) -----
    seen = set()
    figs = []
    # Subsample points for scatter plots
    plot_idx = _subsample_indices(len(xs_roi), plot_scatter_cap, seed)
    xs_plot, ys_plot = xs_roi[plot_idx], ys_roi[plot_idx]
    scalar_plot = scalar_map[plot_idx]

    for m in metrics:
        for dim, score, _ in rankings[m]:
            if dim in seen: continue
            seen.add(dim)
            score_str = f"{(score if np.isfinite(score) else float('nan')):.3f}"
            tag = f"{synth_tag}_d{dim}_{m}{score_str}"

            v_lat_plot = latents[idx, dim][plot_idx]
            figs.append(
                plot_latent_vs_element(out_dir, tag, xs_plot, ys_plot,
                                       v_lat_plot, scalar_plot, elem_name=elem_label_for_plot, cmap=cmap)
            )
            np.save(os.path.join(out_dir, f"{synth_tag}_latent_d{dim}_roi_vs_synth_{m}.npy"),
                    latents[idx, dim].astype(np.float32))
            save_full_latent_map(out_dir, f"{synth_tag}_d{dim}", xs_all, ys_all,
                                 latents[:, dim], cmap=cmap, bad_color=bad_color)

    report = {
        "synth_mode": synth_mode,
        "synth_tag": synth_tag,
        "roi": {"x_range": roi_xrange, "y_range": roi_yrange, "n": int(roi_mask.sum())},
        "metrics": list(metrics),
        "elements": list(elem_names),
        "rgb_elements": (list(rgb_elements) if (synth_mode.lower()=="rgb" and rgb_elements is not None) else None),
        "weights": (np.asarray(weights).ravel().tolist() if (synth_mode.lower()=="sum" and weights is not None) else None),
        "single_element": (
            {
                "index": int(_resolve_element_index(single_element, elem_names)),
                "name": str(elem_names[_resolve_element_index(single_element, elem_names)])
            } if synth_mode.lower() == "single" else None
        ),
        "rankings": {
            m: [{"dim": int(d), "score": (None if not np.isfinite(s) else float(s))} for d, s, _ in rankings[m]]
            for m in metrics
        },
        "metric_caps": metric_caps,
        "plot_scatter_cap": int(plot_scatter_cap),
    }

    report_path = os.path.join(out_dir, f"report_elements_multi_metric__{synth_tag}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    try:
        df = pd.DataFrame.from_records(records)
        if "pearson" in df.columns:
            df = df.reindex(df["pearson"].abs().sort_values(ascending=False).index)
        df.to_csv(os.path.join(out_dir, "element_latent_scores.csv"), index=False)
    except Exception:
        pass

    if synth_mode == "rgb":
        figs.append(save_rgb_map_png(out_dir, "rgb", xs_plot, ys_plot,
                                     synthetic_element_map(elem_roi[plot_idx], mode="rgb",
                                                           rgb_elements=rgb_elements, normalize_each=True)))
    elif synth_mode.lower() == "single":
        figs.append(single_fig_path)

    return figs, report


# def save_bandcontrast_gray_png(
#     save_dir,
#     tag,
#     xs_roi,
#     ys_roi,
#     bc_roi,
#     cmap="gray",
#     bad_color="black",
#     add_colorbar=True
# ):
#     """
#     Save a grayscale BandContrast map (ROI) as PNG (dpi=300) with our orientation rule.
#     (0,0) appears at top-left. Each bandcontrast value maps to a grayscale level.
#     Missing pixels (NaN) are shown in `bad_color` for grid mode.

#     Args
#     ----
#     save_dir : str
#     tag      : str, used in filename e.g. 'bandcontrast_roi'
#     xs_roi, ys_roi : arrays of int coordinates (same length)
#     bc_roi   : array of float bandcontrast values (same length)
#     cmap     : str, grayscale colormap, default "gray"
#     bad_color: "black" | "white" | "transparent"  (grid mode only)
#     add_colorbar : bool, show colorbar
#     """
#     os.makedirs(save_dir, exist_ok=True)
#     xs = np.asarray(xs_roi)
#     ys = np.asarray(ys_roi)
#     vals = np.asarray(bc_roi, dtype=np.float32)

#     Xuniq = np.unique(xs)
#     Yuniq = np.unique(ys)
#     all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
#     coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
#     full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

#     fig, ax = plt.subplots(1, 1, figsize=(5, 4.5), dpi=300)

#     if full:
#         # Assemble grid
#         Xsorted = np.sort(Xuniq)
#         Ysorted = np.sort(Yuniq)
#         H, W = len(Ysorted), len(Xsorted)
#         grid = np.full((H, W), np.nan, dtype=np.float32)
#         x_pos = {x: i for i, x in enumerate(Xsorted)}
#         y_pos = {y: i for i, y in enumerate(Ysorted)}
#         for (x, y, v) in zip(xs, ys, vals):
#             grid[y_pos[int(y)], x_pos[int(x)]] = v

#         cmap_obj = plt.get_cmap(cmap).copy()
#         if bad_color in ("black", "white"):
#             cmap_obj.set_bad(bad_color)
#         im = ax.imshow(np.ma.masked_invalid(grid), origin="upper", cmap=cmap_obj, aspect="auto")
#         if add_colorbar:
#             plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
#     else:
#         sc = ax.scatter(xs, ys, c=vals, s=6, cmap=cmap, linewidths=0, rasterized=True)
#         if add_colorbar:
#             plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
#         ax.invert_yaxis()  # keep (0,0) at top-left for scatter

#     # ax.set_title("BandContrast (ROI)")
#     ax.set_xlabel("x"); ax.set_ylabel("y")
#     ax.set_aspect("equal", adjustable="box")
#     fig.tight_layout()
    
#     out = os.path.join(save_dir, f"bandcontrast_gray_{tag}.pdf")
#     fig.savefig(out, bbox_inches="tight",format="pdf")
#     plt.close(fig)
#     return out
def save_bandcontrast_roi(
    out_dir: str,
    tag: str,
    bc_coords_all,          # array-like (N,2) int: columns [x, y]
    bc_values_all,          # array-like (N,) float
    roi_xrange=None,        # (xmin, xmax) half-open [xmin, xmax)
    roi_yrange=None,        # (ymin, ymax) half-open [ymin, ymax)
    cmap="gray",
    bad_color="black",
    add_colorbar=True,
    # typography / layout
    title="BandContrast (ROI)",
    title_fs=16,
    label_fs=14,
    tick_fs=12,
    cbar_tick_fs=12,
    cbar_label=None,        # e.g., "Band Contrast (a.u.)"
    cbar_label_fs=14,
    figsize=(5.5, 5.0),
    dpi=300,
    # output
    fmt="pdf"               # "pdf" | "png" | "svg"
):
    """
    Save a BandContrast ROI map to disk.
    - Keeps (0,0) at top-left.
    - If ROI is a full rectangular grid -> imshow with NaN handling.
      Otherwise -> scatter with inverted y-axis.
    """
    os.makedirs(out_dir, exist_ok=True)
    coords = np.asarray(bc_coords_all, dtype=int)
    xs_bc = coords[:, 0]
    ys_bc = coords[:, 1]
    vals  = np.asarray(bc_values_all, dtype=np.float32)

    # --- ROI mask (half-open intervals like numpy slicing) ---
    

    m =roi_mask_from_ranges(xs_bc, ys_bc, roi_xrange, roi_yrange)
    if not np.any(m):
        raise RuntimeError("ROI selection returned zero samples.")

    xs = xs_bc[m]
    ys = ys_bc[m]
    v  = vals[m]

    # --- full-grid or scattered? ---
    Xuniq = np.unique(xs)
    Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords_roi = {(int(x), int(y)) for x, y in zip(xs, ys)}
    is_full_grid = (coords_roi == all_pairs) and (len(coords_roi) == len(Xuniq) * len(Yuniq))

    # --- plot ---
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    # --- plot ---
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    cbar = None

    if is_full_grid:
        Xsorted = np.sort(Xuniq); Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.full((H, W), np.nan, dtype=np.float32)
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        for (x, y, val) in zip(xs, ys, v):
            grid[y_pos[int(y)], x_pos[int(x)]] = val

        cmap_obj = plt.get_cmap(cmap).copy()
        if bad_color in ("black", "white"):
            cmap_obj.set_bad(bad_color)
        im = ax.imshow(
            np.ma.masked_invalid(grid),
            origin="upper",
            cmap=cmap_obj,
            aspect="equal",
            interpolation="nearest"
        )

        if add_colorbar:
            # 🔹 keep the height of cbar and axes_1
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="3%", pad=0.15)  
            cbar = fig.colorbar(im, cax=cax)

    else:
        sc = ax.scatter(xs, ys, c=v, s=6, cmap=cmap, linewidths=0, rasterized=True)
        ax.invert_yaxis()  # keep (0,0) at top-left
        ax.set_aspect("equal", adjustable="box")

        if add_colorbar:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="3%", pad=0.15)
            cbar = fig.colorbar(sc, cax=cax)

    # labels & ticks
    # ax.set_xlabel("x", fontsize=label_fs, labelpad=8)
    # ax.set_ylabel("y", fontsize=label_fs, labelpad=8)
    # ax.tick_params(axis='both', which='major', labelsize=tick_fs, length=4, width=0.8)

    # if cbar is not None:
    #     cbar.ax.tick_params(labelsize=cbar_tick_fs)
    #     if cbar_label:
    #         cbar.set_label(cbar_label, fontsize=cbar_label_fs)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"bandcontrast_roi_{tag}.{fmt.lower()}")
    fig.savefig(out_path, bbox_inches="tight", format=fmt.lower(),
                dpi=(dpi if fmt.lower() == "png" else None))
    plt.close(fig)
    return out_path


def run_latent_vs_bandcontrast(
    out_dir,
    latents,
    xs_all, ys_all,
    bc_coords_all,
    bc_values_all,
    roi_xrange=None, roi_yrange=None,
    cmap="gray",
    topn=3,
    metrics=("pearson","spearman","kendall","mi","dcorr","hsic","pp_spatial"),
    bad_color="black",
    metric_caps=None,          # NEW
    plot_scatter_cap=50000,    # NEW
    seed=0
):
    """
    Batch-friendly version: caps heavy metrics & rasterizes/subsamples plots.
    """
    if metric_caps is None:
        metric_caps = {"hsic": 5000, "dcorr": 5000, "kendall": 20000, "mi": 20000, "pp_spatial": 20000}

    os.makedirs(out_dir, exist_ok=True)
    xs_all = np.asarray(xs_all, dtype=int)
    ys_all = np.asarray(ys_all, dtype=int)

    # Align BC coordinates to latent order
    src_idx, valid = align_indices_by_coords(xs_all, ys_all, bc_coords_all)
    xs_bc = bc_coords_all[:, 0].astype(int)
    ys_bc = bc_coords_all[:, 1].astype(int)

    # ROI
    roi_mask = roi_mask_from_ranges(xs_bc, ys_bc, roi_xrange, roi_yrange)
    roi_mask &= valid
    if roi_mask.sum() == 0:
        raise RuntimeError("ROI selection returned zero valid samples for BandContrast.")
    idx = src_idx[roi_mask]
    xs_roi = xs_bc[roi_mask]
    ys_roi = ys_bc[roi_mask]
    bc_roi = bc_values_all[roi_mask].astype(np.float32)

    figs = []
    figs.append(save_bandcontrast_gray_png(out_dir, "roi", xs_roi, ys_roi, bc_roi, cmap=cmap,
                                           bad_color=bad_color, add_colorbar=True))

    # ----- Score each latent (with metric-specific caps) -----
    records = []
    for d in range(latents.shape[1]):
        v_lat_full = latents[idx, d]
        rec = {"dim": int(d)}
        for m in metrics:
            cap = _cap_for_metric(m, metric_caps)
            if m == "pp_spatial":
                x2, y2, xs2, ys2 = _cap_pair(v_lat_full, bc_roi, xs_roi, ys_roi, cap=cap, seed=seed)
                s = score_partial_pearson_spatial(x2, y2, xs2, ys2, poly_deg=1)
            else:
                x2, y2, _, _ = _cap_pair(v_lat_full, bc_roi, None, None, cap=cap, seed=seed)
                if m == "pearson":   s = score_pearson(x2, y2)
                elif m == "spearman":s = score_spearman(x2, y2)
                elif m == "kendall": s = score_kendall(x2, y2)
                elif m == "mi":      s = score_mutual_info(x2, y2, n_neighbors=7, random_state=seed)
                elif m == "dcorr":   s = score_distance_correlation(x2, y2)
                elif m == "hsic":    s = score_hsic(x2, y2)
                else:                s = np.nan
            rec[m] = s
        records.append(rec)

    # Rankings
    rankings = {}
    for m in metrics:
        vals = []
        for r in records:
            s = r.get(m, np.nan)
            key = (np.abs(s) if m in ("pearson","spearman","kendall","pp_spatial") else s)
            key = -np.inf if not np.isfinite(key) else key
            vals.append((r["dim"], s, key))
        vals.sort(key=lambda t: t[2], reverse=True)
        rankings[m] = vals[:topn]

    # ----- Save figures/arrays (avoid duplicates) -----
    seen = set()
    plot_idx = _subsample_indices(len(xs_roi), plot_scatter_cap, seed)
    xs_plot, ys_plot = xs_roi[plot_idx], ys_roi[plot_idx]
    bc_plot = bc_roi[plot_idx]
    for m in metrics:
        for dim, score, _ in rankings[m]:
            if dim in seen: continue
            seen.add(dim)
            tag = f"d{dim}_{m}{(score if np.isfinite(score) else float('nan')):.3f}"
            v_lat_plot = latents[idx, dim][plot_idx]
            figs.append(
                plot_latent_vs_element(out_dir, tag, xs_plot, ys_plot, v_lat_plot, bc_plot,
                                       elem_name="BandContrast", cmap=cmap)
            )
            np.save(os.path.join(out_dir, f"latent_d{dim}_roi_vs_bandcontrast_{m}.npy"),
                    latents[idx, dim].astype(np.float32))
            save_full_latent_map(out_dir, f"d{dim}", xs_all, ys_all, latents[:, dim],
                                 cmap=cmap, bad_color=bad_color)

    report = {
        "roi": {"x_range": roi_xrange, "y_range": roi_yrange, "n": int(roi_mask.sum())},
        "target": "BandContrast",
        "metrics": list(metrics),
        "rankings": {m: [{"dim": int(d), "score": (None if not np.isfinite(s) else float(s))}
                        for d, s, _ in rankings[m]] for m in metrics},
        "metric_caps": metric_caps,
        "plot_scatter_cap": int(plot_scatter_cap),
    }
    with open(os.path.join(out_dir, "report_bandcontrast_multi_metric.json"), "w") as f:
        json.dump(report, f, indent=2)

    try:
        df = pd.DataFrame.from_records(records)
        if "pearson" in df.columns:
            df = df.reindex(df["pearson"].abs().sort_values(ascending=False).index)
        df.to_csv(os.path.join(out_dir, "bandcontrast_latent_scores.csv"), index=False)
    except Exception:
        pass

    return figs, report

# -------- Align a source map to latent order --------
def align_to_latent_order(xs_all, ys_all, y_coords_all, y_values_all, fill_value=np.nan):
    """
    xs_all, ys_all        : 1D int arrays (latent grid order)
    y_coords_all          : (M,2) int, source coords (e.g., element map, bandcontrast, etc.)
    y_values_all          : (M,) or (M,E) float
    Returns:
    y_aligned           : (N,) or (N,E) aligned to latent order; fill_value where missing
    valid_src_mask      : (N,) bool where a source value existed
    src_idx_for_latent  : (N,) int, source index or -1 if missing
    """
    xs_all = np.asarray(xs_all, dtype=int).ravel()
    ys_all = np.asarray(ys_all, dtype=int).ravel()
    y_coords_all = np.asarray(y_coords_all, dtype=int)
    y_values_all = np.asarray(y_values_all)

    # map src -> latent order
    src_idx_for_latent, valid = align_indices_by_coords(
        src_x=y_coords_all[:,0],
        src_y=y_coords_all[:,1],
        tgt_coords=np.column_stack([xs_all, ys_all])
    )

    if y_values_all.ndim == 1:
        y_aligned = np.full(xs_all.shape[0], fill_value, dtype=float)
        y_aligned[valid] = y_values_all[src_idx_for_latent[valid]]
    else:
        E = y_values_all.shape[1]
        y_aligned = np.full((xs_all.shape[0], E), fill_value, dtype=float)
        y_aligned[valid,:] = y_values_all[src_idx_for_latent[valid], :]

    return y_aligned, valid, src_idx_for_latent

# -------- Pick one target channel if y_aligned is 2D --------
def pick_target_channel(y_aligned, names=None, which=0):
    """
    y_aligned : (N,) or (N,E)
    which     : int index or str (looked up in 'names')
    names     : optional list[str] for column lookup when 'which' is str
    """
    ya = np.asarray(y_aligned)
    if ya.ndim == 1:
        return ya
    if isinstance(which, str):
        if not names:
            raise ValueError("names list required when selecting by string.")
        try:
            which = names.index(which)
        except ValueError:
            raise ValueError(f"'{which}' not found in names={names}")
    return ya[:, int(which)]

# -------- Build supervised dataset with ROI + NaN handling + optional capping --------
def build_supervised_xy(
    L, xs_all, ys_all,
    y_coords_all, y_values_all,
    *,
    y_channel=None,             # None -> keep as 1D if already 1D; int or str to select a column
    y_names=None,               # optional names list for string selection
    roi_xrange=None, roi_yrange=None,
    dropna=True,
    cap=None,                   # optional subsample cap (uses your _cap_pair)
    seed=0
):
    """
    Returns:
      X   : (M, D) latent features after ROI/NaN/cap
      y   : (M,)   aligned target vector
      mask: (N,)   boolean mask applied to original rows (before cap)
      idx : (M,)   indices into original rows after all filtering + cap
    """
    xs_all = np.asarray(xs_all, dtype=int)
    ys_all = np.asarray(ys_all, dtype=int)
    L = np.asarray(L, dtype=float)

    # 1) ROI on latent grid (your helper uses half-open [min,max))
    mask_roi = roi_mask_from_ranges(xs_all, ys_all, x_range=roi_xrange, y_range=roi_yrange)

    # 2) Align source target to latent order
    y_aligned, valid_src, _ = align_to_latent_order(xs_all, ys_all, y_coords_all, y_values_all)

    # 3) If multi-channel, pick a single response
    y_vec = pick_target_channel(y_aligned, names=y_names, which=y_channel) if y_aligned.ndim == 2 else y_aligned

    # 4) Validity mask: ROI & finite row in L & finite y
    row_finite = np.isfinite(L).all(axis=1)
    y_finite   = np.isfinite(y_vec)
    mask = mask_roi & row_finite & y_finite & valid_src

    # 5) Slice
    X = L[mask, :]
    y = y_vec[mask]
    base_idx = np.where(mask)[0]

    # 6) Optional cap (use your _cap_pair so behavior stays consistent)
    if cap is not None and cap > 0 and len(y) > cap:
        # _cap_pair expects numeric x,y (and can carry xs/ys); we just use it to select indices
        x2, y2, _, _ = _cap_pair(
            X[:, 0], y,  # only to drive the selection; selection is random by _subsample_indices
            xs=None, ys=None, cap=cap, seed=seed
        )
        # figure out which rows were kept by matching values+order; faster way is to reuse _subsample_indices directly:
        keep = _subsample_indices(len(y), cap, seed)
        X = X[keep, :]
        y = y[keep]
        idx = base_idx[keep]
    else:
        idx = base_idx

    if dropna:
        return X, y, mask, idx
    else:
        # keep original shapes—y_aligned as produced; mask shows usefulness
        return L, y_vec, mask, idx



# ----------------------------------------------------
# 1) Variance sorting + line graph
# ----------------------------------------------------
def compute_variance_ranking(L, ddof=0):
    L = np.asarray(L, float)
    var = np.nanvar(L, axis=0, ddof=ddof)
    idx_sorted = np.argsort(var)[::-1]
    var_sorted = var[idx_sorted]
    total = var_sorted.sum() if var_sorted.sum() > 0 else 1.0
    cum_share = np.cumsum(var_sorted) / total
    return var_sorted, idx_sorted, cum_share

def plot_variance_curve(
    L, k=None, percentile=None, logy=False, annotate=True,
    figsize=(7,4.2), dpi=300, save_path=None, print_top=None
):
    var_sorted, idx_sorted, cum_share = compute_variance_ranking(L)
    D = len(var_sorted)
    if (k is not None) and (percentile is not None):
        raise ValueError("You can only choose one of k and percentile.")
    if k is None and percentile is None:
        percentile = 10.0
    if percentile is not None:
        k = max(1, min(D, int(np.ceil(D * (percentile / 100.0)))))
    else:
        k = max(1, min(D, int(k)))
        
    if isinstance(print_top, int) and print_top > 0:
        kk = min(print_top, D)
        print(f"[variance] top-{kk} feature indices (original column ids):")
        for i in range(kk):
            print(f"  {i+1:>3d}. idx={idx_sorted[i]}  var={var_sorted[i]:.6g}")

    x = np.arange(1, D+1)
    fig, ax1 = plt.subplots(figsize=figsize, dpi=dpi)
    ln1, = ax1.plot(x, var_sorted, lw=1.5, label="Feature variance (sorted)")
    ax1.set_xlabel("Feature rank (by variance)")
    ax1.set_ylabel("Variance")
    if logy:
        ax1.set_yscale("log")

    ax2 = ax1.twinx()
    ln2, = ax2.plot(x, cum_share*100.0, lw=1.5, linestyle="--", label="Cumulative variance share")
    ax2.set_ylabel("Cumulative variance (%)")
    ax2.set_ylim(0, 105)

    ax1.axvline(k, color="C3", lw=1.2, linestyle=":")
    ax2.axhline(cum_share[k-1]*100.0, color="C3", lw=1.2, linestyle=":")
    ax1.fill_between(x[:k], var_sorted[:k], np.zeros_like(var_sorted[:k]), color="C0", alpha=0.15)

    if annotate:
        ax2.text(k, min(100, cum_share[k-1]*100.0)+3,
                 f"Top-{k} ({k/D*100:.1f}%) → cum={cum_share[k-1]*100:.1f}%",
                 ha="left", va="bottom", fontsize=9)

    lines, labs = [ln1, ln2], [ln1.get_label(), ln2.get_label()]
    ax1.legend(lines, labs, loc="lower right", frameon=True)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    return idx_sorted[:k]  # # Returns the original column indexes of the top k columns (sorted in descending order of variance)

# ----------------------------------------------------
# 2) Unsupervised pre-screening: cut off the top k or top p% based on variance.
# ----------------------------------------------------
def select_by_variance(L, k=None, percentile=None):
    var_sorted, idx_sorted, _ = compute_variance_ranking(L)
    D = len(var_sorted)
    if (k is not None) and (percentile is not None):
        raise ValueError("You can only choose one of k and percentile.")
    if k is None and percentile is None:
        percentile = 10.0
    if percentile is not None:
        k = max(1, min(D, int(np.ceil(D * (percentile / 100.0)))))
    else:
        k = max(1, min(D, int(k)))
    return idx_sorted[:k]

# ----------------------------------------------------
# 3) Supervised learning: F-test：KBest / Percentile / FPR / FDR / FWE
# ----------------------------------------------------
def supervised_f_test(
    X, y,
    task="auto",              # 'classification' | 'regression' | 'auto'
    mode="kbest",             # 'kbest' | 'percentile' | 'fpr' | 'fdr' | 'fwe'
    k=20,                     # only used when mode='kbest' 
    percentile=10,            # only used when mode='percentile'
    alpha=0.05                # only when mode=fpr/fdr/fwe 
):
    X = np.asarray(X, float)
    y = np.asarray(y)

    # task identification
    if task == "auto":
        task = "classification" if (np.issubdtype(y.dtype, np.integer) or np.unique(y).size < max(10, y.shape[0]/20)) else "regression"
    score_func = f_classif if task == "classification" else f_regression

    # selector
    if mode == "kbest":
        selector = SelectKBest(score_func=score_func, k=int(k))
    elif mode == "percentile":
        selector = SelectPercentile(score_func=score_func, percentile=float(percentile))
    elif mode == "fpr":
        selector = SelectFpr(score_func=score_func, alpha=float(alpha))
    elif mode == "fdr":
        selector = SelectFdr(score_func=score_func, alpha=float(alpha))
    elif mode == "fwe":
        selector = SelectFwe(score_func=score_func, alpha=float(alpha))
    else:
        raise ValueError("mode 必须是 'kbest' | 'percentile' | 'fpr' | 'fdr' | 'fwe'")

    # Preprocessing: Missing value imputation + standardization (F-test is not sensitive to scale, but standardization is more robust)
    pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(with_mean=True, with_std=True), selector)
    pipe.fit(X, y)

    # Boolean mask -> column index
    mask = pipe.named_steps[selector.__class__.__name__.lower()].get_support() \
        if selector.__class__.__name__.lower() in pipe.named_steps else selector.get_support()
    idx = np.flatnonzero(mask)
    return idx

# ----------------------------------------------------
# 4) Combination: Variance pre-screening + F-test (on subsets)
# ----------------------------------------------------
def combined_variance_and_f_test(
    L, y=None,
    # unsupervised
    unsup_k=None, unsup_percentile=20,
    # supervised
    task="auto", mode="kbest", k=20, percentile=10, alpha=0.05,
):
    """
    Returns:
        - idx_unsup: The original column indexes after variance pre-sieving
        - idx_sup_sub: The "in-subset indexes" selected by the F-test on the subset
        - idx_final: The final column indexes mapped back to the original space
    """
    # 1) Unsupervised variance pre-screening
    idx_unsup = select_by_variance(L, k=unsup_k, percentile=unsup_percentile)
    L_sub = L[:, idx_unsup]

    if y is None:
        return {
            "idx_unsup": idx_unsup,
            "idx_sup_sub": None,
            "idx_final": idx_unsup
        }

    # Supervised F-test on variance subset
    idx_sup_sub = supervised_f_test(
        L_sub, y, task=task, mode=mode, k=k, percentile=percentile, alpha=alpha
    )
    # Map back to the original column index
    idx_final = idx_unsup[idx_sup_sub]
    return {
        "idx_unsup": idx_unsup,
        "idx_sup_sub": idx_sup_sub,
        "idx_final": idx_final
    }

# ---------- Compute per-feature F statistics and sort descending ----------
def compute_f_scores(X, y, task="auto"):
    """
    Compute univariate F-statistics for each feature and sort descending.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Feature matrix.
    y : array-like of shape (n_samples,)
        Target vector (categorical for classification, continuous for regression).
    task : {'auto','classification','regression'}
        If 'auto', a simple heuristic decides classification vs regression.

    Returns
    -------
    f_sorted : (D,) ndarray
        F-statistics sorted descending.
    idx_sorted : (D,) ndarray
        Original column indices sorted by descending F.
    p_sorted : (D,) ndarray
        p-values matched to f_sorted.
    """
    X = np.asarray(X, float)
    y = np.asarray(y)

    # Decide task type
    if task == "auto":
        # crude rule: few unique y's relative to N -> classification; else regression
        task = "classification" if (np.issubdtype(y.dtype, np.integer)
                                    or np.unique(y).size < max(10, y.shape[0] / 20)) else "regression"

    score_func = f_classif if task == "classification" else f_regression

    # Robust preprocessing: impute missing values + standardize
    pipe = make_pipeline(SimpleImputer(strategy="mean"),
                         StandardScaler(with_mean=True, with_std=True))
    Xp = pipe.fit_transform(X)

    # Compute F and p
    F_vals, p_vals = score_func(Xp, y)

    # Clean up any invalid numbers
    F_vals = np.where(np.isfinite(F_vals) & (F_vals >= 0), F_vals, 0.0)
    p_vals = np.where(np.isfinite(p_vals) & (p_vals >= 0), p_vals, 1.0)

    idx_sorted = np.argsort(F_vals)[::-1]
    f_sorted = F_vals[idx_sorted]
    p_sorted = p_vals[idx_sorted]
    return f_sorted, idx_sorted, p_sorted

def compute_f_scores_with_effect(X, y, task="auto"):
    """
    Compute univariate F and p, plus degrees of freedom and eta^2 for each feature.

    Returns
    -------
    f_vals : (D,) F-statistics
    p_vals : (D,) p-values
    df1    : (D,) numerator dof for each feature
    df2    : (D,) denominator dof for each feature
    eta2   : (D,) eta squared effect size in [0,1]
    """
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    N, D = X.shape

    # task auto-detect
    if task == "auto":
        task = "classification" if (np.unique(y).size <= max(10, int(0.05 * N))) else "regression"

    if task == "classification":
        f_vals, p_vals = f_classif(X, y)
        G = np.unique(y).size
        df1 = np.full(D, max(G - 1, 1), dtype=float)
        df2 = np.full(D, max(N - G, 1), dtype=float)
        # eta^2
        eta2 = (df1 * f_vals) / (df1 * f_vals + df2)
    elif task == "regression":
        f_vals, p_vals = f_regression(X, y)   # df1=1, df2=N-2
        df1 = np.ones(D, dtype=float)
        df2 = np.full(D, max(N - 2, 1), dtype=float)
        eta2 = f_vals / (f_vals + df2)        # equals R^2 for a single predictor
    else:
        raise ValueError("task must be 'auto', 'classification', or 'regression'.")

    # guard against nan/inf
    eta2 = np.clip(np.nan_to_num(eta2, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
    p_vals = np.nan_to_num(p_vals, nan=1.0, posinf=1.0, neginf=1.0)

    return f_vals, p_vals, df1, df2, eta2

# ---------- Plot the F-statistics curve (choose top-k or top-percentile) ----------
def plot_f_stat_curve(
    X, y,
    task="auto",
    k=None, percentile=None,          # choose one; if both None -> defaults to 10%
    logy=True,                        # F spans wide ranges; log-scale helps readability
    annotate=True,
    figsize=(7, 4.2), dpi=300,
    save_path=None,
    print_top=None                    # print top-N indices and scores in the console
):
    """
    Plot the ranked F-statistics and highlight the selected top-k or top-percentile.

    Parameters
    ----------
    X, y : see compute_f_scores
    task : {'auto','classification','regression'}
    k : int or None
        Keep exactly k top features.
    percentile : float or None
        Keep top p% features (0..100). Mutually exclusive with k.
    logy : bool
        Use log y-scale for the F curve.
    annotate : bool
        Annotate the selection line with text.
    figsize, dpi : figure parameters
    save_path : str or None
        If provided, save the figure (PDF/PNG/SVG depending on extension).
    print_top : int or None
        If set, print top-N indices with F and p to stdout.

    Returns
    -------
    idx_keep : (k,) ndarray
        Kept original column indices (by descending F).
    (f_sorted, idx_sorted, p_sorted) : tuple of ndarrays
        Full sorted arrays for further use.
    """
    f_vals, p_vals, df1, df2, eta2 = compute_f_scores_with_effect(X, y, task=task)
    # sort by descending F
    idx_sorted = np.argsort(-f_vals)
    f_sorted   = f_vals[idx_sorted]
    p_sorted   = p_vals[idx_sorted]
    eta2_sorted= eta2[idx_sorted]
    df1_sorted = df1[idx_sorted]
    df2_sorted = df2[idx_sorted]
    D = len(f_sorted)

    # selection size
    if (k is not None) and (percentile is not None):
        raise ValueError("Choose only one of k or percentile.")
    if (k is None) and (percentile is None):
        percentile = 10.0
    k = max(1, min(D, int(np.ceil(D * (percentile/100.0))))) if percentile is not None else max(1, min(D, int(k)))

    if isinstance(print_top, int) and print_top > 0:
        kk = min(print_top, D)
        print(f"[F-test] top-{kk} features:")
        for i in range(kk):
            Fv, pv = f_sorted[i], p_sorted[i]
            d1, d2 = df1_sorted[i], df2_sorted[i]
            e2 = eta2_sorted[i]
            print(f"  {i+1:>3d}. idx={idx_sorted[i]}  F={Fv:.6g}  p={pv:.2e}  "
                  f"df=({int(d1)},{int(d2)})  eta^2={e2:.3f}")

    # --- plot ---
    x = np.arange(1, D + 1)
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    # F curve (left axis)
    lnF, = ax.plot(x, f_sorted, lw=1.5, label="F-statistic (sorted)")
    ax.set_xlabel("Feature rank (by F score)")
    ax.set_ylabel("F-statistic")
    if logy:
        ax.set_yscale("log")

    # selection shading
    ax.axvline(k, color="C3", lw=1.2, linestyle=":")
    ax.fill_between(x[:k], f_sorted[:k], 0, color="C0", alpha=0.12)

    # eta^2 curve (right axis, 0..1)
    ax_r = ax.twinx()
    lnE, = ax_r.plot(x, eta2_sorted, lw=1.5, linestyle="--", color="C2", label="eta² (effect size)")
    ax_r.set_ylabel("eta² (0–1)")
    ax_r.set_ylim(0, 1.0)

    # legend combining both axes
    labs = [lnF, lnE]
    ax.legend(labs, [l.get_label() for l in labs], loc="lower right", frameon=True)

    # annotation
    if annotate:
        yF = f_sorted[max(0, k-1)]
        yF = yF if (np.isfinite(yF) and yF > 0) else (ax.get_ylim()[1] * 0.1)
        mean_eta2_topk = float(np.mean(eta2_sorted[:k])) if k > 0 else 0.0
        ax.text(k, yF, f"Top-{k}  ({k/D*100:.1f}%)\nmean η²={mean_eta2_topk:.3f}",
                ha="left", va="bottom", fontsize=9)

    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)

    idx_keep = idx_sorted[:k]
    # return everything in case you want tables
    return idx_keep, (f_sorted, idx_sorted, p_sorted, df1_sorted, df2_sorted, eta2_sorted)