import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Dict, Literal, List
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from sklearn.mixture import GaussianMixture


# hdbscan is optional
try:
    import hdbscan as _hdbscan
    _HDBSCAN_AVAILABLE = True
except Exception:
    _HDBSCAN_AVAILABLE = False

# -----------------------------
# Utilities
# -----------------------------
def _is_full_grid(xs, ys):
    xs = np.asarray(xs); ys = np.asarray(ys)
    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))
    return full, np.sort(Xuniq), np.sort(Yuniq)


def _render_field(ax, xs, ys, rgb_or_scalar, title: str, cmap="RdBu", add_colorbar=True):
    xs = np.asarray(xs); ys = np.asarray(ys)
    V = np.asarray(rgb_or_scalar)

    full, Xsorted, Ysorted = _is_full_grid(xs, ys)
    if full:
        H, W = len(Ysorted), len(Xsorted)
        if V.ndim == 1:  # scalar heatmap
            grid = np.full((H, W), np.nan, dtype=float)
        elif V.ndim == 2 and V.shape[1] == 3:  # RGB grid
            grid = np.full((H, W, 3), np.nan, dtype=float)
        else:
            raise ValueError("Unexpected value shape for grid: expected (N,) or (N,3).")
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        if V.ndim == 1:
            for x, y, val in zip(xs, ys, V):
                grid[y_pos[int(y)], x_pos[int(x)]] = val
            im = ax.imshow(np.ma.masked_invalid(grid), origin="upper", cmap=cmap, aspect="auto")
            if add_colorbar:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        else:
            for (x, y), rgb in zip(zip(xs, ys), V):
                grid[y_pos[int(y)], x_pos[int(x)]] = rgb
            ax.imshow(grid, origin="upper", aspect="auto")
    else:
        if V.ndim == 1:
            sc = ax.scatter(xs, ys, c=V, s=6, cmap=cmap, linewidths=0)
            if add_colorbar:
                plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        else:
            ax.scatter(xs, ys, c=V, s=6, linewidths=0)
        ax.invert_yaxis()

    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')


def _roi_mask_from_ranges(xs, ys, x_range=None, y_range=None):
    xs = np.asarray(xs); ys = np.asarray(ys)
    m = np.ones(xs.shape[0], dtype=bool)
    if x_range is not None:
        xmin, xmax = x_range
        m &= (xs >= xmin) & (xs < xmax)
    if y_range is not None:
        ymin, ymax = y_range
        m &= (ys >= ymin) & (ys < ymax)
    return m

def _labels_to_rgb_shaded(
    latent_roi: np.ndarray,
    labels: np.ndarray,
    saturation: float = 0.85,
    base_colors: Optional[List[str]] = None,
    shade_clip_quantiles: Tuple[float,float] = (0.02, 0.98)
) -> np.ndarray:
    from matplotlib.colors import hsv_to_rgb, to_rgb, rgb_to_hsv

    latent_roi = np.asarray(latent_roi, float).ravel()
    labels = np.asarray(labels, int).ravel()
    n = latent_roi.shape[0]
    ulabels = np.unique(labels[labels >= 0])
    K = len(ulabels)

    # Build label -> hue mapping
    label_to_hue = {}
    if base_colors is not None and len(base_colors) > 0:
        for i, lab in enumerate(sorted(ulabels)):
            rgb = np.array(to_rgb(base_colors[i % len(base_colors)]), dtype=float)
            h, s, v = rgb_to_hsv(rgb.reshape(1,1,3)).reshape(3)
            label_to_hue[lab] = float(h)
    else:
        hue_list = np.linspace(0, 1, max(K,1), endpoint=False)
        for i, lab in enumerate(sorted(ulabels)):
            label_to_hue[lab] = float(hue_list[i % len(hue_list)])

    qlo, qhi = shade_clip_quantiles
    qlo = float(np.clip(qlo, 0.0, 0.5))
    qhi = float(np.clip(qhi, 0.5, 1.0))

    shade = np.zeros(n, dtype=float)
    for lab in ulabels:
        idx = np.where(labels == lab)[0]
        v = latent_roi[idx]
        if v.size == 0 or not np.isfinite(v).any():
            shade[idx] = 0.5
            continue
        lo = np.nanquantile(v, qlo)
        hi = np.nanquantile(v, qhi)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = np.nanmin(v), np.nanmax(v)
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                shade[idx] = 0.5
                continue
        shade[idx] = np.clip((v - lo) / (hi - lo), 0.0, 1.0)

    hsv = np.zeros((n, 3), dtype=float)
    for i in range(n):
        lab = labels[i]
        if lab < 0:
            hsv[i] = (0.0, 0.0, 0.0)  # noise -> black
        else:
            hsv[i, 0] = label_to_hue[lab]
            hsv[i, 1] = saturation
            hsv[i, 2] = shade[i] * 0.9 + 0.1
    rgb = hsv_to_rgb(hsv)
    return rgb


def estimate_dbscan_eps(latent_roi: np.ndarray, bc_roi: np.ndarray, k: int = 8, quantile: float = 0.98) -> float:
    X = np.column_stack([np.asarray(latent_roi, float).ravel(),
                         np.asarray(bc_roi, float).ravel()])
    good = np.isfinite(X).all(axis=1)
    Xg = X[good]
    if Xg.shape[0] < max(10, k+1):
        raise ValueError("Not enough valid points to estimate eps.")
    nn = NearestNeighbors(n_neighbors=k).fit(Xg)
    dists, _ = nn.kneighbors(Xg)
    kd = dists[:, k-1]
    eps = float(np.quantile(kd, quantile))
    return eps

# --- extra helpers for element mode ---
def _slug(s: str) -> str:
    return (
        str(s)
        .replace(" ", "")
        .replace("/", "-")
        .replace("\\", "-")
        .replace(",", "_")
        .replace(";", "_")
        .replace(":", "_")
    )

def _resolve_element_index(single_element, elem_names: List[str]) -> int:
    """Map element spec (int or str) to channel index in elem_names."""
    if isinstance(single_element, int):
        if 0 <= single_element < len(elem_names):
            return single_element
        raise ValueError(f"single_element index {single_element} out of range [0, {len(elem_names)-1}]")
    if isinstance(single_element, str):
        tgt = single_element.strip().lower()
        # exact case-insensitive match first
        for i, nm in enumerate(elem_names):
            if nm.lower() == tgt:
                return i
        # fallback: unique substring
        cands = [i for i, nm in enumerate(elem_names) if tgt in nm.lower()]
        if len(cands) == 1:
            return cands[0]
        elif len(cands) > 1:
            raise ValueError(f"Ambiguous element name '{single_element}'. Candidates: {[elem_names[i] for i in cands]}")
        else:
            raise ValueError(f"Element '{single_element}' not found in elem_names: {elem_names}")
    raise TypeError("single_element must be an int (index) or str (name).")

def plot_clustered_latent_vs_element(
    out_path: str,
    xs_roi: np.ndarray,
    ys_roi: np.ndarray,
    latent_roi: np.ndarray,
    elem_roi_scalar: np.ndarray,
    labels: np.ndarray,
    elem_label: str = "Element",
    title_left: str = "Cluster-shaded latent map (ROI)",
    title_right_prefix: str = "Latent vs ",
    scatter_alpha: float = 0.9,
    cluster_colors: Optional[List[str]] = None,
    shade_clip_quantiles: Tuple[float,float] = (0.02, 0.98)
) -> str:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    xs = np.asarray(xs_roi); ys = np.asarray(ys_roi)
    latent = np.asarray(latent_roi, float).ravel()
    yval = np.asarray(elem_roi_scalar, float).ravel()
    labels = np.asarray(labels, int).ravel()

    rgb = _labels_to_rgb_shaded(
        latent, labels, saturation=0.9,
        base_colors=cluster_colors,
        shade_clip_quantiles=shade_clip_quantiles
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
    _render_field(axes[0], xs, ys, rgb, title_left, add_colorbar=False)

    ulabels = np.unique(labels[labels >= 0])
    for lab in ulabels:
        idx = labels == lab
        axes[1].scatter(latent[idx], yval[idx], s=8, alpha=scatter_alpha, label=f"Cluster {lab}", c=rgb[idx])
    noise_idx = labels < 0
    if np.any(noise_idx):
        axes[1].scatter(latent[noise_idx], yval[noise_idx], s=8, alpha=0.5, label="Noise", c="#999999")

    axes[1].set_xlabel("latent value")
    axes[1].set_ylabel(elem_label)
    axes[1].set_title(f"{title_right_prefix}{elem_label} (clusters)")
    axes[1].legend(loc="best", markerscale=1.2, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", format="pdf")
    plt.close(fig)
    return out_path
# -----------------------------
# Clustering methods
# -----------------------------
def cluster_latent_ele(
    latent_roi: np.ndarray,
    bc_roi: np.ndarray,
    method: Literal["gmm", "kmeans", "dbscan", "hdbscan"] = "gmm",
    k: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 8,
    gmm_criterion: Literal["bic", "aic"] = "bic",
    random_state: int = 0,
    # DBSCAN params
    eps: Optional[float] = None,
    min_samples: int = 10,
    # HDBSCAN params
    hdbscan_min_cluster_size: int = 20,
    hdbscan_min_samples: Optional[int] = None,
    hdbscan_cluster_selection_epsilon: float = 0.0
) -> Tuple[np.ndarray, Dict]:
    X = np.column_stack([np.asarray(latent_roi, float).ravel(),
                         np.asarray(bc_roi, float).ravel()])
    good = np.isfinite(X).all(axis=1)
    Xg = X[good]
    if Xg.shape[0] < 10:
        raise ValueError("Not enough valid points for clustering.")

    labels = -np.ones(X.shape[0], dtype=int)

    if method == "gmm":
        if k is None:
            best_score = np.inf
            best_gmm = None
            best_k = None
            for kk in range(max(2, k_min), max(2, k_max) + 1):
                gm = GaussianMixture(n_components=kk, covariance_type="full", random_state=random_state)
                gm.fit(Xg)
                score = gm.bic(Xg) if gmm_criterion == "bic" else gm.aic(Xg)
                if score < best_score:
                    best_score, best_gmm, best_k = score, gm, kk
            gmm = best_gmm
            k_sel = best_k
            scores = {"criterion": gmm_criterion, "value": float(best_score)}
        else:
            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=random_state).fit(Xg)
            k_sel = k
            scores = None
        lab_g = gmm.predict(Xg)
        labels[good] = lab_g
        info = {"method": "gmm", "k": int(k_sel), "scores": scores}

    elif method == "kmeans":
        k_sel = 3 if (k is None) else int(k)
        km = KMeans(n_clusters=k_sel, n_init="auto", random_state=random_state).fit(Xg)
        lab_g = km.labels_
        labels[good] = lab_g
        info = {"method": "kmeans", "k": int(k_sel)}

    elif method == "dbscan":
        if eps is None:
            try:
                eps = estimate_dbscan_eps(latent_roi, bc_roi, k=8, quantile=0.98)
            except Exception:
                med = np.median(np.linalg.norm(Xg - Xg.mean(axis=0, keepdims=True), axis=1))
                eps = float(max(med * 0.1, 1e-6))
        db = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit(Xg)
        lab_g = db.labels_
        labels[good] = lab_g
        info = {"method": "dbscan", "eps": float(eps), "min_samples": int(min_samples)}

    elif method == "hdbscan":
        if not _HDBSCAN_AVAILABLE:
            raise RuntimeError("hdbscan is not installed. Please `pip install hdbscan`.")
        clusterer = _hdbscan.HDBSCAN(
            min_cluster_size=int(hdbscan_min_cluster_size),
            min_samples=(None if hdbscan_min_samples is None else int(hdbscan_min_samples)),
            cluster_selection_epsilon=float(hdbscan_cluster_selection_epsilon)
        ).fit(Xg)
        lab_g = clusterer.labels_
        labels[good] = lab_g
        info = {
            "method": "hdbscan",
            "min_cluster_size": int(hdbscan_min_cluster_size),
            "min_samples": (None if hdbscan_min_samples is None else int(hdbscan_min_samples)),
            "cluster_selection_epsilon": float(hdbscan_cluster_selection_epsilon)
        }

    else:
        raise ValueError("method must be 'gmm', 'kmeans', 'dbscan', or 'hdbscan'.")

    return labels, info

def cluster_and_plot_latent_vs_element_arrays(
    out_dir: str,
    xs_roi: np.ndarray,
    ys_roi: np.ndarray,
    latent_roi: np.ndarray,
    elem_vals_roi: np.ndarray,       # shape (M, E)
    elem_names: List[str],
    # element target options
    element_mode: Literal["single", "sum"] = "single",
    single_element: Optional[Literal[int, str]] = None,
    normalize_single: bool = True,
    weights: Optional[np.ndarray] = None,   # for sum mode
    # clustering options
    method: Literal["gmm", "kmeans", "dbscan", "hdbscan"] = "gmm",
    k: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 8,
    gmm_criterion: Literal["bic", "aic"] = "bic",
    random_state: int = 0,
    # DBSCAN
    eps: Optional[float] = None,
    min_samples: int = 10,
    # HDBSCAN
    hdbscan_min_cluster_size: int = 20,
    hdbscan_min_samples: Optional[int] = None,
    hdbscan_cluster_selection_epsilon: float = 0.0,
    # coloring
    cluster_colors: Optional[List[str]] = None,
    shade_clip_quantiles: Tuple[float,float] = (0.02, 0.98),
    tag: Optional[str] = None
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    xs_roi = np.asarray(xs_roi, int)
    ys_roi = np.asarray(ys_roi, int)
    latent_roi = np.asarray(latent_roi, float).ravel()
    V = np.asarray(elem_vals_roi, float)  # (M, E)

    if V.ndim != 2:
        raise ValueError("elem_vals_roi must be shape (M, E)")
    if latent_roi.shape[0] != V.shape[0]:
        raise ValueError(f"Length mismatch: latent_roi ({latent_roi.shape[0]}) vs elem_vals_roi ({V.shape[0]})")

    # ---- build scalar target from element(s) ----
    if element_mode == "single":
        if single_element is None:
            raise ValueError("element_mode='single' requires single_element (name or index).")
        e_idx = _resolve_element_index(single_element, elem_names)
        y = V[:, e_idx].astype(np.float32)
        if normalize_single:
            finite = np.isfinite(y)
            if finite.any():
                lo, hi = np.nanmin(y[finite]), np.nanmax(y[finite])
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    y = (y - lo) / (hi - lo)
        elem_label = elem_names[e_idx]
        tag = tag or f"elem_single_{_slug(elem_label)}"
    elif element_mode == "sum":
        W = None
        if weights is not None:
            W = np.asarray(weights, float).ravel()
            if W.size != V.shape[1]:
                raise ValueError(f"weights length {W.size} != #elements {V.shape[1]}")
            W = W / (np.sum(W) + 1e-8)
        # per-channel [0,1] normalization then weighted sum / mean
        Vn = V.copy()
        for j in range(Vn.shape[1]):
            col = Vn[:, j]
            finite = np.isfinite(col)
            if finite.any():
                lo, hi = np.nanmin(col[finite]), np.nanmax(col[finite])
                if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                    Vn[:, j] = (col - lo) / (hi - lo)
        y = (Vn @ W) if W is not None else np.nanmean(Vn, axis=1)
        elem_label = "Element (normalized sum)"
        if W is not None:
            wtag = "_".join([f"{w:.3f}" for w in W.tolist()])
            tag = tag or f"elem_sum_w{_slug(wtag)}"
        else:
            tag = tag or "elem_sum_auto"
    else:
        raise ValueError("element_mode must be 'single' or 'sum'.")

    # ---- clustering on 2D features: (latent, y) ----
    labels, info = cluster_latent_ele(
        latent_roi, y,
        method=method, k=k, k_min=k_min, k_max=k_max, gmm_criterion=gmm_criterion,
        random_state=random_state,
        eps=eps, min_samples=min_samples,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size,
        hdbscan_min_samples=hdbscan_min_samples,
        hdbscan_cluster_selection_epsilon=hdbscan_cluster_selection_epsilon
    )

    # ---- plotting & artifacts ----
    fig_path = os.path.join(out_dir, f"cluster_latent_elem__{tag}.pdf")
    plot_clustered_latent_vs_element(
        fig_path, xs_roi, ys_roi, latent_roi, y, labels,
        elem_label=elem_label,
        title_left="Cluster-shaded latent map (ROI)",
        title_right_prefix="Latent vs ",
        cluster_colors=cluster_colors,
        shade_clip_quantiles=shade_clip_quantiles
    )

    assign_path = os.path.join(out_dir, f"cluster_assignments_elem__{tag}.csv")
    pd.DataFrame({
        "x": xs_roi, "y": ys_roi, "latent": latent_roi, "element": y, "cluster": labels
    }).to_csv(assign_path, index=False)

    report = {
        "method": info["method"],
        **{k:v for k,v in info.items() if k != "method"},
        "n_points": int(len(xs_roi)),
        "element_mode": element_mode,
        "single_element": (elem_label if element_mode=="single" else None),
        "weights": (weights.tolist() if isinstance(weights, np.ndarray) else (weights if weights is None else list(weights))),
        "figure": fig_path,
        "assignments_csv": assign_path,
        "cluster_colors": cluster_colors
    }
    with open(os.path.join(out_dir, f"cluster_report_elem__{tag}.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report

def demo_latent_vs_element_from_files(
    out_dir: str,
    elements_csv: str,                 # CSV with columns: x,y and element columns
    latent_roi_file: str,              # ROI-length latent vector (.npy or .csv with single/latent column)
    # element target
    element_mode: Literal["single", "sum"] = "single",
    single_element: Optional[Literal[int, str]] = None,
    normalize_single: bool = True,
    weights: Optional[np.ndarray] = None,  # for sum
    # clustering
    method: Literal["gmm","kmeans","dbscan","hdbscan"] = "gmm",
    k: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 8,
    gmm_criterion: Literal["bic","aic"] = "bic",
    random_state: int = 0,
    eps: Optional[float] = None,
    min_samples: int = 10,
    hdbscan_min_cluster_size: int = 20,
    hdbscan_min_samples: Optional[int] = None,
    hdbscan_cluster_selection_epsilon: float = 0.0,
    cluster_colors: Optional[List[str]] = None,
    shade_clip_quantiles: Tuple[float,float] = (0.02, 0.98),
    roi_xrange: Optional[Tuple[int,int]] = None,
    roi_yrange: Optional[Tuple[int,int]] = None,
    tag: Optional[str] = None
) -> Dict:
    # lazy import from your existing module
    from latent_map_selection import load_elements_csv

    elem_coords_all, elem_values_all, elem_names = load_elements_csv(elements_csv)
    xs_full = elem_coords_all[:,0].astype(int)
    ys_full = elem_coords_all[:,1].astype(int)

    # ROI mask
    mask = _roi_mask_from_ranges(xs_full, ys_full, roi_xrange, roi_yrange) if (roi_xrange or roi_yrange) \
           else np.ones_like(xs_full, dtype=bool)

    xs_roi = xs_full[mask]
    ys_roi = ys_full[mask]
    elem_roi = elem_values_all[mask]     # (M, E)

    # latent vector
    if latent_roi_file.lower().endswith(".npy"):
        latent_roi = np.load(latent_roi_file)
    else:
        ldf = pd.read_csv(latent_roi_file)
        col = "latent" if "latent" in ldf.columns else ldf.columns[0]
        latent_roi = ldf[col].to_numpy(float)

    if latent_roi.shape[0] != xs_roi.shape[0]:
        raise ValueError(
            f"Latent vector length ({latent_roi.shape[0]}) does not match ROI size ({xs_roi.shape[0]}). "
            "Ensure the latent file was computed for the SAME ROI ranges and in the same ROI order."
        )

    return cluster_and_plot_latent_vs_element_arrays(
        out_dir=out_dir,
        xs_roi=xs_roi, ys_roi=ys_roi,
        latent_roi=latent_roi,
        elem_vals_roi=elem_roi,
        elem_names=list(elem_names),
        element_mode=element_mode,
        single_element=single_element,
        normalize_single=normalize_single,
        weights=weights,
        method=method,
        k=k, k_min=k_min, k_max=k_max,
        gmm_criterion=gmm_criterion,
        random_state=random_state,
        eps=eps, min_samples=min_samples,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size,
        hdbscan_min_samples=hdbscan_min_samples,
        hdbscan_cluster_selection_epsilon=hdbscan_cluster_selection_epsilon,
        cluster_colors=cluster_colors,
        shade_clip_quantiles=shade_clip_quantiles,
        tag=tag
    )
# --- Given latent feature index, clustering ---
# --- helpers ---
def _ensure_dir(p):
    d = os.path.dirname(p)
    if d: os.makedirs(d, exist_ok=True)

def _std_2d(X):
    pipe = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    return pipe.fit_transform(X)

def _auto_dbscan_eps(X, k=None, q=0.98):
    n = len(X)
    if n < 5: return 0.5
    if k is None: k = max(2, int(np.sqrt(n)))
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nn.kneighbors(X)
    kth = dists[:, -1]
    return float(np.quantile(kth, q))

def _colors_for_labels(unique_labels):
    labs = [int(l) for l in unique_labels if int(l) != -1]
    K = len(labs)
    cmap = plt.cm.get_cmap("tab20", max(20, K))
    lut = {lab: cmap(i) for i, lab in enumerate(labs)}
    lut[-1] = (0.6, 0.6, 0.6, 1.0)  # noise for DBSCAN
    return lut

def _plot_scatter_2d(X2, labels, save_pdf, xlabel="z0", ylabel="z1", dpi=300):
    _ensure_dir(save_pdf)
    labs = np.asarray(labels, int)
    U = np.unique(labs)
    lut = _colors_for_labels(U)
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=dpi)
    for lab in sorted(U):
        sel = labs == lab
        ax.scatter(X2[sel, 0], X2[sel, 1], s=10, c=[lut[int(lab)]],
                   label=("Noise" if lab == -1 else f"C{lab}"), linewidths=0)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)

def _plot_spatial(xs, ys, labels, save_pdf, dpi=300):
    if xs is None or ys is None: return None
    _ensure_dir(save_pdf)
    xs = np.asarray(xs, int); ys = np.asarray(ys, int); labs = np.asarray(labels, int)
    lut = _colors_for_labels(np.unique(labs))
    Xs = np.unique(xs); Ys = np.unique(ys)
    x_pos = {x:i for i,x in enumerate(Xs)}
    y_pos = {y:i for i,y in enumerate(Ys)}
    H, W = len(Ys), len(Xs)
    rgb = np.ones((H, W, 3), float)
    for x, y, lab in zip(xs, ys, labs):
        rgb[y_pos[int(y)], x_pos[int(x)], :] = lut[int(lab)][:3]
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=dpi)
    ax.imshow(rgb, origin="upper", interpolation="nearest")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)
    return save_pdf

# --- main: cluster exactly two dims you provide ---
def cluster_latent_two_dims(
    L, idx_pair, *,
    xs=None, ys=None,                 # optional for spatial label map
    method="kmeans",                  # 'kmeans' | 'dbscan'
    k=5,                              # for kmeans
    auto_k=False,                     # silhouette choose K in [2..10]
    dbscan_eps=None, dbscan_min_samples=None,
    standardize=True,
    random_state=0,
    out_dir="cluster_2d",
    tag="run"
):
    """
    L        : (N, D) latent matrix
    idx_pair : tuple(int,int), e.g. (1, 235)
    xs, ys   : optional integer coords (N,)

    Returns dict with labels and figure paths.
    """
    i, j = map(int, idx_pair)
    Z = np.asarray(L, float)[:, [i, j]]
    # drop rows with NaNs (and coords if provided)
    m = np.isfinite(Z).all(axis=1)
    if xs is not None: m &= np.isfinite(xs)
    if ys is not None: m &= np.isfinite(ys)
    Z = Z[m]
    xs2 = np.asarray(xs, int)[m] if xs is not None else None
    ys2 = np.asarray(ys, int)[m] if ys is not None else None

    Zp = _std_2d(Z) if standardize else Z

    # --- clustering ---
    if method.lower() == "kmeans":
        if auto_k:
            best_k, best_s, best_labels = None, -np.inf, None
            for K in range(2, 11):
                km = KMeans(n_clusters=K, n_init="auto", random_state=random_state).fit(Zp)
                labs = km.labels_
                if len(np.unique(labs)) < 2 or len(np.unique(labs)) >= len(labs):  # invalid for silhouette
                    continue
                try:
                    s = silhouette_score(Zp, labs)
                except Exception:
                    s = -np.inf
                if s > best_s:
                    best_k, best_s, best_labels = K, s, labs
            if best_labels is None:
                best_k = int(k)
                best_labels = KMeans(n_clusters=best_k, n_init="auto",
                                     random_state=random_state).fit_predict(Zp)
            labels = best_labels; method_used = f"kmeans(K={best_k})"
        else:
            k = int(k)
            labels = KMeans(n_clusters=k, n_init="auto", random_state=random_state).fit_predict(Zp)
            method_used = f"kmeans(K={k})"

    elif method.lower() == "dbscan":
        ms = int(dbscan_min_samples) if dbscan_min_samples is not None else max(2, int(np.sqrt(len(Zp))))
        eps = float(dbscan_eps) if dbscan_eps is not None else _auto_dbscan_eps(Zp, q=0.98)
        labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(Zp)
        method_used = f"dbscan(eps={eps:.3g}, min={ms})"
    else:
        raise ValueError("method must be 'kmeans' or 'dbscan'.")

    # --- outputs ---
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{tag}_d{i}_d{j}_{method_used.replace(' ','')}")
    scatter_pdf = base + "_scatter.pdf"
    _plot_scatter_2d(Zp, labels, scatter_pdf, xlabel=f"z{i}", ylabel=f"z{j}")

    spatial_pdf = None
    if xs2 is not None and ys2 is not None:
        spatial_pdf = base + "_spatial.pdf"
        _plot_spatial(xs2, ys2, labels, spatial_pdf)

    return {
        "idx_pair": (i, j),
        "method": method_used,
        "labels": labels,
        "scatter_pdf": scatter_pdf,
        "spatial_pdf": spatial_pdf
    }
    
    
report = demo_latent_vs_element_from_files(
    out_dir="cluster_latentvselem_files",
    elements_csv="~/workflow/process_experiment_data/20min_element_map_valid.csv",
    latent_roi_file="filtered_vae_selected_dim_512_x_0_465_y_0_266/single-O_latent_d235_roi_vs_synth_pearson.npy",
    element_mode="single",
    single_element="O",           
    normalize_single=True,
    method="kmeans",
    # min_samples=5,
    k=None, k_min=2, k_max=8,
    roi_xrange=(0, 465),
    roi_yrange=(0, 266),
    tag="cluster_latentvselem_d512_x_0_465_y_0_266_gmm_235",
    cluster_colors=["#d62728","#1f77b4","#2ca02c","#ff7f0e","#9467bd",
                    "#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf"]
)
print(report)



