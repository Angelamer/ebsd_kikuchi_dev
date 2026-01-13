# %matplotlib inline
import os, json, math
import h5py
import numpy as np
from typing import Dict, List, Tuple

from sklearn.metrics import normalized_mutual_info_score as NMI


from read_visualize_grid import read_data
from base_dr_func import get_components, set_global_determinism, run_cNMF, run_PCA, gmm_clustering, calculate_cluster_metrics, find_best_reference_window, plot_cluster_distances_ranking
# from data_processing import get_components
# from cNMF import set_global_determinism, run_cNMF

# from PCA import run_PCA
# from cluster_analysis import gmm_clustering, calculate_cluster_metrics, find_best_reference_window, plot_cluster_distances_ranking
from apply_journal_style import apply_journal_style

apply_journal_style()

# from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

# plt.rcParams.update({"figure.figsize": (7, 7), "font.size": 15})
# w, h = plt.rcParams["figure.figsize"]
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
set_global_determinism(seed=42, use_cuda=False)

# -----------------------------
# helpers: split the global grid
# -----------------------------
def _axis_bins(size: int, parts: int) -> List[Tuple[int, int]]:
    """
    Split [0, size) into `parts` stripes:
      - first parts-1 stripes have equal floor(size/parts) length,
      - last stripe gets the remainder 
    Returns list of (start, end) with end exclusive.
    """
    base = size // parts
    bins = []
    for i in range(parts - 1):
        bins.append((i * base, (i + 1) * base))
    bins.append(((parts - 1) * base, size))
    return bins


def infer_hw_from_coords(coords: np.ndarray) -> Tuple[int, int]:
    """
    Infer grid size (H, W) from integer coords assuming coords cover [0..W-1] x [0..H-1].
    coords are (x, y) with 0-based integer indices.
    """
    W = int(coords[:, 0].max()) + 1
    H = int(coords[:, 1].max()) + 1
    return H, W


def make_subsections_indices(coords: np.ndarray, n_side: int) -> List[np.ndarray]:
    """
    Make n_side x n_side partitions (e.g., 2x2, 3x3, ..., 10x10) and return list of index arrays.
    """
    H, W = infer_hw_from_coords(coords)
    y_bins = _axis_bins(H, n_side)  # each  [y0, y1)
    x_bins = _axis_bins(W, n_side)  # each [x0, x1)

    subs = []
    for yi, (y0, y1) in enumerate(y_bins):
        for xi, (x0, x1) in enumerate(x_bins):
            mask = (
                (coords[:, 0] >= x0) & (coords[:, 0] < x1) &
                (coords[:, 1] >= y0) & (coords[:, 1] < y1)
            )
            idx = np.nonzero(mask)[0]
            subs.append(idx)
    return subs


# ---------------------------------------
# PCA elbow (cumulative explained variance)
# ---------------------------------------
def choose_pca_components_by_knee(explained_ratio: np.ndarray, min_comp: int = 2) -> int:
    """
    Choose PCA components via knee of cumulative explained variance curve.
    A simple Kneedle-like heuristic: find the index maximizing
      (cumvar - linear_baseline) gap, then ensure >= min_comp.
    """
    cum = np.cumsum(explained_ratio)
    n = len(cum)
    if n <= min_comp:
        return n

    x = np.linspace(0, 1, n)
    baseline = x  # line from (0,0) to (1,1)
    # Normalize cum to [0,1] to be comparable to baseline (it already ends near 1)
    cum_norm = (cum - cum.min()) / max(cum.max() - cum.min(), 1e-12)
    gap = cum_norm - baseline
    k = int(np.argmax(gap)) + 1  # +1 because components are 1-indexed
    k = max(k, min_comp)
    return k


def pca_with_elbow_on_matrix(
    X_flat: np.ndarray,
    *,
    max_components: int = None,
    incremental: bool = True,
    batch_size: int = 4096,
    whiten: bool = False,
    random_state: int = 0
) -> Tuple[np.ndarray, object, int]:
    """
    Fit PCA on X_flat and pick components by knee on cumulative explained variance.
    Returns: (scores, pca_model, n_components_selected)
    """
    N, D = X_flat.shape
    if max_components is None:
        max_components = min(256, N, D)  # practical cap; adjust if you want

    # Fit with many comps first to obtain explained_variance_ratio_
    scores_full, pca_full = run_PCA(
        X_flat=X_flat,
        components=max_components,
        incremental=incremental,
        batch_size=batch_size,
        whiten=whiten,
        random_state=random_state
    )
    k = choose_pca_components_by_knee(pca_full.explained_variance_ratio_)
    # If elbow < max_components, refit a compact PCA for downstream speed
    if k < scores_full.shape[1]:
        scores_k, pca_k = run_PCA(
            X_flat=X_flat,
            components=k,
            incremental=incremental,
            batch_size=batch_size,
            whiten=whiten,
            random_state=random_state
        )
        return scores_k, pca_k, k
    else:
        return scores_full, pca_full, k


# -------------------------
# best-window → components
# -------------------------
def windows_to_components_indices(
    best_window: Dict,
    coords_all: np.ndarray,
    *,
    require_exact_3x3: bool = True
) -> List[List[int]]:
    """
    Convert best_window dict into per-component 3x3 index lists using coords.
    For each entry with center_loc (cx, cy), we take [cx-1..cx+1] × [cy-1..cy+1].
    """
    from read_visualize_grid import set_component  # local import to avoid cycles
    comp_idx_lists = []
    for key in sorted(best_window.keys(), key=lambda k: int(k)):
        entry = best_window[key]
        cx, cy = map(int, entry["center_loc"])
        x_range = (cx - 1, cx + 1)
        y_range = (cy - 1, cy + 1)
        R_indices, _ = set_component(
            x_range, y_range, coords_all, path_to_phasemap="",
            plot_flag=False, inclusive_upper=True
        )
        if require_exact_3x3 and len(R_indices) != 9:
            # allow skip at borders if incomplete
            continue
        comp_idx_lists.append(list(R_indices))
    return comp_idx_lists

def _json_safe(obj):
    """Recursively convert numpy scalars/arrays & sets/tuples to JSON-safe Python types."""
    # numpy scalars
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    # numpy arrays
    if isinstance(obj, np.ndarray):
        return obj.tolist()

    # containers
    if isinstance(obj, dict):
        safe_dict = {}
        for k, v in obj.items():
            # keys must be str/int/float/bool/None; convert numpy scalars to builtin
            if isinstance(k, (np.integer,)):
                k = int(k)
            elif isinstance(k, (np.floating,)):
                k = float(k)
            elif isinstance(k, (np.bool_,)):
                k = bool(k)
            elif not isinstance(k, (str, int, float, bool, type(None))):
                # fallback: stringify any exotic key (e.g., tuples)
                k = str(k)
            safe_dict[k] = _json_safe(v)
        return safe_dict

    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]

    # everything else (str, int, float, bool, None) is fine
    return obj

# -------------------------
# Per-subsection pipeline
# -------------------------
def process_one_subsection(
    h5_path: str,
    coords_all: np.ndarray,
    sub_idx: np.ndarray,
    *,
    out_dir: str,
    subsec_tag: str,
    pca_batch_size: int = 4096
) -> Tuple[float, int]:
    """
    Returns (nmi, optimal_n_pca). Also writes JSON with {optimal_n, best_window}.
    """
    if len(sub_idx) < 12:
        # if the samples are too little, then skip
        return np.nan, 0

    # Load X_flat and loc for this subsection
    with h5py.File(h5_path, "r") as f:
        imgs = f["images"][sub_idx]     # (M,1,Hs,Ws)
        X_flat = imgs.reshape(imgs.shape[0], -1)
        loc = coords_all[sub_idx]

    # PCA with elbow
    pca_scores, pca_model, n_comp = pca_with_elbow_on_matrix(
        X_flat,
        incremental=True,
        batch_size=pca_batch_size,
        whiten=False,
        random_state=0
    )

    # GMM clustering on PCA scores (let your function choose optimal_n internally)
    gmm_model, cluster_coords, coord_to_label, cluster_label_pca, optimal_n, silhouette = \
        gmm_clustering(pca_scores, loc, n_components=None, max_components=30, selection="hybrid")
        
    centers, covs, variations = calculate_cluster_metrics(gmm_model, cluster_label_pca, pca_scores)
    # Ranking + best windows (no display; we just want the dicts)
    top_samples_per_cluster = plot_cluster_distances_ranking(
        gmm_model, cluster_label_pca, pca_scores, loc,
        top_n=10, save_dir=None, filename=None, fmt="png", show=False
    )
    
    best_window = find_best_reference_window(
        top_samples_per_cluster, cluster_label_pca, variations, loc
    )

    # Map windows → component indices (3x3, center aggregation)
    comp_idx_lists = windows_to_components_indices(best_window, coords_all, require_exact_3x3=True)
    if len(comp_idx_lists) == 0:
        # Unable to build component (usually happens when the border is less than 3x3), skipping
        return np.nan, optimal_n

    # Build components from HDF5 by indices
    components = get_components(
        h5_path=h5_path,
        components_indices=comp_idx_lists,
        grid_dim=3,
        normalize=None,
        aggregation="center",
        gaussian_sigma=None
    )

    # Run cNMF on this subsection's X_flat with fixed components
    weights, mse, r2 = run_cNMF(X_flat, components)  # weights: (M, K)

    # Cluster cNMF weights with k = optimal_n from PCA stage
    gmm_cnmf, _, _, cluster_label_cnmf, _, _ = \
        gmm_clustering(weights, loc, optimal_n, 10)

    # Compute NMI between two cluster labelings
    nmi = NMI(cluster_label_pca, cluster_label_cnmf)

    # Save JSON (optimal_n & best_window) for this subsection
    os.makedirs(out_dir, exist_ok=True)
    out_json = {
        "subsection": subsec_tag,
        "n_samples": int(len(sub_idx)),
        "pca_optimal_n": int(optimal_n),
        "pca_n_components": int(n_comp),
        "best_window": best_window,
        # dict; JSON-serializable if keys/values are basic types
        "nmi": float(nmi)
    }
    
    # NEW: convert to JSON-safe types (including dict KEYS)
    out_json_safe = _json_safe(out_json)
    with open(os.path.join(out_dir, f"{subsec_tag}.json"), "w") as f:
        json.dump(out_json_safe, f, indent=2)

    return float(nmi), int(optimal_n)


# -------------------------
# Master: evaluate partitions
# -------------------------
def evaluate_partitions(
    h5_path: str,
    path_to_phasemap: str,
    *,
    partitions: List[int] = [4,9,16,25,36,49,64,81,100],
    results_root: str = "./roi_partition_results",
    plot_dir: str = "./roi_partition_results/plots"
):
    """
    For each partition count n = m^2, split into m x m subsections and run the pipeline.
    Save per-subsection JSON files and a summary CSV + line plot of mean NMI vs n.
    """
    apply_journal_style()

    coords_all, meta = read_data(h5_path, path_to_phasemap, plot=False)
    H, W = infer_hw_from_coords(coords_all)

    summary = []
    mean_nmis = []

    for n in partitions:
        m = int(round(math.sqrt(n)))
        assert m * m == n, f"{n} is not a perfect square."
        subs = make_subsections_indices(coords_all, n_side=m)
        out_dir = os.path.join(results_root, f"partitions_{n}")
        os.makedirs(out_dir, exist_ok=True)

        nmis = []
        pca_ks = []
        for si, sub_idx in enumerate(subs):
            tag = f"n{n}_sub{si:02d}"
            nmi, k = process_one_subsection(
                h5_path=h5_path,
                coords_all=coords_all,
                sub_idx=sub_idx,
                out_dir=out_dir,
                subsec_tag=tag,
                pca_batch_size=4096
            )
            if not np.isnan(nmi):
                nmis.append(nmi)
                pca_ks.append(k)

        mean_nmi = float(np.mean(nmis)) if len(nmis) else np.nan
        mean_nmis.append((n, mean_nmi))
        summary.append({
            "partitions": n,
            "n_side": m,
            "n_subsections": len(subs),
            "mean_nmi": mean_nmi,
            "valid_subsections": len(nmis),
            "mean_pca_k": (float(np.mean(pca_ks)) if len(pca_ks) else np.nan),
        })

        # Save one analysis result
        with open(os.path.join(out_dir, f"summary_partitions_{n}.json"), "w") as f:
            json.dump(summary[-1], f, indent=2)

    # Plot NMI curve
    os.makedirs(plot_dir, exist_ok=True)
    import matplotlib.pyplot as plt

    xs = [n for n, v in mean_nmis]
    ys = [v for n, v in mean_nmis]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel("Number of subsections (m×m)")
    ax.set_ylabel("Mean NMI (PCA clusters vs cNMF clusters)")
    
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "mean_nmi_vs_partitions.png"), dpi=300)
    plt.close(fig)

    # save summary.json
    with open(os.path.join(results_root, "summary_overall.json"), "w") as f:
        json.dump({"rows": summary}, f, indent=2)

    print("Done. Results in:", results_root)
    
    
if __name__ == "__main__":
    h5_path = "/home/users/zhangqn8/storage/20min_processed_signals_fullimage.h5"
    path_to_phasemap = "../phase_map.png"

    evaluate_partitions(
        h5_path=h5_path,
        path_to_phasemap=path_to_phasemap,
        partitions=[4, 9, 25, 49, 81, 100, 144, 225, 400, 625, 900],
        results_root="./roi_partition_results_final",
        plot_dir="./roi_partition_results_u/plots"
    )
