#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data processing function which uses Kikuchipy to process individual EBSPs

Licensed under GNU GPL3, see license file LICENSE_GPL3.
"""
import numpy as np
import h5py
from typing import Sequence, Optional, Tuple, Any
import matplotlib.pyplot as plt
import torch
import os
from constrainedmf.nmf.models import NMF
import random
from sklearn.decomposition import PCA, IncrementalPCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

torch.manual_seed(42)
np.random.seed(42)

def set_global_determinism(seed: int = 42, use_cuda: bool = False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # for CUDA determinism (if on GPU)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Force deterministic algorithms
    torch.use_deterministic_algorithms(True, warn_only=True)
    # cuDNN switches
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Keep single-thread to avoid nondeterminism from parallel reductions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


#--------------------------
#--------cNMF--------------
#--------------------------    
def _gaussian_kernel(n: int, sigma: Optional[float] = None) -> np.ndarray:
    """N x N Gaussian weights normalized to 1."""
    if sigma is None:
        sigma = max(n / 3.0, 1e-6)  # 合理默认
    ax = np.linspace(-(n-1)/2, (n-1)/2, n)
    xx, yy = np.meshgrid(ax, ax)
    w = np.exp(-(xx**2 + yy**2) / (2*sigma**2))
    w /= w.sum()
    return w

def get_components(
    h5_path: str,
    components_indices: Sequence[Sequence[int]],   # e.g., [[i1,...,i9], [j1,...,j9], ...]
    grid_dim: Optional[int] = 3,                   # N (e.g., 3 for 3x3); if None, infer sqrt(len)
    normalize: Optional[str] = None,               # None | "l2" | "minmax"
    aggregation: str = "center",                   # "center" | "mean" | "gaussian"
    gaussian_sigma: Optional[float] = None,
    key_images: str = "images"
) -> np.ndarray:
    """
    Build component vectors from HDF5 by index windows.

    Returns:
        components: (K, D) where K=len(components_indices), D=Hs*Ws
    """
    assert aggregation in {"center", "mean", "gaussian"}
    with h5py.File(h5_path, "r") as f:
        imgs = f[key_images]  # (N,1,Hs,Ws)
        _, _, Hs, Ws = imgs.shape

        processed = []
        for idx_comp, idx_list in enumerate(components_indices):
            idx_list = list(idx_list)
            if grid_dim is None:
                n = int(np.sqrt(len(idx_list)))
                if n * n != len(idx_list):
                    raise ValueError(
                        f"Component #{idx_comp}: len={len(idx_list)} is not a perfect square."
                    )
            else:
                n = int(grid_dim)
                if len(idx_list) != n * n:
                    raise ValueError(
                        f"Component #{idx_comp}: expected {n*n} indices, got {len(idx_list)}."
                    )

            # select N*N (1,Hs,Ws) → (N*N, Hs, Ws)
            block = imgs[idx_list]              # (n*n, 1, Hs, Ws)
            block = block[:, 0, :, :]          # (n*n, Hs, Ws)
            block = block.reshape(n, n, Hs, Ws)  # (n, n, Hs, Ws)

            if aggregation == "center":
                c = n // 2
                comp_img = block[c, c]  # (Hs, Ws)
            elif aggregation == "mean":
                comp_img = block.mean(axis=(0,1))
            else:  # "gaussian"
                w = _gaussian_kernel(n, gaussian_sigma).astype(block.dtype)  # (n,n)
                w = w[:, :, None, None]                                     # (n,n,1,1)
                comp_img = (block * w).sum(axis=(0,1))

            vec = comp_img.reshape(-1).astype(np.float32)

            if normalize is not None:
                if normalize.lower() == "l2":
                    denom = np.linalg.norm(vec) + 1e-12
                    vec = vec / denom
                elif normalize.lower() == "minmax":
                    vmin, vmax = np.min(vec), np.max(vec)
                    vec = (vec - vmin) / (vmax - vmin) if vmax > vmin else np.zeros_like(vec)
                else:
                    raise ValueError(f"Unknown normalize='{normalize}'")

            processed.append(vec)

    components = np.stack(processed, axis=0)  # (K, D)
    return components

def constrained_nmf(X_row: np.ndarray, components: np.ndarray):
    """
    X_row: (D,) or (1,D)
    components: (K, D) fixed basis (H)
    """
    if X_row.ndim == 1:
        X_row = X_row[None, :]  # (1,D)

    input_H = [torch.tensor(comp[None, :], dtype=torch.float32) for comp in components]
    nmf = NMF(
        X_row.shape,                        # (1, D)
        n_components=len(input_H),
        initial_components=input_H,
        fix_components=[True] * len(input_H),
    )
    nmf.fit(torch.tensor(X_row, dtype=torch.float32), beta=2)
    return nmf


def Metrics(X_reconstructed, input_X):
    
    #mse
    mse = torch.mean(X_reconstructed - input_X) ** 2
    
    #R_square
    ss_total = torch.sum((input_X - torch.mean(input_X)) ** 2)
    ss_residual = torch.sum((input_X - X_reconstructed) ** 2)
    r_square = 1 - (ss_residual / ss_total)   

    return mse,r_square

def run_cNMF(
    X_flat: np.ndarray,     # (N, D)
    components: np.ndarray  # (K, D)
) -> Tuple[np.ndarray, Sequence[float], Sequence[float]]:
    """
    Run constrained NMF per sample using fixed components (H).
    Returns:
        weights: (N, K)
        mse: list of length N
        r_square: list of length N
    """
    N, D = X_flat.shape
    K, D2 = components.shape
    assert D == D2, f"Dim mismatch: X_flat D={D}, components D={D2}"

    weights = []
    mse = []
    r_square = []

    for i in range(N):
        nmf = constrained_nmf(X_flat[i], components)
        W_i = nmf.W.detach().numpy()         # (1,K)
        weights.append(W_i[0])

        X = torch.tensor(X_flat[i][None, :], dtype=torch.float32)
        H = torch.tensor(components, dtype=torch.float32)
        X_rec = nmf.reconstruct(H, nmf.W)

        mse_i, r2_i = Metrics(X_rec, X)
        mse.append(mse_i.detach().numpy())
        r_square.append(r2_i.detach().numpy())

    weights = np.asarray(weights)  # (N, K)
    return weights, mse, r_square

#----------------------
#--------PCA-----------
#-----------------------
def run_PCA(
    X_flat: np.ndarray,
    components: int = 100,
    *,
    incremental: bool = False,
    batch_size: int = 2048,
    whiten: bool = False,
    random_state: int = 0,
) -> Tuple[np.ndarray, Any]:
    """
    Perform PCA/IncrementalPCA directly on the flattened matrix X_flat (N, D).
    Returns: pca_scores (N, components), pca_model
    """
    if X_flat.ndim != 2:
        raise ValueError(f"X_flat must be 2D (N, D), got shape {X_flat.shape}")

    if incremental:
        ipca = IncrementalPCA(n_components=components, whiten=whiten)
        # partial_fit
        for i in range(0, X_flat.shape[0], batch_size):
            ipca.partial_fit(X_flat[i:i + batch_size])
        # transform
        scores = []
        for i in range(0, X_flat.shape[0], batch_size):
            scores.append(ipca.transform(X_flat[i:i + batch_size]))
        pca_scores = np.vstack(scores)
        return pca_scores, ipca
    else:
        pca = PCA(n_components=components, whiten=whiten, random_state=random_state)
        pca_scores = pca.fit_transform(X_flat)
        return pca_scores, pca
#----------------------
#----GMM---------------
#----------------------
def _ranks(x, higher_is_better=False):
    """0 = best. Stable rank without scipy."""
    x = np.asarray(x, dtype=float)
    if higher_is_better:
        x = -x
    order = np.argsort(x)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(x))
    return ranks

def gmm_clustering(
    scores,
    loc_roi,
    n_components=None,
    max_components=10,
    random_state=42,
    covariance_type="full",
    selection="hybrid",        # "hybrid" | "bic" | "aic" | "silhouette"
    weights=(0.6, 0.2, 0.2),   # (w_bic, w_aic, w_sil) for selection="hybrid"
    verbose=True,
):
    """
    GMM clustering with model selection via BIC/AIC/Silhouette.

    Args
    ----
    scores : (n_samples, n_features)
    loc_roi : (n_samples, 2) coordinates
    n_components : int or None
        If None, search k in [2, max_components] and select by `selection`.
    max_components : int
    random_state : int
    covariance_type : str
        GMM covariance_type ("full","tied","diag","spherical")
    selection : str
        "hybrid" : rank-combine BIC (↓), AIC (↓), Silhouette (↑)
        "bic"     : minimize BIC
        "aic"     : minimize AIC
        "silhouette": maximize silhouette
    weights : tuple
        Weights (w_bic, w_aic, w_sil) used when selection="hybrid".
    verbose : bool

    Returns
    -------
    gmm : GaussianMixture
    cluster_coords : dict[int -> list[(x,y)]]
    coord_to_label : dict[(x,y) -> int]
    cluster_labels : (n_samples,)
    optimal_n : int
    silhouette : float
    """
    scores = np.asarray(scores)
    loc_roi = np.asarray(loc_roi)
    assert len(scores) == len(loc_roi), "The sample number should be consistent."

    # Search k if not fixed
    if n_components is None:
        ks = np.arange(2, max_components + 1, dtype=int)
        models, labels_all = [], []
        bics, aics, sils = [], [], []

        for k in ks:
            gmm = GaussianMixture(
                n_components=k,
                random_state=random_state,
                covariance_type=covariance_type,
            ).fit(scores)
            labels = gmm.predict(scores)
            labels_all.append(labels)
            models.append(gmm)
            bics.append(gmm.bic(scores))
            aics.append(gmm.aic(scores))
            # silhouette only meaningful when k>1 and each cluster has ≥2 points
            try:
                sil = silhouette_score(scores, labels) if k > 1 else np.nan
            except Exception:
                sil = np.nan
            sils.append(sil)

        # Decide best k
        if selection == "bic":
            best_idx = int(np.argmin(bics))
        elif selection == "aic":
            best_idx = int(np.argmin(aics))
        elif selection == "silhouette":
            # if all NaN, fallback to BIC
            if np.all(np.isnan(sils)):
                best_idx = int(np.argmin(bics))
            else:
                sils_arr = np.nan_to_num(sils, nan=-1.0)  # treat NaN as very bad
                best_idx = int(np.argmax(sils_arr))
        else:  # "hybrid"
            w_bic, w_aic, w_sil = weights
            r_bic = _ranks(bics, higher_is_better=False)
            r_aic = _ranks(aics, higher_is_better=False)
            # For silhouette, NaN -> worst rank
            sils_arr = np.array(sils, dtype=float)
            sils_arr = np.nan_to_num(sils_arr, nan=-1.0)
            r_sil = _ranks(sils_arr, higher_is_better=True)
            combined = w_bic * r_bic + w_aic * r_aic + w_sil * r_sil
            best_idx = int(np.argmin(combined))

        optimal_n = int(ks[best_idx])
        gmm = models[best_idx]
        cluster_labels = labels_all[best_idx]
        silhouette = float(np.nan_to_num(sils[best_idx], nan=np.nan))

        if verbose:
            print(
                f"[GMM] selection={selection} -> k={optimal_n} | "
                f"BIC={bics[best_idx]:.1f} AIC={aics[best_idx]:.1f} "
                f"SIL={silhouette if not np.isnan(silhouette) else float('nan'):.4f}"
            )
    else:
        optimal_n = int(n_components)
        gmm = GaussianMixture(
            n_components=optimal_n,
            random_state=random_state,
            covariance_type=covariance_type,
        )
        cluster_labels = gmm.fit_predict(scores)
        try:
            silhouette = silhouette_score(scores, cluster_labels) if optimal_n > 1 else np.nan
        except Exception:
            silhouette = np.nan
        if verbose:
            print(f"[GMM] fixed k={optimal_n} | SIL={silhouette if not np.isnan(silhouette) else float('nan'):.4f}")

    # Build mappings
    cluster_coords = {}
    coord_to_label = {}
    for lab in np.unique(cluster_labels):
        mask = (cluster_labels == lab)
        cluster_coords[int(lab)] = [tuple(xy) for xy in loc_roi[mask]]
        for coord in loc_roi[mask]:
            coord_to_label[tuple(coord)] = int(lab)

    return gmm, cluster_coords, coord_to_label, cluster_labels, optimal_n, silhouette

def calculate_cluster_metrics(gmm_model, cluster_labels, scores):
    """
    Compute the statistical metrics of clustering
    
    Args:
        gmm_model (GaussianMixture): gmm model
        cluster_labels (np.array)
        scores (np.array)
    
    Returns:
        cluster_centers (dict):  {label: center}
        cluster_cov (dict):  {label: cov_matrix}
        variation (np.array): mahalanobis distance
    """
    # model parameters
    cluster_centers = gmm_model.means_
    cluster_cov = gmm_model.covariances_
    
    # Mahalanobis distance
    variation = np.zeros(len(scores))
    for i in range(len(scores)):
        label = cluster_labels[i]
        center = cluster_centers[label]
        cov = cluster_cov[label]
        
        try:
            if cov.ndim == 1:
                cov = np.diag(cov)
                
            inv_cov = np.linalg.inv(cov)
            diff = scores[i] - center
            variation[i] = np.sqrt(diff @ inv_cov @ diff)
        except np.linalg.LinAlgError:
            # If Mahalanobis fails, Euclidean distance
            variation[i] = np.linalg.norm(scores[i] - center)
    
    # transform to the dic form
    centers_dict = {k: cluster_centers[k] for k in range(len(cluster_centers))}
    cov_dict = {k: cluster_cov[k] for k in range(len(cluster_cov))}
    
    return centers_dict, cov_dict, variation


def find_best_reference_window(top_samples_per_cluster, cluster_labels, variation, loc, w1=1, w2=1):
    """
    Select the best reference window from the first 10 samples in each cluster
    
    Args:
        top_samples_per_cluster: dict {cluster_id: {'coordinates': coord, 'distances': value, 'indices': indices}}
        cluster_labels: (n_samples,)
        variation: Mahalanobis distance array (n_samples,)
        loc: coordinates of samples (n_samples, 2)
    
    Returns:
        best_window_info: dict
    """
    # Create a coordinate-to-index mapping dictionary
    coord_to_idx = {(x, y): idx for idx, (x, y) in enumerate(loc)}
    
    # Store metrics for all candidate windows
    candidate_windows = {cid: [] for cid in top_samples_per_cluster.keys()}
    
    # Process the top samples in each cluster
    for cid, samples_info in top_samples_per_cluster.items():
        sample_coords = samples_info['coordinates']
        sample_indices = samples_info['indices']
        
        for coord, orig_idx in zip(sample_coords, sample_indices):
            center_loc = tuple(coord)
            center_indice = orig_idx
            # obtain the 3X3 window
            window_indices = []
            center_x, center_y = center_loc
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    neighbor_loc = (center_x + dx, center_y + dy)
                    
                    # Check the samples within each window in the roi
                    if neighbor_loc in coord_to_idx:
                        idx = coord_to_idx[neighbor_loc]
                        window_indices.append(idx)
            # the window has to be 3*3
            if len(window_indices) != 9:
                continue
            
            # Check whether all points in the window belong to the same cluster
            window_labels = cluster_labels[window_indices]
            if len(np.unique(window_labels)) > 1:
                continue
            
            # Calculate the Mahalanobis distance within the window
            window_distances = variation[window_indices]
            
            # Calculate the mean and variance within the window
            window_mean = np.mean(window_distances)
            window_variance = np.var(window_distances)
            
            # Calculate a new comprehensive index (the smaller the value, the better)
            metric = w1* window_mean + w2 * window_variance
            
            # Store the window information
            candidate_windows[cid].append({
                'cluster': cid,
                'center_loc': np.array(center_loc),
                'center_indice': center_indice,
                'window_points': window_indices,
                'window_mean': window_mean,
                'window_variance': window_variance,
                'metric': metric,
                'w1': w1,
                'w2': w2
            })
    
    best_windows = {}
    
    
    # If no reference candidate
    for cid, windows in candidate_windows.items():
        if not windows:
            print(f"Warning: No valid candidate windows found for cluster {cid}!")
            continue
    
    # Select the minimum metric
        best_window = min(windows, key=lambda x: x['metric'])
        best_windows[cid] = best_window
    
    
    # Print the window information
    print("="*50)
    print("Best Reference Windows per Cluster:")
    for cid, window_info in best_windows.items():
        print(f"Cluster {cid}:")
        print(f"  Center Location: {window_info['center_loc']}")
        print(f"  Metric Value: {window_info['metric']:.4f} (w1={w1}, w2={w2})")
        print(f"  Window Mean Distance: {window_info['window_mean']:.4f}")
        print(f"  Window Variance: {window_info['window_variance']:.4f}")
        print("-"*40)
    print("="*50)
    
    return best_windows


def plot_cluster_distances_ranking(gmm_model, cluster_labels, scores, loc, top_n=10,
                                   *, save_dir=None, filename=None, fmt="png", show=False):
    """
    Draw a line graph sorted by Mahalanobis distance within each cluster and return the top 10 samples with the smallest distance
    
    Args:
        gmm_model: model
        cluster_labels (np.array): cluster labels for each scan point
        scores (np.array)
        loc (np.array): coordinates of samples (n_samples, 2)
        top_n (int, optional): Defaults to 10.

    Returns:
        top_samples_per_cluster: dict {cluster_id: {'coordinates': coords, 'distances': dists, 'indices': indices}}
    """
    centers_dict, cov_dict, variation = calculate_cluster_metrics(gmm_model, cluster_labels, scores)

    # Obtain the unique labels
    unique_labels = np.unique(cluster_labels)
    n_clusters = len(unique_labels)
    
    # Color setting
    colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
    fig, ax = plt.subplots(figsize=(12, 8))

    top_samples_per_cluster = {}

    for i, label in enumerate(unique_labels):
        # Get the samples within current cluster
        cluster_mask = cluster_labels == label
        cluster_indices = np.where(cluster_mask)[0]
        cluster_distances = variation[cluster_mask]
        cluster_coords = loc[cluster_mask]
        
        # Sort by the distance
        sorted_indices = np.argsort(cluster_distances)
        sorted_distances = cluster_distances[sorted_indices]
        sorted_coords = cluster_coords[sorted_indices]
        sorted_original_indices = cluster_indices[sorted_indices]
        
        # Line graph
        ax.plot(range(len(sorted_distances)), sorted_distances, 
                color=colors[i], marker='o', markersize=3, linewidth=2,
                label=f'Cluster {label} ({len(sorted_distances)} samples)')
        
        # Highlight the top_n points
        top_n_actual = min(top_n, len(sorted_distances))
        ax.scatter(
            range(top_n_actual),
            sorted_distances[:top_n_actual],
            color=colors[i],
            s=50,
            edgecolor="black",
            linewidth=1,
            zorder=5
        )
        # Save the top_n sample information
        top_samples_per_cluster[label] = {
            'coordinates': sorted_coords[:top_n_actual],
            'distances': sorted_distances[:top_n_actual],
            'indices': sorted_original_indices[:top_n_actual]
        }
    
    ax.set_xlabel("Sample Rank (sorted by Mahalanobis distance)")
    ax.set_ylabel("Mahalanobis Distance")
    # plt.title('Mahalanobis Distance Ranking by Cluster')
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    
    # save
    if save_dir is not None:
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        if filename is None:
            filename = f"cluster_distance_ranking_top{top_n}"
        out_path = os.path.join(save_dir, f"{filename}.{fmt}")
        fig.savefig(out_path, dpi=300)
    if show:
        plt.show()
    plt.close(fig)
    
    # Print the information
    print("Top samples per cluster:")
    for label, info in top_samples_per_cluster.items():
        print(f"Cluster {label}: {len(info['coordinates'])} samples")
        print(f"  Distance range: {info['distances'][0]:.4f} - {info['distances'][-1]:.4f}")
        print(f"  Coordinates: {info['coordinates'][:3]}...")  # top samples coordinates
        print()
    
    return top_samples_per_cluster


