import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import Optional, Tuple, Dict, Literal

# optional deps
try:
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    SK_OK = True
except Exception:
    SK_OK = False

# optional umap
try:
    import umap
    UMAP_OK = True
except Exception:
    UMAP_OK = False

# optional hdbscan
try:
    import hdbscan as _hdbscan
    HDBSCAN_OK = True
except Exception:
    HDBSCAN_OK = False


# -----------------------------
# Grid helpers
# -----------------------------
def _grid_indexers(xs, ys):
    xs = np.asarray(xs, int); ys = np.asarray(ys, int)
    Xs = np.sort(np.unique(xs)); Ys = np.sort(np.unique(ys))
    x_pos = {x:i for i,x in enumerate(Xs)}
    y_pos = {y:i for i,y in enumerate(Ys)}
    H, W = len(Ys), len(Xs)
    return Xs, Ys, x_pos, y_pos, H, W

def labels_to_grid(xs, ys, labels, invalid_fill=-999):
    Xs, Ys, x_pos, y_pos, H, W = _grid_indexers(xs, ys)
    G = np.full((H, W), invalid_fill, dtype=int)
    for x, y, lab in zip(xs, ys, labels):
        G[y_pos[int(y)], x_pos[int(x)]] = int(lab)
    return G, (Xs, Ys, x_pos, y_pos)

def grid_to_labels(grid, xs, ys, maps, invalid_fill=-999):
    _, _, x_pos, y_pos = maps
    out = np.full(xs.shape[0], invalid_fill, dtype=int)
    for i,(x,y) in enumerate(zip(xs, ys)):
        out[i] = int(grid[y_pos[int(y)], x_pos[int(x)]])
    return out


# -----------------------------
# Rendering
# -----------------------------
def _render_scalar_grid_pdf(out_pdf, xs, ys, values, title=None, cmap="gray",
                            robust=True, q_low=0.02, q_high=0.98, bad_color="black"):
    """
    Save a scalar field as a PDF (grid if full; scatter otherwise). NaNs → 'bad_color' on grid, skipped on scatter.
    """
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    xs = np.asarray(xs); ys = np.asarray(ys); v = np.asarray(values, float)

    Xuniq = np.unique(xs); Yuniq = np.unique(ys)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    full = (coords == all_pairs) and (len(coords) == len(Xuniq) * len(Yuniq))

    if robust:
        finite = np.isfinite(v)
        if finite.any():
            lo = np.quantile(v[finite], q_low); hi = np.quantile(v[finite], q_high)
        else:
            lo, hi = 0.0, 1.0
    else:
        lo = np.nanmin(v); hi = np.nanmax(v)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = np.nanmin(v), np.nanmax(v)

    fig, ax = plt.subplots(1,1, figsize=(6.2,5.4), dpi=300)
    if full:
        Xsorted = np.sort(Xuniq); Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.full((H, W), np.nan, float)
        x_pos = {x:i for i,x in enumerate(Xsorted)}
        y_pos = {y:i for i,y in enumerate(Ysorted)}
        for x, y, val in zip(xs, ys, v):
            grid[y_pos[int(y)], x_pos[int(x)]] = val
        cmap_obj = plt.get_cmap(cmap).copy()
        if bad_color in ("black","white"):
            cmap_obj.set_bad(bad_color)
        im = ax.imshow(np.ma.masked_invalid(grid), origin="upper", cmap=cmap_obj,
                       vmin=lo, vmax=hi, aspect="equal", interpolation="nearest")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        good = np.isfinite(v)
        sc = ax.scatter(xs[good], ys[good], c=v[good], s=6, cmap=cmap,
                        vmin=lo, vmax=hi, linewidths=0)
        ax.invert_yaxis()
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)

    if title:
        ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _render_label_grid_pdf(out_pdf, xs, ys, labels, title=None):
    """Render integer labels as a categorical map PDF."""
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    xs = np.asarray(xs); ys = np.asarray(ys); labs = np.asarray(labels, int)
    grid, _ = labels_to_grid(xs, ys, labs, invalid_fill=-999)
    H, W = grid.shape
    uniq = np.unique(grid[grid >= 0])
    tab = plt.cm.get_cmap("tab20", max(20, len(uniq)))
    lut = {lab: tab(i) for i, lab in enumerate(uniq)}

    rgb = np.zeros((H, W, 3), float)
    for y in range(H):
        for x in range(W):
            lab = int(grid[y, x])
            if lab >= 0:
                rgb[y, x, :] = lut[lab][:3]  # RGBA → RGB
    fig, ax = plt.subplots(1,1, figsize=(6.6,5.6), dpi=300)
    ax.imshow(rgb, origin="upper", interpolation="nearest")
    if title: ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _render_embedding_scatter_pdf(out_pdf, emb2d, labels=None, title=None, alpha=0.9, s=5):
    """Scatter plot of a 2D embedding; color by labels if provided."""
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig, ax = plt.subplots(1,1, figsize=(6.4,5.2), dpi=300)
    if labels is None:
        ax.scatter(emb2d[:,0], emb2d[:,1], s=s, alpha=alpha)
    else:
        labs = np.asarray(labels, int)
        uniq = np.unique(labs)
        tab = plt.cm.get_cmap("tab20", max(20, len(uniq)))
        for i, lab in enumerate(uniq):
            sel = labs == lab
            ax.scatter(emb2d[sel,0], emb2d[sel,1], s=s, alpha=alpha, label=f"C{lab}", c=[tab(i)])
        ax.legend(loc="best", fontsize=8, markerscale=1.6, frameon=True)
    ax.set_xlabel("embed-1"); ax.set_ylabel("embed-2")
    if title: ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# Clustering utilities
# -----------------------------
def _kmeans_auto(X, kmin=2, kmax=20, seed=0):
    best_labels, best_k, best_score = None, None, -np.inf
    for K in range(max(2,kmin), max(kmin,kmax)+1):
        km = KMeans(n_clusters=K, n_init="auto", random_state=seed).fit(X)
        labels = km.labels_
        if len(np.unique(labels)) < 2:
            continue
        try:
            s = silhouette_score(X, labels)
        except Exception:
            s = -np.inf
        if s > best_score:
            best_score = s; best_k = K; best_labels = labels
    return best_labels, best_k, {"criterion": "silhouette", "score": float(best_score)}

def _gmm_auto(X, kmin=2, kmax=20, covariance_type="full", seed=0, criterion="bic"):
    best_score = np.inf
    best_labels = None
    best_k = None
    for K in range(max(2,kmin), max(kmin,kmax)+1):
        gm = GaussianMixture(n_components=K, covariance_type=covariance_type, random_state=seed).fit(X)
        score = gm.bic(X) if criterion.lower()=="bic" else gm.aic(X)
        if score < best_score:
            best_score = score; best_k = K; best_labels = gm.predict(X)
    return best_labels, best_k, {"criterion": criterion, "score": float(best_score)}

def _dbscan_auto(X, q=0.98):
    # crude heuristic for eps based on k-NN distance
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return None, {"eps": None, "min_samples": None}
    N = len(X)
    if N < 50:
        eps = None; ms = 5
    else:
        k = max(5, int(np.sqrt(N)))
        nn = NearestNeighbors(n_neighbors=k).fit(X)
        dists, _ = nn.kneighbors(X)
        kd = dists[:, -1]
        eps = float(np.quantile(kd, q))
        ms = max(2, int(np.sqrt(N)))
    return (eps, ms), {"eps": eps, "min_samples": ms}


# -----------------------------
# Manifold embedding
# -----------------------------
def _embed_2d(X, method="auto", random_state=0, perplexity=30, n_neighbors=30, min_dist=0.1,
              subsample=None):
    """
    Returns: emb2d (N,2), info
    """
    N = X.shape[0]
    ids = np.arange(N)
    if (subsample is not None) and (subsample > 0) and (subsample < N):
        rng = np.random.default_rng(random_state)
        ids = rng.choice(N, size=subsample, replace=False)
        Xuse = X[ids]
    else:
        Xuse = X
        ids = None

    info = {}
    if method == "auto":
        if UMAP_OK:
            method = "umap"
        elif SK_OK:
            method = "tsne"
        else:
            method = "pca"

    if method == "umap" and UMAP_OK:
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
                            random_state=random_state, metric="euclidean")
        E = reducer.fit_transform(Xuse)
        info.update({"method":"umap","n_neighbors":n_neighbors,"min_dist":min_dist})
    elif method == "tsne" and SK_OK:
        ts = TSNE(n_components=2, perplexity=perplexity, random_state=random_state,
                  init="pca", learning_rate="auto")
        E = ts.fit_transform(Xuse)
        info.update({"method":"tsne","perplexity":perplexity})
    else:
        # PCA fallback (fast & robust)
        p = PCA(n_components=2, random_state=random_state) if SK_OK else None
        E = p.fit_transform(Xuse) if SK_OK else np.c_[Xuse[:,0], (Xuse[:,1] if Xuse.shape[1]>1 else np.zeros(len(Xuse)))]
        info.update({"method":"pca"})

    return E, ids, info


# -----------------------------
# High-level: cluster in latent space and plot maps
# -----------------------------
def cluster_all_latents_and_plot(
    out_dir: str,
    L: np.ndarray,               # (N, D) latent features (NaN allowed)
    xs_all: np.ndarray,
    ys_all: np.ndarray,
    # clustering
    method: Literal["kmeans","gmm","dbscan","hdbscan"] = "kmeans",
    k_select: Literal["auto","fixed"] = "auto",
    k: Optional[int] = None,
    kmin: int = 2,
    kmax: int = 30,
    gmm_covariance_type: str = "full",
    gmm_criterion: Literal["bic","aic"] = "bic",
    dbscan_eps: Optional[float] = None,
    dbscan_min_samples: Optional[int] = None,
    hdbscan_min_cluster_size: int = 30,
    hdbscan_min_samples: Optional[int] = None,
    # embedding
    embed_method: Literal["auto","umap","tsne","pca"] = "auto",
    embed_perplexity: int = 30,
    embed_neighbors: int = 30,
    embed_min_dist: float = 0.1,
    embed_subsample: Optional[int] = 20000,  # speed safety for huge N
    random_state: int = 0,
    # outputs
    labelmap_title: Optional[str] = "Latent-space cluster label map",
    scatter_title: Optional[str] = "Latent-space embedding (colored by cluster)",
    dpi: int = 300,
) -> Dict:
    """
    Clusters ALL pixels in the D-dimensional latent space and exports:
      - a 2D embedding scatter PDF (colored by cluster)
      - a cluster label map PDF in (x,y) space
      - a CSV with (x,y, cluster)

    Notes:
      - Rows with any NaN across D dims are excluded from clustering/embedding.
      - The label map covers all coords; invalid rows are filled with -999.
    """
    os.makedirs(out_dir, exist_ok=True)
    xs = np.asarray(xs_all, int); ys = np.asarray(ys_all, int)
    L = np.asarray(L, float)
    if L.ndim != 2:
        raise ValueError("L must be (N, D).")

    valid = np.isfinite(L).all(axis=1)
    X = L[valid]
    xs_v = xs[valid]; ys_v = ys[valid]
    if X.shape[0] < 10:
        raise RuntimeError("Not enough valid rows to cluster.")

    # ---- clustering
    if method == "kmeans":
        if k_select == "fixed":
            K = int(max(2, k if k is not None else 8))
            km = KMeans(n_clusters=K, n_init="auto", random_state=random_state).fit(X)
            labels_v = km.labels_; info = {"method":"kmeans","k":K,"criterion":"fixed"}
        else:
            if not SK_OK:
                raise RuntimeError("scikit-learn required for KMeans auto.")
            labels_v, K, extra = _kmeans_auto(X, kmin=kmin, kmax=kmax, seed=random_state)
            info = {"method":"kmeans","k":int(K), **extra}
    elif method == "gmm":
        if k_select == "fixed":
            K = int(max(2, k if k is not None else 8))
            gm = GaussianMixture(n_components=K, covariance_type=gmm_covariance_type,
                                 random_state=random_state).fit(X)
            labels_v = gm.predict(X); info = {"method":"gmm","k":K,"criterion":"fixed"}
        else:
            if not SK_OK:
                raise RuntimeError("scikit-learn required for GMM auto.")
            labels_v, K, extra = _gmm_auto(X, kmin=kmin, kmax=kmax,
                                           covariance_type=gmm_covariance_type,
                                           seed=random_state, criterion=gmm_criterion)
            info = {"method":"gmm","k":int(K), **extra}
    elif method == "dbscan":
        if not SK_OK:
            raise RuntimeError("scikit-learn required for DBSCAN.")
        if dbscan_eps is None or dbscan_min_samples is None:
            (eps, ms), auto = _dbscan_auto(X, q=0.98)
            eps = 0.5 if eps is None else float(eps)
            ms  =  max(3, int(np.sqrt(len(X)))) if auto["min_samples"] is None else int(auto["min_samples"])
        else:
            eps = float(dbscan_eps); ms = int(dbscan_min_samples)
        db = DBSCAN(eps=eps, min_samples=ms).fit(X)
        labels_v = db.labels_
        info = {"method":"dbscan","eps":float(eps),"min_samples":int(ms)}
    elif method == "hdbscan":
        if not HDBSCAN_OK:
            raise RuntimeError("hdbscan is not installed. pip install hdbscan")
        clusterer = _hdbscan.HDBSCAN(min_cluster_size=int(hdbscan_min_cluster_size),
                                     min_samples=None if hdbscan_min_samples is None else int(hdbscan_min_samples))
        labels_v = clusterer.fit_predict(X)
        info = {"method":"hdbscan","min_cluster_size":int(hdbscan_min_cluster_size),
                "min_samples":None if hdbscan_min_samples is None else int(hdbscan_min_samples)}
    else:
        raise ValueError("method must be 'kmeans','gmm','dbscan','hdbscan'.")

    # ---- embedding
    emb2d, subs_ids, emb_info = _embed_2d(
        X, method=embed_method, random_state=random_state,
        perplexity=embed_perplexity, n_neighbors=embed_neighbors, min_dist=embed_min_dist,
        subsample=embed_subsample
    )
    if subs_ids is None:
        labels_for_scatter = labels_v
    else:
        labels_for_scatter = labels_v[subs_ids]

    # ---- outputs
    scatter_pdf = os.path.join(out_dir, f"latent_embedding_{info['method']}.svg")
    _render_embedding_scatter_pdf(scatter_pdf, emb2d, labels=labels_for_scatter,
                                  title=scatter_title)

    # full label vector aligned to all coords
    labels_all = -999 * np.ones(xs.shape[0], dtype=int)
    labels_all[valid] = labels_v
    labelmap_pdf = os.path.join(out_dir, f"latent_cluster_labelmap_{info['method']}.svg")
    _render_label_grid_pdf(labelmap_pdf, xs, ys, labels_all, title=labelmap_title)

    assign_csv = os.path.join(out_dir, f"latent_cluster_assignments_{info['method']}.csv")
    df = pd.DataFrame({"x": xs, "y": ys, "cluster": labels_all})
    df.to_csv(assign_csv, index=False)

    return {
        "clustering": info,
        "embedding": emb_info,
        "scatter_pdf": scatter_pdf,
        "labelmap_pdf": labelmap_pdf,
        "assignments_csv": assign_csv,
    }


# -----------------------------
# Export all latent feature maps (per-dimension)
# -----------------------------
def export_all_latent_maps(
    out_dir: str,
    xs_all: np.ndarray,
    ys_all: np.ndarray,
    L: np.ndarray,                   # (N, D)
    cmap: str = "gray",
    robust: bool = True,
    q_low: float = 0.02,
    q_high: float = 0.98,
    title_prefix: Optional[str] = None
):
    """
    Save each latent dimension as a PDF heatmap (one PDF per channel).
    NaNs are handled; robust quantiles by default for vmin/vmax.
    """
    os.makedirs(out_dir, exist_ok=True)
    xs = np.asarray(xs_all); ys = np.asarray(ys_all)
    L = np.asarray(L, float)
    N, D = L.shape
    pdfs = []
    for d in range(D):
        v = L[:, d]
        out_pdf = os.path.join(out_dir, f"latent_map_d{d}.pdf")
        title = f"{title_prefix or 'Latent'} d{d}"
        _render_scalar_grid_pdf(out_pdf, xs, ys, v, title=title, cmap=cmap,
                                robust=robust, q_low=q_low, q_high=q_high)
        pdfs.append(out_pdf)
    return {"count": D, "pdfs": pdfs}


