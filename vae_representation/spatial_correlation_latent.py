import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import pandas as pd
from scipy.ndimage import generic_filter, label as cc_label, distance_transform_edt, gaussian_filter

# try sklearn for silhouette / DBSCAN
try:
    from sklearn.metrics import silhouette_score
    from sklearn.cluster import DBSCAN, KMeans
    SK_OK = True
except Exception:
    SK_OK = False


# =========================
# Grid-aware spatial post-processing
# =========================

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

# ---- majority vote, ignoring negatives (-1=noise; -999=missing) ----
def _mode_ignore_negative(window):
    vals = window.astype(int)
    vals = vals[vals >= 0]
    if vals.size == 0:
        return -1
    u, c = np.unique(vals, return_counts=True)
    return int(u[np.argmax(c)])

def majority_filter_grid(grid_labels, n_iter=1, radius=1):
    """
    radius=1 -> 3x3; radius=2 -> 5x5, etc.
    """
    out = grid_labels.copy()
    size = 2*int(radius) + 1
    for _ in range(int(n_iter)):
        out = generic_filter(out, _mode_ignore_negative, size=size, mode="nearest")
    return out

# ---- Remove small connected components per label (8-neighborhood) ----
def remove_small_components_grid(grid_labels, min_size=50):
    out = grid_labels.copy()
    structure = np.ones((3,3), int)  # 8-neighborhood
    for lab in np.unique(out[out >= 0]):
        mask = (out == lab)
        cc, n = cc_label(mask, structure=structure)
        for k in range(1, n+1):
            comp = (cc == k)
            if comp.sum() < int(min_size):
                ys, xs = np.where(comp)
                for y, x in zip(ys, xs):
                    neigh = out[max(y-1,0):y+2, max(x-1,0):x+2].ravel()
                    neigh = neigh[neigh >= 0]
                    out[y, x] = int(np.bincount(neigh).argmax()) if neigh.size else -1
    return out


# =========================
# Potts/CRF (ICM) smoothing
# =========================
def potts_icm_on_grid(
    xs, ys, valid_mask, Xcl_valid, init_labels_valid,
    lam=1.0, iters=3, neigh="8", invalid_fill=-999
):
    """
    xs, ys           : full-field integer coords (N,)
    valid_mask       : bool (N,) for valid pixels
    Xcl_valid        : (Nv, F) features used for clustering (e.g. [αx, αy, v])
    init_labels_valid: (Nv,) initial labels (>=0; may contain -1)
    lam              : Potts smoothness weight
    iters            : ICM iterations
    neigh            : '4' or '8' neighborhood
    """
    xs = np.asarray(xs, int); ys = np.asarray(ys, int)
    labs_full = invalid_fill * np.ones(xs.shape[0], dtype=int)
    labs_full[valid_mask] = init_labels_valid

    grid, maps = labels_to_grid(xs, ys, labs_full, invalid_fill=invalid_fill)
    H, W = grid.shape

    uniq = sorted([int(l) for l in np.unique(init_labels_valid) if int(l) >= 0])
    K = len(uniq)
    if K < 2:
        return init_labels_valid

    # cluster centers in Xcl space (data term), computed from init labels
    centers = []
    for lab in uniq:
        centers.append(Xcl_valid[init_labels_valid == lab].mean(axis=0))
    centers = np.vstack(centers)  # K x F

    # neighborhood
    if str(neigh) == "4":
        NBS = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        NBS = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    # pack Xcl back to grid (only valid cells matter)
    F = Xcl_valid.shape[1]
    Xs_u, Ys_u, x_pos, y_pos = maps
    Xgrid = np.zeros((H, W, F), float)
    vi = 0
    for i,(x,y,v) in enumerate(zip(xs, ys, valid_mask)):
        if not v: 
            continue
        Xgrid[y_pos[int(y)], x_pos[int(x)], :] = Xcl_valid[vi]
        vi += 1

    # ICM iterations
    for _ in range(int(iters)):
        changed = 0
        for y in range(H):
            for x in range(W):
                cur = grid[y,x]
                if cur == invalid_fill:
                    continue
                xfeat = Xgrid[y,x,:]
                data_cost = np.sum((centers - xfeat)**2, axis=1)  # K,

                neigh_vals = []
                for dy,dx in NBS:
                    yy, xx = y+dy, x+dx
                    if 0 <= yy < H and 0 <= xx < W:
                        labn = grid[yy,xx]
                        if labn >= 0:
                            neigh_vals.append(labn)
                if len(neigh_vals) == 0:
                    smooth = np.zeros(K)
                else:
                    neigh_vals = np.asarray(neigh_vals, int)
                    smooth = np.array([np.sum(neigh_vals != uniq[k]) for k in range(K)], float)

                cost = data_cost + float(lam) * smooth
                new_lab_idx = int(np.argmin(cost))
                new_lab = uniq[new_lab_idx]
                if new_lab != cur:
                    grid[y,x] = new_lab
                    changed += 1
        if changed == 0:
            break

    labels_full_new = grid_to_labels(grid, xs, ys, maps, invalid_fill=invalid_fill)
    return labels_full_new[valid_mask]


# =========================
# Scoring (Moran's I) and clustering helpers
# =========================
def _morans_I(values, xs, ys, k=8, eps=1e-12):
    v = np.asarray(values, float).ravel()
    x = np.asarray(xs, float).ravel()
    y = np.asarray(ys, float).ravel()
    valid = np.isfinite(v) & np.isfinite(x) & np.isfinite(y)
    if valid.sum() < max(10, k+1):
        return np.nan
    v = v[valid]
    pts = np.column_stack([x[valid], y[valid]])
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=min(k+1, len(pts)))
    dists = dists[:, 1:]
    idxs  = idxs[:, 1:]
    w = 1.0 / np.maximum(dists, eps)
    N = v.shape[0]
    z = v - v.mean()
    denom = np.sum(z*z)
    if denom <= 0:
        return np.nan
    I = (N / (w.sum() + eps)) * (np.sum(w * (z[:, None] * z[idxs])) / (denom + eps))
    return float(I)

def _kmeans_np_fixedK(X, K=5, n_init=10, max_iter=100, seed=0):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    best_inertia = np.inf
    best_labels = None
    best_centers = None
    for _ in range(n_init):
        centers = np.empty((K, X.shape[1]), float)
        centers[0] = X[rng.integers(N)]
        d2 = np.sum((X - centers[0])**2, axis=1)
        for k in range(1, K):
            probs = d2 / (d2.sum() + 1e-12)
            idx = rng.choice(N, p=probs)
            centers[k] = X[idx]
            d2 = np.minimum(d2, np.sum((X - centers[k])**2, axis=1))
        for _it in range(max_iter):
            dist2 = np.sum((X[:, None, :] - centers[None, :, :])**2, axis=2)
            labels = np.argmin(dist2, axis=1)
            new_centers = np.zeros_like(centers)
            counts = np.bincount(labels, minlength=K)
            for k in range(K):
                new_centers[k] = X[labels == k].mean(axis=0) if counts[k] > 0 else X[rng.integers(N)]
            if np.linalg.norm(new_centers - centers) < 1e-6:
                centers = new_centers; break
            centers = new_centers
        inertia = np.sum((X - centers[labels])**2)
        if inertia < best_inertia:
            best_inertia, best_labels, best_centers = inertia, labels.copy(), centers.copy()
    return best_labels, best_centers, float(best_inertia)

def _kmeans_np_autoK(X, kmin=2, kmax=10, seed=0):
    kmin = int(max(2, kmin)); kmax = int(max(kmin, kmax))
    best_labels = None
    best_k = None
    info = {"criterion": None, "score": None}

    if SK_OK:
        best_score = -np.inf
        for K in range(kmin, kmax+1):
            km = KMeans(n_clusters=K, n_init="auto", random_state=seed).fit(X)
            labels = km.labels_
            if len(np.unique(labels)) < 2:
                continue
            try:
                s = silhouette_score(X, labels)
            except Exception:
                s = -np.inf
            if s > best_score:
                best_score = s
                best_k = K
                best_labels = labels
        if best_labels is not None:
            info.update({"criterion": "silhouette", "score": float(best_score), "k": int(best_k)})
            return best_labels, best_k, info

    # fallback: elbow
    Ks, inertias, all_labels = [], [], []
    for K in range(kmin, kmax+1):
        labels, centers, inertia = _kmeans_np_fixedK(X, K=K, n_init=10, max_iter=200, seed=seed)
        Ks.append(K); inertias.append(inertia); all_labels.append(labels)
    inertias = np.asarray(inertias, float)

    if len(Ks) >= 3:
        d1 = np.diff(inertias)
        d2 = np.diff(d1)
        elbow_idx = int(np.argmin(d2)) + 1
        best_k = Ks[elbow_idx]
        best_labels = all_labels[elbow_idx]
        info.update({"criterion": "elbow(d2)", "score": float(d2[elbow_idx-1]), "k": int(best_k)})
    else:
        best_k = Ks[0]
        best_labels = all_labels[0]
        info.update({"criterion": "inertia", "score": float(inertias[0]), "k": int(best_k)})
    return best_labels, best_k, info

def _heuristic_dbscan_eps(X, k=None, q=0.98):
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return None
    N = len(X)
    if N < 5:
        return None
    if k is None:
        k = max(2, int(np.sqrt(N)))
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dists, _ = nn.kneighbors(X)
    kd = dists[:, -1]
    return float(np.quantile(kd, q))


# =========================
# Visualization helpers
# =========================
def _colors_for_labels(unique_labels, base_colors=None):
    labs = [int(l) for l in unique_labels if int(l) != -1]
    K = len(labs)
    if base_colors is None or len(base_colors) < K:
        tab = plt.cm.get_cmap("tab20", max(20, K))
        base_colors = [tab(i) for i in range(K)]
    lut = {lab: base_colors[i] for i, lab in enumerate(labs)}
    return lut

def _plot_feature_clusters_pdf(
    out_pdf, xs, ys, valid_mask, labels_valid, unique_labels,
    base_colors=None, dpi=300
):
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    xs = np.asarray(xs, float).ravel()
    ys = np.asarray(ys, float).ravel()

    xv = xs[valid_mask]
    yv = ys[valid_mask]
    Xuniq = np.unique(xv); Yuniq = np.unique(yv)
    all_pairs = {(int(x), int(y)) for x in Xuniq for y in Yuniq}
    coords_valid = {(int(x), int(y)) for x, y in zip(xv, yv)}
    full_grid = (coords_valid == all_pairs) and (len(coords_valid) == len(Xuniq) * len(Yuniq))

    lut = _colors_for_labels(unique_labels, base_colors=base_colors)

    fig, ax = plt.subplots(1, 1, figsize=(7, 6), dpi=dpi)
    if full_grid:
        Xsorted = np.sort(Xuniq); Ysorted = np.sort(Yuniq)
        H, W = len(Ysorted), len(Xsorted)
        grid = np.zeros((H, W, 3), dtype=float)  # background black
        x_pos = {x: i for i, x in enumerate(Xsorted)}
        y_pos = {y: i for i, y in enumerate(Ysorted)}
        for (x, y, lab) in zip(xv.astype(int), yv.astype(int), labels_valid):
            color = (0.6, 0.6, 0.6) if int(lab) == -1 else plt.matplotlib.colors.to_rgb(lut[int(lab)])
            grid[y_pos[y], x_pos[x], :] = np.array(color)
        ax.imshow(grid, origin="upper", aspect="equal", interpolation="nearest", resample=False)
    else:
        nan_idx = ~valid_mask
        if np.any(nan_idx):
            ax.scatter(xs[nan_idx], ys[nan_idx], s=6, c=[(0,0,0)], linewidths=0, label="NaN")
        for lab in sorted(unique_labels):
            sel = np.zeros_like(valid_mask, dtype=bool)
            sel[valid_mask] = (labels_valid == lab)
            if not np.any(sel):
                continue
            if int(lab) == -1:
                col = (0.6, 0.6, 0.6)
                name = "Noise"
            else:
                col = lut[int(lab)]
                name = f"C{int(lab)}"
            ax.scatter(xs[sel], ys[sel], s=6, c=[col], linewidths=0, label=name)
        ax.invert_yaxis()
        # leg = ax.legend(loc="upper left", frameon=True, fontsize=9)
        # leg.get_frame().set_facecolor("white")
        # leg.get_frame().set_alpha(0.95)
        # leg.get_frame().set_edgecolor("#CCCCCC")

    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect('equal', adjustable='box')
    ax.margins(0)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.0, format="pdf")
    plt.close(fig)


# =========================
# Main (kmeans with kmin/kmax OR dbscan)
# =========================
def export_top_moran_features(
    out_dir,
    L, xs_all, ys_all,
    top_n=5,
    k_neighbors=8,
    # k-means
    cluster_method="kmeans",     # "kmeans" | "dbscan"
    k_select="auto",             # "auto" | "fixed"
    kmin=2, kmax=10,             # for auto
    cluster_K=5,                 # for fixed
    # DBSCAN
    dbscan_eps=None, dbscan_min_samples=None,
    # common
    spatial_weight=1.0,
    feature_names=None,
    dpi=300,
    base_colors=None,
    seed=0,
    # --- NEW: latent pre-smoothing ---
    pre_smooth_latent=False,
    pre_smooth_mode="gaussian",      # "gaussian" | "bilateral"
    pre_smooth_sigma_xy=1.5,         # used in both modes
    pre_smooth_sigma_v=1.0,          # only for "bilateral"
    # denoise knobs
    post_majority=False, majority_iters=1, min_component=0,
    # Potts/CRF knobs
    use_potts=False, potts_lambda=1.5, potts_iters=3, potts_neigh="8",
    # majority window radius
    majority_radius=2,
):
    """
    Moran's I ranks latent dims; for top-N:
      - Build features [α*x_norm, α*y_norm, standardized v]
      - Cluster (kmeans auto/fixed OR DBSCAN)
      - Spatial post: majority vote (radius), small-comp removal, optional Potts/ICM
      - Plot PDF and save CSV
    """
    os.makedirs(out_dir, exist_ok=True)
    xs = np.asarray(xs_all, float).ravel()
    ys = np.asarray(ys_all, float).ravel()
    L = np.asarray(L, float)
    N, D = L.shape

    # 1) Moran ranking
    moran_vals = [_morans_I(L[:, d], xs, ys, k=k_neighbors) for d in range(D)]
    names = feature_names if (feature_names and len(feature_names) == D) else [f"d{d}" for d in range(D)]
    ranking = (
        pd.DataFrame({"dim": np.arange(D, dtype=int), "name": names, "morans_I": moran_vals})
        .sort_values("morans_I", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    rank_csv = os.path.join(out_dir, "moran_ranking.csv")
    ranking.to_csv(rank_csv, index=False)

    out_features = []
    for r in range(min(top_n, len(ranking))):
        dim = int(ranking.loc[r, "dim"])
        name = str(ranking.loc[r, "name"])
        Ival = float(ranking.loc[r, "morans_I"]) if np.isfinite(ranking.loc[r, "morans_I"]) else np.nan

        v = L[:, dim]
        valid = np.isfinite(v) & np.isfinite(xs) & np.isfinite(ys)
        if valid.sum() == 0:
            out_features.append({"dim": dim, "name": name, "moransI": Ival, "pdf": None, "assign_csv": None})
            continue

        xv, yv, vv = xs[valid], ys[valid], v[valid]

        # normalize coords & standardize value
        x_min, x_max = xv.min(), xv.max()
        y_min, y_max = yv.min(), yv.max()
        x_norm = (xv - x_min) / max(x_max - x_min, 1e-9)
        y_norm = (yv - y_min) / max(y_max - y_min, 1e-9)

        # (optional) grid-aware latent pre-smoothing
        if pre_smooth_latent:
            xv_i = np.asarray(xv, int); yv_i = np.asarray(yv, int)
            Xu = np.sort(np.unique(xv_i)); Yu = np.sort(np.unique(yv_i))
            x_pos = {x:i for i,x in enumerate(Xu)}
            y_pos = {y:i for i,y in enumerate(Yu)}
            H, W = len(Yu), len(Xu)
            grid = np.full((H, W), np.nan, float)
            for x, y, val in zip(xv_i, yv_i, vv):
                grid[y_pos[y], x_pos[x]] = val

            mask = np.isfinite(grid)
            if not mask.all():
                inds = distance_transform_edt(~mask, return_indices=True)[1]
                grid[~mask] = grid[inds[0, ~mask], inds[1, ~mask]]

            if pre_smooth_mode == "gaussian":
                grid_sm = gaussian_filter(grid, sigma=pre_smooth_sigma_xy)
            elif pre_smooth_mode == "bilateral":
                base = gaussian_filter(grid, sigma=pre_smooth_sigma_xy)
                resid = grid - base
                w = np.exp(- (resid**2) / (2*pre_smooth_sigma_v**2 + 1e-12))
                grid_sm = w*grid + (1-w)*base
            else:
                raise ValueError("pre_smooth_mode must be 'gaussian' or 'bilateral'.")

            vv = np.array([grid_sm[y_pos[y], x_pos[x]] for x, y in zip(xv_i, yv_i)], dtype=float)

        v_mean, v_std = vv.mean(), (vv.std() if vv.std() > 0 else 1.0)
        v_stdzd = (vv - v_mean) / v_std

        # Feature for clustering (and Potts data term)
        Xcl = np.column_stack([spatial_weight * x_norm,
                               spatial_weight * y_norm,
                               v_stdzd])

        # 2) clustering
        if cluster_method.lower() == "kmeans":
            if k_select.lower() == "fixed":
                K_use = int(max(2, cluster_K))
                labels_valid, _, _ = _kmeans_np_fixedK(Xcl, K=K_use, n_init=10, max_iter=200, seed=seed)
                tag_method = f"kmeansK{K_use}_fixed"
            elif k_select.lower() == "auto":
                labels_valid, K_use, info = _kmeans_np_autoK(Xcl, kmin=kmin, kmax=kmax, seed=seed)
                tag_method = f"kmeansK{K_use}_{info['criterion']}"
            else:
                raise ValueError("k_select must be 'auto' or 'fixed' for kmeans.")
        elif cluster_method.lower() == "dbscan":
            eps = float(dbscan_eps) if dbscan_eps is not None else _heuristic_dbscan_eps(Xcl, k=None, q=0.98)
            ms  = int(dbscan_min_samples) if dbscan_min_samples is not None else max(2, int(np.sqrt(len(Xcl))))
            if SK_OK:
                labels_valid = DBSCAN(eps=(0.5 if eps is None else float(eps)), min_samples=ms).fit(Xcl).labels_
            else:
                raise RuntimeError("DBSCAN needs scikit-learn. Install sklearn or use kmeans.")
            tag_method = f"dbscan_eps{('auto' if eps is None else f'{eps:.3g}')}_m{ms}"
        else:
            raise ValueError("cluster_method must be 'kmeans' or 'dbscan'.")

        # 3) OPTIONAL spatial post-processing on the full grid
        if post_majority or (min_component and min_component > 0) or use_potts:
            labels_full = -999 * np.ones_like(valid, dtype=int)
            labels_full[valid] = labels_valid
            grid, maps = labels_to_grid(xs.astype(int), ys.astype(int), labels_full, invalid_fill=-999)

            if post_majority:
                grid = majority_filter_grid(grid, n_iter=int(majority_iters), radius=int(majority_radius))
            if min_component and min_component > 0:
                grid = remove_small_components_grid(grid, min_size=int(min_component))
            labels_valid = grid_to_labels(grid, xs.astype(int), ys.astype(int), maps, invalid_fill=-999)[valid]

            if use_potts:
                labels_valid = potts_icm_on_grid(
                    xs.astype(int), ys.astype(int), valid_mask=valid,
                    Xcl_valid=Xcl, init_labels_valid=labels_valid,
                    lam=float(potts_lambda), iters=int(potts_iters), neigh=str(potts_neigh)
                )

        # 4) outputs (PDF + CSV)
        unique_labels = np.unique(labels_valid)
        tag = f"{name}_d{dim}_I{Ival:.3f}_{tag_method}"
        pdf_path = os.path.join(out_dir, f"cluster_feature_{tag}.pdf")
        assign_csv = os.path.join(out_dir, f"assignments_{tag}.csv")

        _plot_feature_clusters_pdf(
            pdf_path, xs, ys, valid_mask=valid, labels_valid=labels_valid,
            unique_labels=unique_labels, base_colors=base_colors, dpi=dpi
        )

        df_assign = pd.DataFrame({
            "x": xs.astype(int), "y": ys.astype(int),
            "value": v, "cluster": -1
        })
        df_assign.loc[valid, "cluster"] = labels_valid
        df_assign.to_csv(assign_csv, index=False)

        out_features.append({
            "dim": dim, "name": name, "moransI": Ival,
            "pdf": pdf_path, "assign_csv": assign_csv,
            "method": cluster_method, "tag": tag_method
        })

    return {"ranking_csv": rank_csv, "features": out_features}
