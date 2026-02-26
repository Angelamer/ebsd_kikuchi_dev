from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import kikuchipy as kp
from orix.quaternion import Rotation

import umap
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from config_loader import load_config


# =========================
# Config
# =========================
CFG = load_config()
PATH_CFG = CFG.get("paths", {})
FILE_CFG = CFG.get("files", {})
SCRIPT_CFG = CFG.get("umap_sampling_retrain", {})

OUT_ROOT = Path(PATH_CFG.get("out_root", "simulated_sampling_nickel_t3"))
MODEL_PATH = OUT_ROOT / "models" / FILE_CFG.get("model_bundle", "umap_ni_sim_ipf.joblib")
OUT_DIR = OUT_ROOT / "experimental_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ROI selection (inclusive ranges)
ROI_XRANGE = tuple(SCRIPT_CFG.get("roi", {}).get("x", [0, 74]))
ROI_YRANGE = tuple(SCRIPT_CFG.get("roi", {}).get("y", [0, 54]))

# retrain UMAP with simulated + selected experimental
UMAP_N_COMPONENTS = int(SCRIPT_CFG.get("umap", {}).get("n_components", 24))
UMAP_N_NEIGHBORS = int(SCRIPT_CFG.get("umap", {}).get("n_neighbors", 30))
UMAP_MIN_DIST = float(SCRIPT_CFG.get("umap", {}).get("min_dist", 0.05))
UMAP_METRIC = str(SCRIPT_CFG.get("umap", {}).get("metric", "cosine"))
RANDOM_STATE = int(SCRIPT_CFG.get("umap", {}).get("random_state", 0))
SSUP = bool(SCRIPT_CFG.get("umap", {}).get("semi_supervised", False))
TARGET_WEIGHT = float(SCRIPT_CFG.get("umap", {}).get("target_weight", 0.5))
TARGET_METRIC = str(SCRIPT_CFG.get("umap", {}).get("target_metric", "euclidean"))
TARGET_REP = str(SCRIPT_CFG.get("umap", {}).get("target_rep", "rotvec")).lower()
# indexing used ONLY for reliability computation (sim-only latent NN)
TOPK = int(SCRIPT_CFG.get("topk", 10))
USE_NCC_REFINE = bool(SCRIPT_CFG.get("use_ncc_refine", False))
NCC_EPS = float(SCRIPT_CFG.get("ncc_eps", 1e-8))

RUN_ID = str(SCRIPT_CFG.get("run_id", "umap_run3"))

REL_CFG = SCRIPT_CFG.get("reliability", {})
USE_RELIABILITY_FILTER = bool(REL_CFG.get("use_filter", True))
R_QUANTILE = float(REL_CFG.get("r_quantile", 0.75))
T_AGREE = float(REL_CFG.get("t_agree", 0.7))
AGREE_K = int(REL_CFG.get("agree_kernel", 3))
MIS_NEIGHBOR = str(REL_CFG.get("mis_neighbor", "8"))
TMEAN_QUANTILE = float(REL_CFG.get("tmean_quantile", 0.5))

ALPHA = float(REL_CFG.get("alpha", 8.0))
BETA  = float(REL_CFG.get("beta", 8.0))
GAMMA = float(REL_CFG.get("gamma", 0.6))
DELTA = float(REL_CFG.get("delta", 10.0))

DIST_Q = float(REL_CFG.get("dist_quantile", 0.7))
ETA = float(REL_CFG.get("eta", 8.0))

EPS = float(REL_CFG.get("eps", 1e-8))
SAVE_REL_MAPS = bool(REL_CFG.get("save_maps", True))
MAX_PER_GRAIN = int(REL_CFG.get("max_per_grain", 10))
MIN_PER_GRAIN = int(REL_CFG.get("min_per_grain", 1))
SCATTER_IPF_DIR = str(SCRIPT_CFG.get("scatter_ipf_direction", "x")).lower()
# =========================
# Helpers
# =========================
def per_pattern_normalize(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32, copy=False)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return (X - mu) / sd

def cosine_sim_matrix(vec, mat, eps=1e-8):
    v = vec.astype(np.float32, copy=False)
    M = mat.astype(np.float32, copy=False)
    v_norm = np.linalg.norm(v) + eps
    M_norm = np.linalg.norm(M, axis=1) + eps
    return (M @ v) / (M_norm * v_norm)

def quat_angle_deg(q_rel):
    # q_rel (...,4) scalar-first
    w = np.clip(np.abs(q_rel[..., 0]), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(w))

def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1[...,0], q1[...,1], q1[...,2], q1[...,3]
    w2, x2, y2, z2 = q2[...,0], q2[...,1], q2[...,2], q2[...,3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return np.stack([w,x,y,z], axis=-1)

def quat_inv(q):
    out = q.copy()
    out[..., 1:] *= -1.0
    return out

def rotations_to_quat_array(R):
    if hasattr(R, "as_quaternion"):
        q = R.as_quaternion()
    elif hasattr(R, "quaternion"):
        q = R.quaternion
    else:
        q = R.data
    q = np.asarray(q, dtype=np.float32).reshape(-1, 4)
    return q

def misorientation_deg_quat(q1, q2):
    """
    q1,q2: (N,4) scalar-first, unit
    returns angle in deg between q1 and q2 (NO symmetry reduction).
    """
    q_rel = quat_mul(quat_inv(q1), q2)
    return quat_angle_deg(q_rel).astype(np.float32)
def rotations_to_target_y(R: Rotation, rep: str) -> np.ndarray:
    rep = str(rep).lower()
    if rep == "rotvec":
        ax = R.to_axes_angles()
        axis = np.asarray(ax.axis.data, dtype=np.float32)
        ang = np.asarray(ax.angle, dtype=np.float32)
        return (axis * ang[:, None]).astype(np.float32)
    if rep == "euler":
        y = np.asarray(R.to_euler(degrees=True), dtype=np.float32)
        if y.ndim == 3:
            y = y[:, 0, :]
        return y.astype(np.float32)
    if rep == "quat":
        q = np.asarray(R.data, dtype=np.float32).reshape(-1, 4)
        return q.astype(np.float32)
    raise ValueError(f"Unsupported target_rep={rep}. Use rotvec/euler/quat.")
def build_circular_mask(det_shape, kind="circular", invert=False):
    m = kp.filters.Window(kind, det_shape).astype(bool)
    return (~m) if invert else m

def sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))

def compute_latent_margin(dist_topk, eps=1e-8):
    # (N,K) -> (N,)
    if dist_topk.shape[1] < 2:
        return np.zeros((dist_topk.shape[0],), dtype=np.float32)
    d1 = dist_topk[:, 0]
    d2 = dist_topk[:, 1]
    return ((d2 - d1) / (d2 + eps)).astype(np.float32)

def compute_ncc_margin(X_query, X_sim, idx_topk, eps=1e-8):
    """
    For each query, compute cosine sims against its topk candidates.
    Return:
      best_idx: (N,) chosen by NCC
      m_ncc:    (N,) c1-c2 (>=0 typically)
      c1:       (N,) best cosine
    """
    N, K = idx_topk.shape
    best_idx = np.empty((N,), dtype=np.int64)
    m_ncc = np.zeros((N,), dtype=np.float32)
    c1s = np.zeros((N,), dtype=np.float32)

    for i in range(N):
        cands = idx_topk[i]
        sims = cosine_sim_matrix(X_query[i], X_sim[cands], eps=eps)
        order = np.argsort(-sims)
        best = order[0]
        best_idx[i] = int(cands[best])
        c1 = float(sims[order[0]])
        c2 = float(sims[order[1]]) if K > 1 else (c1 - 1.0)
        c1s[i] = c1
        m_ncc[i] = (c1 - c2)
    return best_idx, m_ncc, c1s

def compute_agree_map(idx_img, k=3):
    """
    idx_img: (H,W) int
    agree = (mode count)/(window size)
    """
    H, W = idx_img.shape
    r = k // 2
    agree = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        y0 = max(0, y - r); y1 = min(H, y + r + 1)
        for x in range(W):
            x0 = max(0, x - r); x1 = min(W, x + r + 1)
            patch = idx_img[y0:y1, x0:x1].reshape(-1)
            _, counts = np.unique(patch, return_counts=True)
            agree[y, x] = float(counts.max() / patch.size)
    return agree

def compute_mean_mis_map(q_img, neighbor="8"):
    """
    q_img: (H,W,4) scalar-first quats
    mean misorientation (deg) to neighbors
    """
    H, W, _ = q_img.shape
    mean_mis = np.full((H, W), np.nan, dtype=np.float32)

    if str(neighbor) == "4":
        neigh = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        neigh = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    for y in range(H):
        for x in range(W):
            q0 = q_img[y, x].reshape(1, 4)
            angles = []
            for dy, dx in neigh:
                yy = y + dy; xx = x + dx
                if 0 <= yy < H and 0 <= xx < W:
                    qn = q_img[yy, xx].reshape(1, 4)
                    ang = float(misorientation_deg_quat(q0, qn)[0])
                    angles.append(ang)
            if angles:
                mean_mis[y, x] = float(np.mean(angles))
    return mean_mis

def compute_reliability(m_lat, m_ncc, mean_mis, agree,
                        alpha, beta, gamma, delta,
                        T_mean, T_agree, use_ncc):
    S_lat = sigmoid(alpha * m_lat)
    if use_ncc:
        S_ncc = sigmoid(beta * m_ncc)
        S_match = S_lat * S_ncc
    else:
        S_match = S_lat

    S_mis = sigmoid(gamma * (T_mean - mean_mis))
    S_agr = sigmoid(delta * (agree - T_agree))
    S_spatial = S_mis * S_agr
    return (S_match * S_spatial).astype(np.float32)
def cap_selected_per_grain(idx_final, score, preselect_mask,
                           max_per_grain=10, min_per_grain=1):
    """
    idx_final: (N,) int dict indices (grain proxy)
    score:     (N,) float reliability score (higher is better)
    preselect_mask: (N,) bool mask after R-threshold etc.
    Returns:
      keep2: (N,) bool after per-grain cap
    """
    N = len(idx_final)
    keep2 = np.zeros(N, dtype=bool)

    # group indices that are already preselected
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(N):
        if preselect_mask[i] and np.isfinite(score[i]):
            groups[int(idx_final[i])].append(i)

    # cap each group
    for g, inds in groups.items():
        if len(inds) < int(min_per_grain):
            continue
        inds_sorted = sorted(inds, key=lambda k: float(score[k]), reverse=True)
        for k in inds_sorted[:int(max_per_grain)]:
            keep2[k] = True

    return keep2
def save_map_png(arr, out_path: Path, title: str, vmin=None, vmax=None, add_colorbar=True):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111)
    im = ax.imshow(arr, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    if add_colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing base model: {MODEL_PATH}")

    bundle = joblib.load(MODEL_PATH)

    # Base sim-only model (used ONLY to compute reliability + select samples)
    scaler_base = bundle.get("scaler", None)
    umap_base = bundle.get("umap", None)
    if scaler_base is None or umap_base is None:
        raise KeyError("Base bundle must contain keys: 'scaler' and 'umap' (sim-only trained model).")

    mask2d = bundle.get("mask2d", None)

    # Simulated dictionary
    X_sim = bundle["X_sim"].astype(np.float32)
    R_sim = bundle["rotations_sim"]
    q_sim = rotations_to_quat_array(R_sim)

    # Compute Z_sim_base (use stored if available)
    Z_sim_base = bundle.get("Z_sim", None)
    if Z_sim_base is None:
        Xs_sim_base = scaler_base.transform(X_sim)
        Z_sim_base = umap_base.transform(Xs_sim_base)

    # Load experimental signal
    s = kp.data.nickel_ebsd_large(allow_download=True)
    s.remove_static_background()
    s.remove_dynamic_background()

    ny, nx = s.axes_manager.navigation_shape[::-1]  # (ny, nx)
    sy, sx = s.axes_manager.signal_shape

    # ROI bounds clamp
    x0, x1 = ROI_XRANGE
    y0, y1 = ROI_YRANGE
    x0 = max(0, min(nx - 1, int(x0))); x1 = max(0, min(nx - 1, int(x1)))
    y0 = max(0, min(ny - 1, int(y0))); y1 = max(0, min(ny - 1, int(y1)))

    xs = list(range(x0, x1 + 1))
    ys = list(range(y0, y1 + 1))
    roi_w = len(xs)
    roi_h = len(ys)

    # Mask fallback
    if mask2d is None:
        mask2d = build_circular_mask((sy, sx), kind="circular", invert=False)

    # Collect ROI patterns -> X_roi
    X_roi_list = []
    coords = []
    for y in ys:
        for x in xs:
            pat = s.inav[x, y].data.astype(np.float32) / 255.0
            vec = pat[mask2d].reshape(-1) if mask2d is not None else pat.reshape(-1)
            X_roi_list.append(vec)
            coords.append((int(x), int(y)))

    X_roi = np.vstack(X_roi_list).astype(np.float32)
    X_roi = per_pattern_normalize(X_roi)

    # =========================
    # 1) Reliability via sim-only model
    # =========================
    Xs_roi_base = scaler_base.transform(X_roi)
    Z_roi_base = umap_base.transform(Xs_roi_base)

    nn_base = NearestNeighbors(n_neighbors=TOPK, algorithm="auto")
    nn_base.fit(Z_sim_base)
    dist_topk_base, idx_topk_base = nn_base.kneighbors(Z_roi_base, return_distance=True)

    m_lat = compute_latent_margin(dist_topk_base, eps=EPS)
    dist1_base = dist_topk_base[:, 0].astype(np.float32)          # (Nroi,)
    finite_d = dist1_base[np.isfinite(dist1_base)]
    T_dist = float(np.quantile(finite_d, DIST_Q)) if finite_d.size else float(np.nanmedian(dist1_base))

    S_dist = sigmoid(ETA * (T_dist - dist1_base)).astype(np.float32)  # (Nroi,)
    S_dist_map = S_dist.reshape(roi_h, roi_w)
    dist1_map = dist1_base.reshape(roi_h, roi_w)
    idx_latent1 = idx_topk_base[:, 0].copy()

    use_ncc = bool(USE_NCC_REFINE and TOPK > 1)
    m_ncc = np.zeros_like(m_lat, dtype=np.float32)
    idx_final_base = idx_latent1.copy()
    if use_ncc:
        idx_best_ncc, m_ncc, _ = compute_ncc_margin(X_roi, X_sim, idx_topk_base, eps=NCC_EPS)
        idx_final_base = idx_best_ncc

    # Spatial metrics in ROI
    idx_img = idx_final_base.reshape(roi_h, roi_w)
    agree_map = compute_agree_map(idx_img, k=AGREE_K)

    q_assigned = q_sim[idx_final_base].reshape(roi_h, roi_w, 4)
    mean_mis_map = compute_mean_mis_map(q_assigned, neighbor=MIS_NEIGHBOR)

    m_lat_map = m_lat.reshape(roi_h, roi_w)
    m_ncc_map = m_ncc.reshape(roi_h, roi_w)

    finite_mis = mean_mis_map[np.isfinite(mean_mis_map)]
    T_mean = float(np.quantile(finite_mis, TMEAN_QUANTILE)) if finite_mis.size else 2.0

    R_map = compute_reliability(
        m_lat=m_lat_map,
        m_ncc=m_ncc_map,
        mean_mis=mean_mis_map,
        agree=agree_map,
        alpha=ALPHA, beta=BETA, gamma=GAMMA, delta=DELTA,
        T_mean=T_mean, T_agree=T_AGREE, use_ncc=use_ncc
    )
    R_map = (R_map * S_dist_map).astype(np.float32)
    R_flat = R_map.reshape(-1)

    # Threshold by quantile
        # Threshold by quantile (preselect)
    thr = None
    if USE_RELIABILITY_FILTER:
        finite_R = R_flat[np.isfinite(R_flat)]
        if finite_R.size == 0:
            preselect = np.ones_like(R_flat, dtype=bool)
        else:
            thr = float(np.quantile(finite_R, R_QUANTILE))
            preselect = np.isfinite(R_flat) & (R_flat >= thr)
    else:
        preselect = np.ones_like(R_flat, dtype=bool)

    # ---- per-grain cap using dict_idx as grain proxy ----
    keep = cap_selected_per_grain(
        idx_final=idx_final_base,
        score=R_flat,
        preselect_mask=preselect,
        max_per_grain=MAX_PER_GRAIN,
        min_per_grain=MIN_PER_GRAIN,
    )

    print(f"[Cap] max_per_grain={MAX_PER_GRAIN}, min_per_grain={MIN_PER_GRAIN} "
          f"preselect={preselect.sum()}/{len(preselect)} -> keep={keep.sum()}/{len(keep)}")

    X_roi_good = X_roi[keep]
    coords_good = [c for k, c in zip(keep.tolist(), coords) if k]

    print(f"[ROI] x=[{x0},{x1}] y=[{y0},{y1}] -> Nroi={len(coords)}")
    print(f"[Reliability] use_ncc={use_ncc}  T_mean(q={TMEAN_QUANTILE})={T_mean:.4f}  T_agree={T_AGREE}")
    print(f"[Reliability] R_quantile={R_QUANTILE}  thr={thr}  keep={X_roi_good.shape[0]}/{X_roi.shape[0]}")

    # Save sampling list CSV
    sampling_csv = OUT_DIR / f"sampling_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.csv"
    df_s = pd.DataFrame({
        "x": [c[0] for c in coords],
        "y": [c[1] for c in coords],
        "dict_idx": idx_final_base.astype(np.int64),
        "R": R_flat.astype(np.float32),
        "m_lat": m_lat.astype(np.float32),
        "m_ncc": m_ncc.astype(np.float32),
        "agree": agree_map.reshape(-1).astype(np.float32),
        "mean_mis_deg": mean_mis_map.reshape(-1).astype(np.float32),
        "preselect": preselect.astype(bool),
        "selected": keep.astype(bool),
    })
    df_s.to_csv(sampling_csv, index=False)
    print(f"[Saved] {sampling_csv}")

    # Save reliability maps
    if SAVE_REL_MAPS:
        out_R = OUT_DIR / f"reliability_R_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.png"
        title_R = f"Reliability R (sim-only) {RUN_ID}\nROI x=[{x0},{x1}] y=[{y0},{y1}] thr(q{R_QUANTILE})={thr}"
        save_map_png(R_map, out_R, title_R, vmin=0, vmax=1)

        out_ag = OUT_DIR / f"reliability_agree_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.png"
        save_map_png(agree_map, out_ag, f"agree (k={AGREE_K}) {RUN_ID}", vmin=0, vmax=1)

        out_mm = OUT_DIR / f"reliability_mean_mis_deg_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.png"
        save_map_png(mean_mis_map, out_mm, f"mean misorientation to neighbors ({MIS_NEIGHBOR}-nb) {RUN_ID}")

        out_ml = OUT_DIR / f"reliability_m_lat_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.png"
        save_map_png(m_lat_map, out_ml, f"m_lat=(d2-d1)/d2 {RUN_ID}")

        if use_ncc:
            out_mn = OUT_DIR / f"reliability_m_ncc_{RUN_ID}_roi_{x0}-{x1}_{y0}-{y1}.png"
            save_map_png(m_ncc_map, out_mn, f"m_ncc=(c1-c2) {RUN_ID}")

        print("[Saved] reliability maps")

    # =========================
    # 2) Retrain UMAP on (sim + selected ROI experimental)
    # =========================
    X_all = np.vstack([X_sim, X_roi_good]).astype(np.float32)

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs_all = scaler.fit_transform(X_all)

    um_kwargs = dict(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
        transform_seed=RANDOM_STATE,
    )

    if SSUP:
        # --- build targets ---
        # sim labels: true rotations
        y_sim = rotations_to_target_y(R_sim, TARGET_REP)  # (Nsim, Dy)

        # selected exp pseudo-labels: from base indexing dict rotation
        q_sel = q_sim[idx_final_base[keep]]               # (Nsel,4) scalar-first
        R_sel = Rotation(q_sel)
        y_exp = rotations_to_target_y(R_sel, TARGET_REP)  # (Nsel, Dy)

        y_all = np.vstack([y_sim, y_exp]).astype(np.float32)

        um = umap.UMAP(
            **um_kwargs,
            target_metric=TARGET_METRIC,
            target_weight=TARGET_WEIGHT,
        )
        Z_all = um.fit_transform(Xs_all, y=y_all)
    else:
        um = umap.UMAP(**um_kwargs)
        Z_all = um.fit_transform(Xs_all)
    
    Z_sim = Z_all[:len(X_sim)]
    Z_exp_used = Z_all[len(X_sim):]

    # Optional PCA3 visualization: show sim + selected exp points
    pca3 = PCA(n_components=3, random_state=RANDOM_STATE)
    V_all = pca3.fit_transform(Z_all)
    V_sim = V_all[:len(X_sim)]
    V_exp = V_all[len(X_sim):]

    out_sc = OUT_DIR / f"scatter_selectedexp_{RUN_ID}_pca3_of_umap{UMAP_N_COMPONENTS}.png"
    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111, projection="3d")
    # ax2.scatter(V_sim[:, 0], V_sim[:, 1], V_sim[:, 2], s=1, alpha=0.15)
    # idx_sel = idx_final_base[keep].astype(np.int32)
    # ax2.scatter(V_exp[:, 0], V_exp[:, 1], V_exp[:, 2],
    #         s=12, c=idx_sel, cmap="tab20", alpha=0.9)
    # # ax2.scatter(V_exp[:, 0], V_exp[:, 1], V_exp[:, 2], s=10, alpha=0.9)
    from orix import plot
    from orix.vector import Vector3d

    def direction_to_vector(direction: str):
        d = str(direction).lower()
        if d == "x": return Vector3d.xvector()
        if d == "y": return Vector3d.yvector()
        if d == "z": return Vector3d.zvector()
        raise ValueError("direction must be x/y/z")

    pg = bundle.get("point_group", None)
    if pg is None:
        raise KeyError("Base model bundle missing 'point_group' needed for IPF coloring.")

    # selected ROI rotations from base indexing
    q_sel = q_sim[idx_final_base[keep]]                 # (Nsel,4)
    R_sel = Rotation(q_sel)

    # choose IPF direction (use x as default; you can parametrize)
    ckey = plot.IPFColorKeyTSL(pg, direction=direction_to_vector(SCATTER_IPF_DIR))
    rgb_sel = ckey.orientation2color(R_sel)             # (Nsel,3) in [0,1]

    ax2.scatter(V_sim[:, 0], V_sim[:, 1], V_sim[:, 2], s=1, alpha=0.12)              # sim cloud
    ax2.scatter(V_exp[:, 0], V_exp[:, 1], V_exp[:, 2], s=16, c=rgb_sel, alpha=0.95)  # selected exp colored by IPF
    ax2.set_title(f"Retrain set — PCA3 of UMAP({UMAP_N_COMPONENTS}) ({RUN_ID})\nselected exp: {X_roi_good.shape[0]}")
    ax2.set_xlabel("PCA1"); ax2.set_ylabel("PCA2"); ax2.set_zlabel("PCA3")
    fig2.tight_layout()
    fig2.savefig(out_sc, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Saved] {out_sc}")

    # =========================
    # 3) Save retrained model bundle (with sampling metadata)
    # =========================
    model_retrain_path = OUT_ROOT / "models" / f"umap_retrained_{RUN_ID}.joblib"

    bundle_retrain = {
        "scaler": scaler,
        "umap": um,
        "pca3": pca3,

        # dictionary
        "X_sim": X_sim,                    # keep for downstream analysis if you want
        "Z_sim": Z_sim,
        "rotations_sim": R_sim,
        "point_group": bundle.get("point_group", None),
        "mask2d": mask2d,

        # training exp subset info
        "roi_xrange": (x0, x1),
        "roi_yrange": (y0, y1),
        "coords_used": coords_good,        # list of (x,y) selected
        "n_exp_candidates": int(X_roi.shape[0]),
        "n_exp_selected": int(X_roi_good.shape[0]),

        # reliability stats used for selection
        "reliability_params": {
            "use_filter": USE_RELIABILITY_FILTER,
            "r_quantile": R_QUANTILE,
            "r_threshold": thr,
            "t_agree": T_AGREE,
            "agree_kernel": AGREE_K,
            "mis_neighbor": MIS_NEIGHBOR,
            "tmean_quantile": TMEAN_QUANTILE,
            "T_mean_value": T_mean,
            "alpha": ALPHA,
            "beta": BETA,
            "gamma": GAMMA,
            "delta": DELTA,
            "use_ncc": use_ncc,
            "topk": TOPK,
            "dist_quantile": DIST_Q,
            "T_dist_value": T_dist,
            "eta": ETA,
        },

        # umap params
        "umap_params": dict(
            n_components=UMAP_N_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
            semi_supervised=SSUP,
            target_weight=TARGET_WEIGHT,
            target_metric=TARGET_METRIC,
            target_rep=TARGET_REP,
        ),
    }

    joblib.dump(bundle_retrain, model_retrain_path)
    print(f"[Saved retrained model] {model_retrain_path}")
    print("Done.")


if __name__ == "__main__":
    main()
