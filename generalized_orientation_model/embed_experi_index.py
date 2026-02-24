from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import kikuchipy as kp
from orix import plot
from orix.vector import Vector3d
from orix.quaternion import Rotation

from sklearn.neighbors import NearestNeighbors
from config_loader import load_config


# =========================
# Config
# =========================
CFG = load_config()
PATH_CFG = CFG.get("paths", {})
FILE_CFG = CFG.get("files", {})
SCRIPT_CFG = CFG.get("embed_experi_index", {})

OUT_ROOT = Path(PATH_CFG.get("out_root", "simulated_sampling_nickel_t3"))
DEFAULT_MODEL_PATH = OUT_ROOT / "models" / FILE_CFG.get("model_bundle", "umap_ni_sim_ipf.joblib")

OUT_DIR = OUT_ROOT / "experimental_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# DI csv from di_processing.py (must exist)
DI_CSV_IN = OUT_DIR / FILE_CFG.get("di_csv", "di_results.csv")
DI_CSV_OUT = OUT_DIR / FILE_CFG.get("di_with_umap_csv", "di_results_with_umap.csv")

RUN_ID = SCRIPT_CFG.get("run_id", "umap_simonly_run1")

TOPK = int(SCRIPT_CFG.get("topk", 10))
USE_NCC_REFINE = bool(SCRIPT_CFG.get("use_ncc_refine", False))
NCC_EPS = float(SCRIPT_CFG.get("ncc_eps", 1e-8))

DIST_REJECT_QUANTILE = SCRIPT_CFG.get("dist_reject_quantile", 0.98)
DIST_REJECT_ABS = SCRIPT_CFG.get("dist_reject_abs", None)

SAVE_IPF = bool(SCRIPT_CFG.get("save_ipf", True))
IPF_DIRECTIONS = [str(d).lower() for d in SCRIPT_CFG.get("ipf_directions", ["x"])]
SAVE_DIST = bool(SCRIPT_CFG.get("save_dist", True))
SAVE_SPATIAL_DEVIATION = bool(SCRIPT_CFG.get("save_spatial_deviation", True))

# Optional: override model (e.g., retrained)
MODEL_OVERRIDE = SCRIPT_CFG.get("model_override", None)
if MODEL_OVERRIDE:
    MODEL_PATH = (OUT_ROOT / MODEL_OVERRIDE) if not Path(MODEL_OVERRIDE).is_absolute() else Path(MODEL_OVERRIDE)
else:
    MODEL_PATH = DEFAULT_MODEL_PATH

# Reliability config
REL_CFG = SCRIPT_CFG.get("reliability", {})
REL_ENABLED = bool(REL_CFG.get("enabled", True))
REL_SAVE_MAPS = bool(REL_CFG.get("save_maps", True))

REL_T_AGREE = float(REL_CFG.get("t_agree", 0.7))
REL_AGREE_K = int(REL_CFG.get("agree_kernel", 3))
REL_MIS_NEIGHBOR = str(REL_CFG.get("mis_neighbor", "8"))
REL_TMEAN_Q = float(REL_CFG.get("tmean_quantile", 0.5))

REL_ALPHA = float(REL_CFG.get("alpha", 8.0))
REL_BETA  = float(REL_CFG.get("beta", 8.0))
REL_GAMMA = float(REL_CFG.get("gamma", 0.6))
REL_DELTA = float(REL_CFG.get("delta", 10.0))

REL_R_Q = float(REL_CFG.get("r_quantile", 0.75))
REL_EPS = float(REL_CFG.get("eps", 1e-8))
REL_DIST_Q = float(REL_CFG.get("dist_quantile", 0.7))
REL_ETA = float(REL_CFG.get("eta", 8.0))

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

def rotations_to_quat_array(R):
    if hasattr(R, "as_quaternion"):
        q = R.as_quaternion()
    elif hasattr(R, "quaternion"):
        q = R.quaternion
    else:
        q = R.data
    return np.asarray(q, dtype=np.float32).reshape(-1, 4)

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

def quat_angle_deg(q_rel):
    w = np.clip(np.abs(q_rel[..., 0]), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(w))

def misorientation_deg_quat(q1, q2):
    # NO symmetry reduction
    q_rel = quat_mul(quat_inv(q1), q2)
    return quat_angle_deg(q_rel).astype(np.float32)

def build_circular_mask(det_shape, kind="circular", invert=False):
    m = kp.filters.Window(kind, det_shape).astype(bool)
    return (~m) if invert else m

def direction_to_vector(direction: str):
    d = str(direction).lower()
    if d == "x":
        return Vector3d.xvector()
    if d == "y":
        return Vector3d.yvector()
    if d == "z":
        return Vector3d.zvector()
    raise ValueError(f"Unsupported IPF direction: {direction}. Use x/y/z.")

def compute_spatial_neighbor_metrics(q_assigned, Z_exp, reject_mask, ny, nx):
    """
    8-neighborhood metrics on physical grid:
    - orientation misorientation stats vs physical neighbors
    - UMAP latent distance stats vs physical neighbors
    """
    n = ny * nx
    mean_mis = np.full(n, np.nan, dtype=np.float32)
    max_mis = np.full(n, np.nan, dtype=np.float32)
    min_mis = np.full(n, np.nan, dtype=np.float32)
    mean_ud = np.full(n, np.nan, dtype=np.float32)
    max_ud = np.full(n, np.nan, dtype=np.float32)
    min_ud = np.full(n, np.nan, dtype=np.float32)

    neigh_offsets = [
        (-1, -1), (0, -1), (1, -1),
        (-1,  0),          (1,  0),
        (-1,  1), (0,  1), (1,  1),
    ]

    for y in range(ny):
        for x in range(nx):
            center = y * nx + x
            if reject_mask[center]:
                continue

            neighbors = []
            for dx, dy in neigh_offsets:
                xx = x + dx
                yy = y + dy
                if 0 <= xx < nx and 0 <= yy < ny:
                    nb = yy * nx + xx
                    if not reject_mask[nb]:
                        neighbors.append(nb)

            if not neighbors:
                continue

            q_center = np.repeat(q_assigned[center:center+1], len(neighbors), axis=0)
            q_nb = q_assigned[np.asarray(neighbors, dtype=np.int32)]
            mis = misorientation_deg_quat(q_center, q_nb)

            dz = Z_exp[np.asarray(neighbors, dtype=np.int32)] - Z_exp[center]
            ud = np.linalg.norm(dz, axis=1).astype(np.float32)

            mean_mis[center] = float(np.mean(mis))
            max_mis[center] = float(np.max(mis))
            min_mis[center] = float(np.min(mis))

            mean_ud[center] = float(np.mean(ud))
            max_ud[center] = float(np.max(ud))
            min_ud[center] = float(np.min(ud))

    return mean_mis, max_mis, min_mis, mean_ud, max_ud, min_ud

# -------- Reliability helpers --------
def sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))

def compute_latent_margin(dist_topk, eps=1e-8):
    if dist_topk.shape[1] < 2:
        return np.zeros((dist_topk.shape[0],), dtype=np.float32)
    d1 = dist_topk[:, 0]
    d2 = dist_topk[:, 1]
    return ((d2 - d1) / (d2 + eps)).astype(np.float32)

def compute_ncc_margin_full(X_exp, X_sim, idx_topk, reject_mask, eps=1e-8):
    """
    Compute NCC best index + m_ncc = c1-c2 for each exp point.
    Returns:
      best_idx (N,), m_ncc (N,), c1 (N,)
    """
    N, K = idx_topk.shape
    best_idx = idx_topk[:, 0].copy().astype(np.int64)
    m_ncc = np.zeros((N,), dtype=np.float32)
    c1s = np.zeros((N,), dtype=np.float32)

    if K < 2:
        return best_idx, m_ncc, c1s

    for i in range(N):
        if reject_mask[i]:
            continue
        cands = idx_topk[i]
        sims = cosine_sim_matrix(X_exp[i], X_sim[cands], eps=eps)
        order = np.argsort(-sims)
        c1 = float(sims[order[0]])
        c2 = float(sims[order[1]])
        best_idx[i] = int(cands[int(order[0])])
        c1s[i] = c1
        m_ncc[i] = (c1 - c2)
    return best_idx, m_ncc, c1s

def compute_agree_map_from_idx(idx_img, k=3):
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

def save_map_png(arr, out_path: Path, title: str, vmin=None, vmax=None, add_colorbar=True):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    im = ax.imshow(arr, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
    if add_colorbar:
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =========================
# Main
# =========================
def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}")
    if not DI_CSV_IN.exists():
        raise FileNotFoundError(f"Missing DI CSV: {DI_CSV_IN} (run di_processing.py first)")

    bundle = joblib.load(MODEL_PATH)
    scaler = bundle["scaler"]
    um = bundle["umap"]

    X_sim = bundle.get("X_sim", None)
    if X_sim is None:
        raise KeyError("Model bundle must contain X_sim for NCC refine / reliability.")
    X_sim = X_sim.astype(np.float32)

    # If Z_sim not present, compute from model + X_sim
    Z_sim = bundle.get("Z_sim", None)
    if Z_sim is None:
        Z_sim = um.transform(scaler.transform(X_sim))
    Z_sim = Z_sim.astype(np.float32)

    R_sim = bundle["rotations_sim"]
    pg = bundle["point_group"]
    q_sim = rotations_to_quat_array(R_sim)

    mask2d = bundle.get("mask2d", None)

    # ---- load experimental dataset ----
    s = kp.data.nickel_ebsd_large(allow_download=True)
    s.remove_static_background()
    s.remove_dynamic_background()

    ny, nx = s.data.shape[:2]
    sy, sx = s.data.shape[2:]

    if mask2d is None:
        mask2d = build_circular_mask((sy, sx), kind="circular", invert=False)

    # Extract experimental X_exp in the SAME feature format as X_sim
    data = s.data.astype(np.float32) / 255.0
    if mask2d is not None:
        data_roi = data[..., mask2d]  # (ny,nx,Droi)
    else:
        data_roi = data.reshape(ny, nx, -1)

    X_exp = data_roi.reshape(-1, data_roi.shape[-1]).astype(np.float32)
    X_exp = per_pattern_normalize(X_exp)

    # Transform to latent
    Xs = scaler.transform(X_exp)
    Z_exp = um.transform(Xs).astype(np.float32)

    # ---- latent topK ----
    nn = NearestNeighbors(n_neighbors=TOPK, algorithm="auto")
    nn.fit(Z_sim)
    dist_topk, idx_topk = nn.kneighbors(Z_exp, return_distance=True)

    dist1 = dist_topk[:, 0].copy()
    idx_latent1 = idx_topk[:, 0].copy()

    # ---- reject mask by dist ----
    reject_mask = np.zeros_like(dist1, dtype=bool)
    if DIST_REJECT_ABS is not None:
        reject_mask |= (dist1 > float(DIST_REJECT_ABS))
    if DIST_REJECT_QUANTILE is not None:
        thr_d = np.quantile(dist1, float(DIST_REJECT_QUANTILE))
        reject_mask |= (dist1 > thr_d)

    print(f"[Index] model={MODEL_PATH.name} TOPK={TOPK}, rejected={reject_mask.mean()*100:.2f}% "
          f"(dist1 min/median/max={dist1.min():.4f}/{np.median(dist1):.4f}/{dist1.max():.4f})")

    # ---- NCC refine within topK ----
    idx_final = idx_latent1.copy()
    m_ncc = np.zeros_like(dist1, dtype=np.float32)
    if USE_NCC_REFINE and TOPK > 1:
        idx_best_ncc, m_ncc, _ = compute_ncc_margin_full(
            X_exp=X_exp,
            X_sim=X_sim,
            idx_topk=idx_topk,
            reject_mask=reject_mask,
            eps=NCC_EPS,
        )
        idx_final = idx_best_ncc

    # ---- assign rotations ----
    good = ~reject_mask
    q_assigned = np.zeros((Z_exp.shape[0], 4), dtype=np.float32)
    q_assigned[:] = np.array([1, 0, 0, 0], dtype=np.float32)
    q_assigned[good] = q_sim[idx_final[good]]

    R_assigned = Rotation(q_assigned)
    euler_umap = np.asarray(R_assigned.to_euler(degrees=True))
    if euler_umap.ndim == 3:
        euler_umap = euler_umap[:, 0, :]

    # ---- Spatial deviation metrics (also used for reliability mean_mis) ----
    mean_mis = max_mis = min_mis = mean_ud = max_ud = min_ud = None
    if SAVE_SPATIAL_DEVIATION or REL_ENABLED:
        mean_mis, max_mis, min_mis, mean_ud, max_ud, min_ud = compute_spatial_neighbor_metrics(
            q_assigned=q_assigned,
            Z_exp=Z_exp,
            reject_mask=reject_mask,
            ny=ny,
            nx=nx,
        )

    # =========================
    # Reliability R (optional)
    # =========================
    R_map = None
    agree_map = None
    m_lat = None
    m_lat_map = None
    m_ncc_map = None
    T_mean = None
    thr_R = None

    if REL_ENABLED:
        # match: latent margin + optional ncc margin
        m_lat = compute_latent_margin(dist_topk, eps=REL_EPS)  # (Nexp,)
        m_lat_map = m_lat.reshape(ny, nx)

        if USE_NCC_REFINE and TOPK > 1:
            m_ncc_map = m_ncc.reshape(ny, nx)
        else:
            m_ncc_map = np.zeros((ny, nx), dtype=np.float32)

        # spatial: agree + mean_mis
        idx_img = idx_final.reshape(ny, nx)
        agree_map = compute_agree_map_from_idx(idx_img, k=REL_AGREE_K)
        mean_mis_map = mean_mis.reshape(ny, nx)

        finite_mis = mean_mis_map[np.isfinite(mean_mis_map)]
        T_mean = float(np.quantile(finite_mis, REL_TMEAN_Q)) if finite_mis.size else 2.0

        # S_match
        S_lat = sigmoid(REL_ALPHA * m_lat_map)
        dist1_map = dist1.reshape(ny, nx).astype(np.float32)
        finite_d = dist1_map[np.isfinite(dist1_map)]
        T_dist = float(np.quantile(finite_d, REL_DIST_Q)) if finite_d.size else float(np.nanmedian(dist1_map))

        S_dist = sigmoid(REL_ETA * (T_dist - dist1_map)).astype(np.float32)
        if USE_NCC_REFINE and TOPK > 1:
            S_ncc = sigmoid(REL_BETA * m_ncc_map)
            S_match = S_lat * S_ncc * S_dist
        else:
            S_match = S_lat * S_dist

        # S_spatial
        S_mis = sigmoid(REL_GAMMA * (T_mean - mean_mis_map))
        S_agr = sigmoid(REL_DELTA * (agree_map - REL_T_AGREE))
        S_spatial = S_mis * S_agr

        R_map = (S_match * S_spatial).astype(np.float32)
        R_flat = R_map.reshape(-1)

        finite_R = R_flat[np.isfinite(R_flat)]
        if finite_R.size:
            thr_R = float(np.quantile(finite_R, REL_R_Q))

        print(f"[Reliability] enabled. T_mean(q={REL_TMEAN_Q})={T_mean:.4f}, "
              f"thr_R(q={REL_R_Q})={thr_R}, use_ncc={bool(USE_NCC_REFINE and TOPK>1)}")

        # save maps
        if REL_SAVE_MAPS:
            out_R = OUT_DIR / f"reliability_R_{RUN_ID}.png"
            save_map_png(R_map, out_R, f"Reliability R ({RUN_ID})\nmodel={MODEL_PATH.name} thr@q{REL_R_Q}={thr_R}",
                         vmin=0, vmax=1)
            out_ag = OUT_DIR / f"reliability_agree_{RUN_ID}.png"
            save_map_png(agree_map, out_ag, f"agree (k={REL_AGREE_K}) ({RUN_ID})", vmin=0, vmax=1)
            out_mm = OUT_DIR / f"reliability_mean_mis_deg_{RUN_ID}.png"
            save_map_png(mean_mis_map, out_mm, f"mean misorientation to neighbors ({REL_MIS_NEIGHBOR}-nb) ({RUN_ID})")
            out_ml = OUT_DIR / f"reliability_m_lat_{RUN_ID}.png"
            save_map_png(m_lat_map, out_ml, f"m_lat=(d2-d1)/d2 ({RUN_ID})")
            if USE_NCC_REFINE and TOPK > 1:
                out_mn = OUT_DIR / f"reliability_m_ncc_{RUN_ID}.png"
                save_map_png(m_ncc_map, out_mn, f"m_ncc=(c1-c2) ({RUN_ID})")
            print("[Saved] reliability maps")

    # =========================
    # Write to DI CSV
    # =========================
    df = pd.read_csv(DI_CSV_IN)
    need = {"x", "y", "di_phi1", "di_Phi", "di_phi2"}
    if not need.issubset(df.columns):
        raise ValueError(f"DI csv must contain columns: {need}")

    # DI rotations
    R_di = Rotation.from_euler(df[["di_phi1", "di_Phi", "di_phi2"]].to_numpy(np.float32), degrees=True)
    q_di = rotations_to_quat_array(R_di)

    # new columns for THIS run
    col_phi1 = f"{RUN_ID}_phi1"
    col_Phi  = f"{RUN_ID}_Phi"
    col_phi2 = f"{RUN_ID}_phi2"
    col_idx  = f"{RUN_ID}_dict_idx"
    col_mis  = f"{RUN_ID}_mis_umap_vs_di_deg"

    # reliability columns
    col_R    = f"{RUN_ID}_R"
    col_mlat = f"{RUN_ID}_m_lat"
    col_mncc = f"{RUN_ID}_m_ncc"
    col_ag   = f"{RUN_ID}_agree"
    col_mmis = f"{RUN_ID}_mean_mis_deg"

    base_cols = [col_phi1, col_Phi, col_phi2, col_idx, col_mis]
    rel_cols = [col_R, col_mlat, col_mncc, col_ag, col_mmis]

    for c in base_cols + (rel_cols if REL_ENABLED else []):
        if c not in df.columns:
            df[c] = np.nan

    # Fill by (x,y) -> flat = y*nx + x
    for ridx in range(len(df)):
        x = int(df.loc[ridx, "x"])
        y = int(df.loc[ridx, "y"])
        if not (0 <= x < nx and 0 <= y < ny):
            continue
        flat = y * nx + x

        df.loc[ridx, col_phi1] = float(euler_umap[flat, 0])
        df.loc[ridx, col_Phi]  = float(euler_umap[flat, 1])
        df.loc[ridx, col_phi2] = float(euler_umap[flat, 2])
        df.loc[ridx, col_idx]  = int(idx_final[flat])

        mis = float(misorientation_deg_quat(q_di[ridx:ridx+1], q_assigned[flat:flat+1])[0])
        df.loc[ridx, col_mis] = mis

        if REL_ENABLED and R_map is not None:
            df.loc[ridx, col_R]    = float(R_map.reshape(-1)[flat])
            df.loc[ridx, col_mlat] = float(m_lat[flat]) if m_lat is not None else np.nan
            df.loc[ridx, col_mncc] = float(m_ncc[flat]) if (USE_NCC_REFINE and TOPK > 1) else 0.0
            df.loc[ridx, col_ag]   = float(agree_map.reshape(-1)[flat]) if agree_map is not None else np.nan
            df.loc[ridx, col_mmis] = float(mean_mis[flat]) if mean_mis is not None else np.nan

    df.to_csv(DI_CSV_OUT, index=False)
    print(f"[Saved] {DI_CSV_OUT}")

    # =========================
    # Save IPF maps
    # =========================
    if SAVE_IPF:
        valid_dirs = [d for d in IPF_DIRECTIONS if d in {"x", "y", "z"}]
        if not valid_dirs:
            valid_dirs = ["x"]
        for d in valid_dirs:
            ckey = plot.IPFColorKeyTSL(pg, direction=direction_to_vector(d))
            rgb = ckey.orientation2color(R_assigned)
            rgb[reject_mask] = 0.0
            rgb_img = rgb.reshape(ny, nx, 3)

            out_ipf = OUT_DIR / f"ipf_{d}_{RUN_ID}.png"
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111)
            ax.imshow(rgb_img)
            ax.set_title(f"IPF-{d.upper()} — UMAP indexing ({RUN_ID})\nmodel={MODEL_PATH.name} TOPK={TOPK} NCC={USE_NCC_REFINE}")
            ax.axis("off")
            fig.tight_layout()
            fig.savefig(out_ipf, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"[Saved] {out_ipf}")

    # =========================
    # Save latent distance map
    # =========================
    if SAVE_DIST:
        dist_img = dist1.reshape(ny, nx)
        out_dist = OUT_DIR / f"dist1_{RUN_ID}.png"
        save_map_png(dist_img, out_dist, f"UMAP latent dist to nearest simulated point ({RUN_ID})\nmodel={MODEL_PATH.name}")
        print(f"[Saved] {out_dist}")

    # =========================
    # Spatial deviation outputs
    # =========================
    if SAVE_SPATIAL_DEVIATION:
        # CSV
        rows = []
        for y in range(ny):
            for x in range(nx):
                flat = y * nx + x
                rows.append(dict(
                    run_id=RUN_ID,
                    x=int(x),
                    y=int(y),
                    mean_misorientation=float(mean_mis[flat]) if np.isfinite(mean_mis[flat]) else np.nan,
                    max_misorientation=float(max_mis[flat]) if np.isfinite(max_mis[flat]) else np.nan,
                    min_misorientation=float(min_mis[flat]) if np.isfinite(min_mis[flat]) else np.nan,
                    mean_umap_neighbor_distance=float(mean_ud[flat]) if np.isfinite(mean_ud[flat]) else np.nan,
                    max_umap_neighbor_distance=float(max_ud[flat]) if np.isfinite(max_ud[flat]) else np.nan,
                    min_umap_neighbor_distance=float(min_ud[flat]) if np.isfinite(min_ud[flat]) else np.nan,
                ))
        out_spatial_csv = OUT_DIR / f"spatial_deviation_{RUN_ID}.csv"
        pd.DataFrame(rows).to_csv(out_spatial_csv, index=False)
        print(f"[Saved] {out_spatial_csv}")

        # maps
        mean_mis_img = mean_mis.reshape(ny, nx)
        out_spatial_mis_map = OUT_DIR / f"spatial_misorientation_map_{RUN_ID}.png"
        save_map_png(mean_mis_img, out_spatial_mis_map, f"Spatial mean misorientation (8-neighbors) ({RUN_ID})")
        print(f"[Saved] {out_spatial_mis_map}")

        mean_ud_img = mean_ud.reshape(ny, nx)
        out_spatial_dist_map = OUT_DIR / f"spatial_umap_neighbor_distance_map_{RUN_ID}.png"
        save_map_png(mean_ud_img, out_spatial_dist_map, f"Spatial mean UMAP-neighbor distance (8-neighbors) ({RUN_ID})")
        print(f"[Saved] {out_spatial_dist_map}")

    print("Done.")


if __name__ == "__main__":
    main()