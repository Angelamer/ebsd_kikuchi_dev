import re
import os
from pathlib import Path

import numpy as np
from PIL import Image

import kikuchipy as kp
from orix import sampling, plot
from orix.vector import Vector3d

import umap
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
import joblib
from sklearn.decomposition import PCA
from config_loader import load_config

# =========================
# Config
# =========================
CFG = load_config()
PATH_CFG = CFG.get("paths", {})
FILE_CFG = CFG.get("files", {})
SHARED_CFG = CFG.get("shared", {})
SCRIPT_CFG = CFG.get("sampling_train_umap_ipf", {})

OUT_ROOT = Path(PATH_CFG.get("out_root", "simulated_sampling_nickel_t3"))
PNG_DIR = OUT_ROOT / "patterns_png"
PNG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = OUT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR = OUT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

Ex_fig_dir = OUT_ROOT / "experimental_png"
Ex_fig_dir.mkdir(parents=True, exist_ok=True)

SAMPLING_METHOD = SHARED_CFG.get("sampling", {}).get("method", "cubochoric")
SAMPLING_RESOLUTION = SHARED_CFG.get("sampling", {}).get("resolution", 3)

# detector geometry (use same as tutorial-like geometry)
ENERGY = SHARED_CFG.get("geometry", {}).get("energy", 20)
SAMPLE_TILT = SHARED_CFG.get("geometry", {}).get("sample_tilt", 70)
PC = SHARED_CFG.get("geometry", {}).get("pc", [0.4198, 0.2136, 0.5015])

# UMAP config
UMAP_N_COMPONENTS = SCRIPT_CFG.get("umap", {}).get("n_components", 24)
UMAP_N_NEIGHBORS = SCRIPT_CFG.get("umap", {}).get("n_neighbors", 30)
UMAP_MIN_DIST = SCRIPT_CFG.get("umap", {}).get("min_dist", 0.05)
UMAP_METRIC = SCRIPT_CFG.get("umap", {}).get("metric", "cosine")
RANDOM_STATE = SCRIPT_CFG.get("umap", {}).get("random_state", 0)

# ROI mask (circular)
USE_CIRCULAR_MASK = SHARED_CFG.get("mask", {}).get("use_circular_mask", True)
MASK_KIND = SHARED_CFG.get("mask", {}).get("kind", "circular")
MASK_INVERT = SHARED_CFG.get("mask", {}).get("invert", False)

# image preprocessing for ML
IMG_MODE = SCRIPT_CFG.get("image", {}).get("mode", "L")
PER_IMAGE_NORM = SCRIPT_CFG.get("image", {}).get("per_image_norm", True)
_resize_cfg = SCRIPT_CFG.get("image", {}).get("resize_to", None)
RESIZE_TO = tuple(_resize_cfg) if _resize_cfg is not None else None
EXPORT_EXPERIMENTAL_PNG = SCRIPT_CFG.get("export_experimental_png", True)
IPF_COLORKEY_DIRECTIONS = [str(d).lower() for d in SCRIPT_CFG.get("ipf_directions", ["x", "y", "z"])]
MODEL_BUNDLE_NAME = FILE_CFG.get("model_bundle", "umap_ni_sim_ipf.joblib")
MODEL_BUNDLE_ID = Path(MODEL_BUNDLE_NAME).stem

# filename format: Ni_phi1_012p3_Phi_045p6_phi2_078p9.png
FNAME_RE = re.compile(
    r"^(?P<phase>[A-Za-z0-9]+)_phi1_(?P<phi1>\d+p\d+)_Phi_(?P<Phi>\d+p\d+)_phi2_(?P<phi2>\d+p\d+)\.png$"
)


# =========================
# Helpers
# =========================
def float_to_token(x: float, ndp=1) -> str:
    # e.g., 12.3 -> "012p3" (fixed width helps sorting)
    fmt = f"{{:0{3 + 1 + ndp}.{ndp}f}}"  # e.g. 000.0
    s = fmt.format(float(x))
    return s.replace(".", "p")

def token_to_float(tok: str) -> float:
    return float(tok.replace("p", "."))

def rotations_to_euler_deg(rotations):
    # rotations: orix Rotation array-like
    # return (N,3) degrees as float
    e = rotations.to_euler(degrees=True)
    # e is shape (N, 1, 3) or (N,3) depending on version; normalize:
    e = np.asarray(e)
    if e.ndim == 3:
        e = e[:, 0, :]
    return e

def save_pattern_png(arr: np.ndarray, fp: Path):
    # arr is float32 pattern; normalize to [0,255]
    a = arr.astype(np.float32)
    a = a - a.min()
    if a.max() > 1e-12:
        a = a / a.max()
    img = Image.fromarray((a * 255).astype(np.uint8), mode="L")
    img.save(fp)

def load_image_as_vector(fp: Path, mask2d=None):
    img = Image.open(fp).convert(IMG_MODE)
    if RESIZE_TO is not None:
        img = img.resize(RESIZE_TO)

    arr = np.asarray(img, dtype=np.float32) / 255.0  # (sy, sx)

    if mask2d is not None:
        vec = arr[mask2d].reshape(-1)   # ✅ only keep masked pixels
    else:
        vec = arr.reshape(-1)

    if PER_IMAGE_NORM:
        vec = vec - vec.mean()
        std = vec.std()
        if std > 1e-8:
            vec = vec / std
    return vec

def parse_euler_from_filename(fp: Path):
    m = FNAME_RE.match(fp.name)
    if not m:
        raise ValueError(f"Filename does not match expected format: {fp.name}")
    phase = m.group("phase")
    phi1 = token_to_float(m.group("phi1"))
    Phi = token_to_float(m.group("Phi"))
    phi2 = token_to_float(m.group("phi2"))
    return phase, (phi1, Phi, phi2)

def build_circular_mask(det_shape):
    """
    Return a boolean mask of shape det_shape (sy, sx):
    True = pixels to keep (used)
    False = pixels to drop (set to 0)
    """
    # kp.filters.Window expects shape in (sy, sx) order for EBSD patterns
    m = kp.filters.Window(MASK_KIND, det_shape).astype(bool)
    if MASK_INVERT:
        m = ~m
    return m

def apply_mask_to_pattern(arr2d: np.ndarray, mask2d: np.ndarray) -> np.ndarray:
    out = arr2d.copy()
    out[~mask2d] = 0.0
    return out

def direction_to_vector(direction: str):
    d = str(direction).lower()
    if d == "x":
        return Vector3d.xvector()
    if d == "y":
        return Vector3d.yvector()
    if d == "z":
        return Vector3d.zvector()
    raise ValueError(f"Unsupported IPF direction: {direction}. Use x/y/z.")

def export_experimental_patterns_png(out_dir: Path, overwrite=False):
    """
    Export ALL experimental EBSPs from kp.data.nickel_ebsd_large as PNG.
    Filename: y_x.png (y=row index, x=col index in navigation space).
    """

    s = kp.data.nickel_ebsd_large(allow_download=True)
    s.remove_static_background()
    s.remove_dynamic_background()

    # navigation_shape can be (ny, nx) but data order may differ; safest is iterate by axes_manager indices
    ny, nx = s.axes_manager.navigation_shape[::-1]  # (ny, nx) in kikuchipy convention

    # Determine pattern shape
    sy, sx = s.axes_manager.signal_shape
    mask = build_circular_mask((sy, sx)) if USE_CIRCULAR_MASK else None

    n_saved = 0
    for y in range(ny):
        for x in range(nx):
            fp = out_dir / f"{y}_{x}.png"
            if fp.exists() and (not overwrite):
                continue

            pat = s.inav[x, y].data.astype(np.float32)
            if mask is not None:
                pat = apply_mask_to_pattern(pat, mask)

            save_pattern_png(pat, fp)
            n_saved += 1

    print(f"[Export] Saved {n_saved} experimental patterns to: {out_dir.resolve()}")
# =========================
# 1) Generate simulated patterns + save as PNG
# =========================
def generate_and_save_simulated_patterns():
    # Use an experimental dataset only to borrow a realistic detector shape
    s = kp.data.nickel_ebsd_large(allow_download=True)
    det = kp.detectors.EBSDDetector(
        shape=s.axes_manager.signal_shape[::-1],
        pc=PC,
        sample_tilt=SAMPLE_TILT,
    )
    # Build circular mask based on detector shape (sy, sx)
    sig_shape = s.axes_manager.signal_shape  # (sy, sx)
    mask = build_circular_mask(sig_shape) if USE_CIRCULAR_MASK else None
    mp = kp.data.nickel_ebsd_master_pattern_small(projection="lambert", energy=ENERGY)
    ni = mp.phase

    # Sample orientations in fundamental zone
    R = sampling.get_sample_fundamental(
        method=SAMPLING_METHOD,
        resolution=SAMPLING_RESOLUTION,
        point_group=ni.point_group,
    )

    sim = mp.get_patterns(
        rotations=R,
        detector=det,
        energy=ENERGY,
        dtype_out=np.float32,
        compute=True,
    )

    # Save patterns + Euler in filename
    eulers = rotations_to_euler_deg(sim.xmap.rotations)
    phase_name = ni.name if getattr(ni, "name", None) else "Ni"
    print(f"[Sim] phase={phase_name}, N={len(sim)} patterns")

    for i in range(len(sim)):
        phi1, Phi, phi2 = eulers[i]
        fname = (
            f"{phase_name}"
            f"_phi1_{float_to_token(phi1, ndp=1)}"
            f"_Phi_{float_to_token(Phi, ndp=1)}"
            f"_phi2_{float_to_token(phi2, ndp=1)}.png"
        )
        pat = sim.inav[i].data
        if mask is not None:
            pat = apply_mask_to_pattern(pat, mask)
        save_pattern_png(pat, PNG_DIR / fname)

    return ni, sim.xmap.rotations  # return phase + rotations (ground truth)


# =========================
# 1b) Interactive Plotly scatter visualization
# =========================
def plotly_interactive_scatter(Y, eulers_deg, colors, title="UMAP 3D — IPF colored", save_html=None):
    """
    Create interactive 3D scatter plot with Plotly, colored by IPF.
    Y: (N, 3) UMAP embeddings
    eulers_deg: (N, 3) Euler angles in degrees
    colors: (N, 3) RGB colors in [0, 1]
    """
    # Convert RGB [0,1] to hex for Plotly
    hex_colors = [
        f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})"
        for c in colors
    ]
    
    phi1_deg = eulers_deg[:, 0]
    Phi_deg = eulers_deg[:, 1]
    phi2_deg = eulers_deg[:, 2]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=Y[:, 0],
        y=Y[:, 1],
        z=Y[:, 2],
        mode='markers',
        text=[
            f"<b>Simulated Ni Pattern</b><br>"
            f"UMAP-1: {Y[i,0]:.3f}<br>"
            f"UMAP-2: {Y[i,1]:.3f}<br>"
            f"UMAP-3: {Y[i,2]:.3f}<br>"
            f"φ₁: {phi1_deg[i]:.1f}°<br>"
            f"Φ: {Phi_deg[i]:.1f}°<br>"
            f"φ₂: {phi2_deg[i]:.1f}°"
            for i in range(len(Y))
        ],
        hovertemplate='%{text}<extra></extra>',
        marker=dict(
            size=4,
            color=hex_colors,
            opacity=0.85,
            line=dict(width=0),
        ),
    ))
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="UMAP-1",
            yaxis_title="UMAP-2",
            zaxis_title="UMAP-3",
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        hovermode='closest',
        showlegend=False,
    )
    
    if save_html is not None:
        fig.write_html(str(save_html))
        print(f"[Saved interactive HTML] {save_html}")
    
    return fig


# =========================
# 2) Train UMAP on saved PNG + IPF-colored scatter + save model
# =========================
def train_umap_and_plot_ipf(ni):
    files = sorted(PNG_DIR.glob("*.png"))
    if not files:
        raise RuntimeError(f"No PNG patterns found in {PNG_DIR}")

    # Load patterns + parse Euler
    X_list = []
    euler_list = []
    # Build mask ONCE
    mask = None
    if USE_CIRCULAR_MASK:
        sample_img = Image.open(files[0]).convert(IMG_MODE)
        arr0 = np.asarray(sample_img, dtype=np.float32)
        mask = build_circular_mask(arr0.shape)
    for fp in files:
        _, e = parse_euler_from_filename(fp)
        euler_list.append(e)
        # Build the same circular mask from one image shape
        # (assumes all patterns have same shape)
        X_list.append(load_image_as_vector(fp, mask2d=mask))

    X = np.vstack(X_list)
    eulers_deg = np.array(euler_list, dtype=np.float32)

    # Convert Euler back to rotations (orix) for IPF coloring
    # orix expects radians by default
    from orix.quaternion import Rotation
    # orix Rotation.from_euler expects angles as (phi1, Phi, phi2)
    # pass degrees directly to avoid ambiguity between radians/order args
    R = Rotation.from_euler(eulers_deg, degrees=True)  # (phi1,Phi,phi2)
    # ---- supervised target y ----
    SUP = bool(SCRIPT_CFG.get("umap", {}).get("supervised", False))
    TARGET_WEIGHT = float(SCRIPT_CFG.get("umap", {}).get("target_weight", 0.5))
    TARGET_METRIC = str(SCRIPT_CFG.get("umap", {}).get("target_metric", "euclidean"))
    TARGET_REP = str(SCRIPT_CFG.get("umap", {}).get("target_rep", "rotvec")).lower()

    # build y from rotations
    def rotations_to_target_y(R: Rotation, rep: str) -> np.ndarray:
        """
        Build continuous target y for supervised UMAP from orientations.
        rep:
        - "rotvec": axis * angle (3D)
        - "euler":  (phi1, Phi, phi2) degrees (3D)
        - "quat":   quaternion scalar-first (4D)
        """
        rep = str(rep).lower()
        if rep == "rotvec":
            ax = R.to_axes_angles()
            axis = np.asarray(ax.axis.data, dtype=np.float32)   # (N,3)
            ang = np.asarray(ax.angle, dtype=np.float32)        # (N,)
            y = axis * ang[:, None]                             # (N,3)
            return y.astype(np.float32)

        if rep == "euler":
            y = np.asarray(R.to_euler(degrees=True), dtype=np.float32)
            if y.ndim == 3:
                y = y[:, 0, :]
            return y.astype(np.float32)

        if rep == "quat":
            q = R.data  # orix Rotation stores scalar-first by default in many versions; you used scalar-first elsewhere
            q = np.asarray(q, dtype=np.float32).reshape(-1, 4)
            return q.astype(np.float32)

        raise ValueError(f"Unsupported target_rep={rep}. Use rotvec/euler/quat.")

    y = rotations_to_target_y(R, TARGET_REP) if SUP else None
    # Fit scaler + UMAP
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    # um = umap.UMAP(
    #     n_components=UMAP_N_COMPONENTS,
    #     n_neighbors=UMAP_N_NEIGHBORS,
    #     min_dist=UMAP_MIN_DIST,
    #     metric=UMAP_METRIC,
    #     random_state=RANDOM_STATE,
    #     transform_seed=RANDOM_STATE,
    # )
    # Z = um.fit_transform(Xs)   # Z: (N, 12)
    if SUP:
        um = umap.UMAP(
            n_components=UMAP_N_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
            transform_seed=RANDOM_STATE,
            target_metric=TARGET_METRIC,
            target_weight=TARGET_WEIGHT,
        )
        Z = um.fit_transform(Xs, y=y)
    else:
        um = umap.UMAP(
            n_components=UMAP_N_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
            transform_seed=RANDOM_STATE,
        )
        Z = um.fit_transform(Xs)
    print("[UMAP] Z shape:", Z.shape)

    pca3 = PCA(n_components=3, whiten=False, random_state=RANDOM_STATE)
    V = pca3.fit_transform(Z)  # V: (N, 3) for visualization
    print("[PCA] explained variance sum:", pca3.explained_variance_ratio_.sum())

    # IPF colorkeys (TSL) and colors
    pg = ni.point_group
    valid_dirs = [d for d in IPF_COLORKEY_DIRECTIONS if d in {"x", "y", "z"}]
    if not valid_dirs:
        valid_dirs = ["x"]

    for d in valid_dirs:
        ckey_d = plot.IPFColorKeyTSL(pg, direction=direction_to_vector(d))
        ckey_d.plot()
        fig_ck = plt.gcf()
        ax_ck = plt.gca()
        fig_ck.set_size_inches(4.5, 4.5)
        ax_ck.set_title(f"IPF color key (TSL), dir = {d}")
        fig_ck.tight_layout()
        ckey_path = FIG_DIR / f"ipf_colorkey_tsl_{d}_{MODEL_BUNDLE_ID}.png"
        fig_ck.savefig(ckey_path, dpi=300, bbox_inches="tight")
        plt.close(fig_ck)
        print(f"[Saved] {ckey_path}")

    # Use X-direction colors for scatter (consistent with previous behavior)
    ckey = plot.IPFColorKeyTSL(pg, direction=direction_to_vector("x"))
    colors = ckey.orientation2color(R)  # (N,3) in [0,1]

    # 3D scatter colored by IPF
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(V[:, 0], V[:, 1], V[:, 2], s=6, c=colors, alpha=0.85)
    ax.set_xlabel(f"PCA1(UMAP-{UMAP_N_COMPONENTS})")
    ax.set_ylabel(f"PCA2(UMAP-{UMAP_N_COMPONENTS})")
    ax.set_zlabel(f"PCA3(UMAP-{UMAP_N_COMPONENTS})")

    ax.set_title(f"PCA(3) of UMAP({UMAP_N_COMPONENTS}D) — simulated data, IPF-colored")
    # ax.set_xlabel("UMAP-1"); ax.set_ylabel("UMAP-2"); ax.set_zlabel("UMAP-3")
    fig.tight_layout()
    scatter_path = FIG_DIR / f"umap3d_simulated_ni_ipfcolored_{MODEL_BUNDLE_ID}.png"
    fig.savefig(scatter_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {scatter_path}")

    plotly_interactive_scatter(V, eulers_deg, colors,
                           title="PCA(3) of UMAP(12D) — interactive",
                           save_html=FIG_DIR / f"pca3_of_umap12_simulated_ni_interactive_{MODEL_BUNDLE_ID}.html")


    # Save model bundle (keep UMAP structure + embeddings + rotations)
    bundle = {
        "phase_name": ni.name if getattr(ni, "name", None) else "Ni",
        "point_group": pg,              # orix PointGroup is picklable in most installs
        "ckey_direction": "x",
        "ckey_directions": valid_dirs,
        "scaler": scaler,
        "umap": um,
        # ✅ key change
        "mask2d": mask,
        "X_sim": X.astype(np.float32),
        "Z_sim": Z,          # (N, 12) latent for indexing
        "pca3": pca3,        # PCA model for visualization
        "V_sim": V,          # (N, 3) visualization coords
        "rotations_sim": R,             # orix Rotation for each simulated pattern (dictionary)
        "eulers_deg": eulers_deg,
        "png_files": [str(p) for p in files],
        "umap_params": dict(
            n_components=UMAP_N_COMPONENTS,
            n_neighbors=UMAP_N_NEIGHBORS,
            min_dist=UMAP_MIN_DIST,
            metric=UMAP_METRIC,
            random_state=RANDOM_STATE,
        ),
        "supervised": SUP,
        "target_weight": TARGET_WEIGHT,
        "target_rep": TARGET_REP,
        "target_metric": TARGET_METRIC,
    }
    model_path = MODEL_DIR / MODEL_BUNDLE_NAME
    joblib.dump(bundle, model_path)
    print(f"[Saved model] {model_path}")

    return model_path


def main():
    print("=== Task 1: simulate + save PNGs ===")
    ni, _ = generate_and_save_simulated_patterns()

    if EXPORT_EXPERIMENTAL_PNG:
        print("=== Task 1-extra: export experimental EBSPs as PNG ===")
        export_experimental_patterns_png(Ex_fig_dir, overwrite=False)

    print("=== Task 2: train UMAP + IPF-colored scatter + save model ===")
    model_path = train_umap_and_plot_ipf(ni)

    print("Done.")
    print("Model:", model_path)
    print("Patterns:", PNG_DIR)

if __name__ == "__main__":
    main()
