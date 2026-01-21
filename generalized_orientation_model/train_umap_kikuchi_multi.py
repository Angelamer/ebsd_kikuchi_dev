import re
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from PIL import Image

import umap
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# =========================
# Config (edit these)
# =========================
# ROOT_NI = Path("simulated_patterns_random_nickel")             # <-- change to your nickel root
# ROOT_FE = Path("simulated_patterns_random_ferrite")     # <-- your ferrite root
PHASE_ROOTS = {
    "Ni": Path("simulated_patterns_random_nickel"),
    "Ferrite": Path("simulated_patterns_random_ferrite"),
    # "Sigma_steel": Path("simulated_patterns_random_sigmasteel")
    # 
}
SUBFOLDERS = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]

# UMAP settings
UMAP_N_COMPONENTS = 3
UMAP_N_NEIGHBORS = 30
UMAP_MIN_DIST = 0.05
UMAP_METRIC = "cosine"
RANDOM_STATE = 0

# image settings
IMG_MODE = "L"
RESIZE_TO = None               # e.g. (120,120) if needed
PER_IMAGE_NORM = True          # recommended for robustness across noise

# plotting
SAVE_DIR = Path("umap_outputs_3d")
SAVE_DIR.mkdir(exist_ok=True, parents=True)


# =========================
# Filename parsing
# =========================
FNAME_RE = re.compile(
    r"^(?P<zone>\d{3})_x(?P<xsign>[pm])(?P<xnum>\d+)_y(?P<ysign>[pm])(?P<ynum>\d+)_z(?P<zsign>[pm])(?P<znum>\d+)_(?P<ang>\d+p\d+)deg\.(png|jpg|jpeg)$",
    re.IGNORECASE,
)

def parse_filename(fp: Path):
    m = FNAME_RE.match(fp.name)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fp.name}")

    zone_raw = m.group("zone")  # '001'/'011'/'111'
    zone = "110" if zone_raw == "011" else zone_raw  # display mapping
    angle_deg = float(m.group("ang").replace("p", "."))

    def sign_to_float(sign, num, ndp=3):
        v = float(num) / (10 ** ndp)
        return v if sign == "p" else -v

    ax = sign_to_float(m.group("xsign"), m.group("xnum"))
    ay = sign_to_float(m.group("ysign"), m.group("ynum"))
    az = sign_to_float(m.group("zsign"), m.group("znum"))

    return {
        "zone": zone,
        "zone_raw": zone_raw,
        "angle_deg": angle_deg,
        "axis": (ax, ay, az),
    }


# =========================
# Loading images
# =========================
def load_image_as_vector(fp: Path):
    img = Image.open(fp).convert(IMG_MODE)
    if RESIZE_TO is not None:
        img = img.resize(RESIZE_TO)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    vec = arr.reshape(-1)

    if PER_IMAGE_NORM:
        vec = vec - vec.mean()
        std = vec.std()
        if std > 1e-8:
            vec = vec / std

    return vec


@dataclass
class SampleMeta:
    phase: str          # "Ni" or "Ferrite"
    noise: str          # "clean_norm" / "noisy_10" / ...
    zone: str           # "001" / "110" / "111"
    angle_deg: float
    fp: Path


def load_phase_dataset(root: Path, phase_name: str, subfolders):
    X_list = []
    meta_list = []

    for sub in subfolders:
        folder = root / sub
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
        if not files:
            raise RuntimeError(f"No images found in {folder}")

        for fp in files:
            info = parse_filename(fp)
            vec = load_image_as_vector(fp)

            X_list.append(vec)
            meta_list.append(SampleMeta(
                phase=phase_name,
                noise=sub,
                zone=info["zone"],
                angle_deg=info["angle_deg"],
                fp=fp
            ))

    X = np.vstack(X_list)
    return X, meta_list

def load_all_phases(phase_roots, subfolders):
    X_parts = []
    meta_all = []
    for phase_name, root in phase_roots.items():
        X_p, meta_p = load_phase_dataset(root, phase_name, subfolders)
        X_parts.append(X_p)
        meta_all += meta_p
    X_all = np.vstack(X_parts)
    return X_all, meta_all


# =========================
# Plotting
# =========================
def noise_shade(noise: str):
    """
    Return (alpha, size) to represent noise level.
    Clean = most visible; noisy_50 = lightest.
    """
    mapping = {
        "clean_norm": (0.85, 12),
        "noisy_10":   (0.65, 10),
        "noisy_20":   (0.45, 9),
        "noisy_50":   (0.25, 8),
    }
    return mapping.get(noise, (0.6, 10))


# def plot_3d_scatter_zone_phase_noise(
#     Y,
#     meta_list,
#     title,
#     save_path=None,
#     show=True,
#     close=True,
#     dpi=300,
# ):
#     # zone hue (your request: zone in different colors)
#     zone_to_color = {"001": "r", "110": "g", "111": "b"}

#     # phase marker shape
#     phase_to_marker = {"Ni": "o", "Ferrite": "^"}

#     fig = plt.figure()
#     ax = fig.add_subplot(111, projection="3d")

#     # Plot in layers: clean first (deep), then noisier (lighter)
#     noise_order = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]

#     # To make legend readable, we'll create legend entries per (phase, zone)
#     seen_legend = set()

#     for noise in noise_order:
#         alpha, size = noise_shade(noise)
#         for m_idx, m in enumerate(meta_list):
#             if m.noise != noise:
#                 continue
#             c = zone_to_color.get(m.zone, "k")
#             marker = phase_to_marker.get(m.phase, "o")

#             label = None
#             key = (m.phase, m.zone)
#             if key not in seen_legend:
#                 label = f"{m.phase}-{m.zone}"
#                 seen_legend.add(key)

#             ax.scatter(
#                 Y[m_idx, 0], Y[m_idx, 1], Y[m_idx, 2],
#                 c=c, marker=marker, s=size, alpha=alpha, label=label
#             )

#     ax.set_title(title)
#     ax.set_xlabel("UMAP-1")
#     ax.set_ylabel("UMAP-2")
#     ax.set_zlabel("UMAP-3")

#     # compact legend
#     ax.legend(loc="best", fontsize=8)
#     plt.tight_layout()

#     if save_path is not None:
#         fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
#         print(f"[Saved] {save_path}")

#     if show:
#         plt.show()
#     if close:
#         plt.close(fig)

def plot_3d_scatter_zone_phase_noise_dims(
    Y,
    meta_list,
    dims=(0, 1, 2),
    title="UMAP (3D) with selected dims",
    save_path=None,
    show=True,
    close=True,
    dpi=300,
    phases_to_show=None,
):
    d0, d1, d2 = dims
    zone_to_color = {
        "Ni": {"001": "r", "110": "g", "111": "b"},
        "Ferrite": {"001": "r", "110": "g", "111": "b"},
        "Sigma_steel": {"001": "r", "100": "g", "110": "b"} 
    }
    phase_to_marker = {"Ni": "o", "Ferrite": "^", "Sigma_steel": "s"}

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    noise_order = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]
    seen_legend = set()

    for noise in noise_order:
        alpha, size = noise_shade(noise)
        for i, m in enumerate(meta_list):
            if m.noise != noise:
                continue
            if phases_to_show is not None and m.phase not in phases_to_show:
                continue  # Skip if phase not in selected list
            c = zone_to_color.get(m.phase, {}).get(m.zone, "k")
            marker = phase_to_marker.get(m.phase, "o")

            key = (m.phase, m.zone)
            label = None
            if key not in seen_legend:
                label = f"{m.phase}-{m.zone}"
                seen_legend.add(key)

            ax.scatter(
                Y[i, d0], Y[i, d1], Y[i, d2],
                facecolors="none", edgecolors=c, marker=marker, s=size, alpha=alpha, label=label, linewidths=0.8,
            )

    ax.set_title(f"{title} (dims={dims})")
    ax.set_xlabel(f"dim-{d0+1}")
    ax.set_ylabel(f"dim-{d1+1}")
    ax.set_zlabel(f"dim-{d2+1}")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"[Saved] {save_path}")

    if show:
        plt.show()
    if close:
        plt.close(fig)

def build_labels(meta_list):
    """Return y_zone, y_phase arrays aligned with meta_list order."""
    y_zone = np.array([m.zone for m in meta_list])
    y_phase = np.array([m.phase for m in meta_list])
    return y_zone, y_phase


def knn_eval(Z, y, name="label", k=10, test_size=0.2, seed=0):
    """
    Evaluate kNN accuracy on Z for label y using a stratified train/test split.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        Z, y, test_size=test_size, random_state=seed, stratify=y
    )
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[kNN] {name} accuracy (k={k}, test={int(test_size*100)}%): {acc:.4f}")
    return acc

# =========================
# Training / Transform routes
# =========================
def fit_umap(X_train):
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X_train)

    model = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
        transform_seed=RANDOM_STATE,
    )
    Z = model.fit_transform(Xs)
    return scaler, model, Z

def umap_to_pca3(Z, seed=0):
    pca = PCA(n_components=3, random_state=seed)
    V3 = pca.fit_transform(Z)
    explained = pca.explained_variance_ratio_.sum()
    print(f"[PCA] 3D explained variance ratio (sum): {explained:.4f}")
    return V3, pca

def transform_umap(scaler, model, X_new):
    Xs = scaler.transform(X_new)
    return model.transform(Xs)


def route1_fit_multi_reference_transform_others(reference_phases, phases_to_show=None):
    """
    Fit UMAP on multiple reference phases (joint reference space),
    then transform all other phases into that space.
    """
    reference_phases = list(reference_phases)

    # --- sanity checks ---
    missing = [p for p in reference_phases if p not in PHASE_ROOTS]
    if missing:
        raise ValueError(f"reference_phases not in PHASE_ROOTS: {missing}")

    # --- load + stack reference data ---
    X_ref_parts = []
    meta_ref_all = []
    for phase_name in reference_phases:
        root = PHASE_ROOTS[phase_name]
        X_p, meta_p = load_phase_dataset(root, phase_name, SUBFOLDERS)
        X_ref_parts.append(X_p)
        meta_ref_all += meta_p

    X_ref = np.vstack(X_ref_parts)

    # --- fit on reference space ---
    scaler, model, Y_ref = fit_umap(X_ref)

    # --- transform non-reference phases ---
    Y_all_parts = [Y_ref]
    meta_all = meta_ref_all

    non_ref_phases = [p for p in PHASE_ROOTS.keys() if p not in reference_phases]
    for phase_name in non_ref_phases:
        root = PHASE_ROOTS[phase_name]
        X_p, meta_p = load_phase_dataset(root, phase_name, SUBFOLDERS)
        Y_p = transform_umap(scaler, model, X_p)

        Y_all_parts.append(Y_p)
        meta_all += meta_p

    Y_all = np.vstack(Y_all_parts)

    ref_tag = "+".join(reference_phases)
    plot_3d_scatter_zone_phase_noise_dims(
        Y_all, meta_all, dims=(0,1,2),
        title=f"Route 1 (multi-ref): Fit on [{ref_tag}], transform other phases, plot {phases_to_show}",
        save_path=SAVE_DIR / f"route1_fit_{ref_tag}_transform_others_{'_'.join(phases_to_show)}.png",
        show=True,
        phases_to_show=phases_to_show
    )

    print(f"[Route 1 multi-ref] Reference phases: {reference_phases}")
    print(f"[Route 1 multi-ref] Transformed phases: {non_ref_phases}")
    print("[Note] transform is still approximate; best practice for 'one true space' is joint fit on all phases (Route 2) or parametric UMAP.")

    return scaler, model


def route2_joint_fit_all_phases():
    # 1) Load all phases (flattened patterns)
    X_all, meta_all = load_all_phases(PHASE_ROOTS, SUBFOLDERS)
    print("[Data] X_all:", X_all.shape, "N_meta:", len(meta_all))

    # 2) Fit UMAP in 12D
    scaler, model, Z12 = fit_umap(X_all)
    print("[UMAP] Z12:", Z12.shape)

    # 3) kNN evaluation on Z12 (zone + phase)
    y_zone, y_phase = build_labels(meta_all)
    knn_eval(Z12, y_zone,  name="zone (001/110/111)", k=10, test_size=0.2, seed=RANDOM_STATE)
    knn_eval(Z12, y_phase, name="phase (Ni/Ferrite/Sigma_steel)",  k=10, test_size=0.2, seed=RANDOM_STATE)

    # 4) Project Z12 -> V3 with PCA for visualization
    V3, pca3 = umap_to_pca3(Z12, seed=RANDOM_STATE)

    # 5) Plot V3 in 3D (color=zone, marker=phase, alpha=size=noise) and save
    plot_3d_scatter_zone_phase_noise_dims(
        V3, meta_all, dims=(0, 1, 2),
        title="Route 2: Joint fit — Segmentation in UMAP-12D, Visualized by PCA-3D",
        save_path=SAVE_DIR / "route2_jointFit_Z12_PCA3.png",
        show=True
    )

    return scaler, model, pca3


def main():
    # Choose which route(s) to run:
    # 1) Fit Ni -> Transform Ferrite
    # scaler_1, model_1=route1_fit_multi_reference_transform_others(["Ni"], phases_to_show=["Sigma_steel"])

    # 2) Joint fit Ni + Ferrite
    scaler_2, model_2, pca3 = route2_joint_fit_all_phases()
    # Example: later you can transform a NEW dataset (e.g., real EBSD patterns) into this joint space.
    # (just keep 'scaler' and 'model' saved with joblib if you want)
    # import joblib
    # joblib.dump({"scaler": scaler, "umap": model}, SAVE_DIR / "umap_joint_model.joblib")


if __name__ == "__main__":
    main()
