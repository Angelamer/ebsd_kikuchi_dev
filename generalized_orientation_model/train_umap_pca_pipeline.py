import re
import csv
import argparse
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from PIL import Image

import umap
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# =========================
# Config (data roots)
# =========================
PHASE_ROOTS = {
    "Ni": Path("simulated_patterns_random_nickel"),
    "Ferrite": Path("simulated_patterns_random_ferrite"),
    "Sigma_steel": Path("simulated_patterns_random_sigmasteel")
}
SUBFOLDERS = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]

# image settings
IMG_MODE = "L"
RESIZE_TO = None
PER_IMAGE_NORM = True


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

    zone_raw = m.group("zone")          # '001'/'011'/'111'
    zone = "110" if zone_raw == "011" else zone_raw
    angle_deg = float(m.group("ang").replace("p", "."))

    return {"zone": zone, "angle_deg": angle_deg}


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
    phase: str
    noise: str
    zone: str
    angle_deg: float
    fp: Path


def load_phase_dataset(root: Path, phase_name: str, subfolders):
    X_list, meta_list = [], []
    for sub in subfolders:
        folder = root / sub
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")

        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in [".png", ".jpg", ".jpeg"]])
        if not files:
            raise RuntimeError(f"No images found in {folder}")

        for fp in files:
            info = parse_filename(fp)
            X_list.append(load_image_as_vector(fp))
            meta_list.append(SampleMeta(
                phase=phase_name,
                noise=sub,
                zone=info["zone"],
                angle_deg=info["angle_deg"],
                fp=fp
            ))

    return np.vstack(X_list), meta_list


def load_all_phases(phase_roots, subfolders):
    X_parts = []
    meta_all = []
    for phase_name, root in phase_roots.items():
        X_p, meta_p = load_phase_dataset(root, phase_name, subfolders)
        X_parts.append(X_p)
        meta_all += meta_p
    return np.vstack(X_parts), meta_all


# =========================
# Labels + evaluation
# =========================
def build_labels(meta_list):
    y_zone = np.array([m.zone for m in meta_list])
    y_phase = np.array([m.phase for m in meta_list])
    return y_zone, y_phase


def knn_eval(Z, y, name, k=10, test_size=0.2, seed=0):
    X_train, X_test, y_train, y_test = train_test_split(
        Z, y, test_size=test_size, random_state=seed, stratify=y
    )
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"[kNN] {name} accuracy (k={k}, test={int(test_size*100)}%): {acc:.4f}")
    return acc


# =========================
# Plotting (hollow markers)
# =========================
def noise_shade(noise: str):
    mapping = {
        "clean_norm": (0.85, 14),
        "noisy_10":   (0.65, 12),
        "noisy_20":   (0.45, 10),
        "noisy_50":   (0.25, 9),
    }
    return mapping.get(noise, (0.6, 10))


def plot_3d_scatter_v3(V3, meta_list, title, save_path=None, show=True, dpi=300):
    zone_to_color = {
        "Ni": {"001": "r", "110": "g", "111": "b"},
        "Ferrite": {"001": "r", "110": "g", "111": "b"},
        "Sigma_steel": {"001": "r", "100": "g", "110": "b"} 
    }
    phase_to_marker = {"Ni": "o", "Ferrite": "^", "Sigma_steel": "s"}

    noise_order = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    seen_legend = set()
    for noise in noise_order:
        alpha, size = noise_shade(noise)
        for i, m in enumerate(meta_list):
            if m.noise != noise:
                continue

            edge_c = zone_to_color.get(m.phase, {}).get(m.zone, "k")
            marker = phase_to_marker.get(m.phase, "o")

            key = (m.phase, m.zone)
            label = None
            if key not in seen_legend:
                label = f"{m.phase}-{m.zone}"
                seen_legend.add(key)

            ax.scatter(
                V3[i, 0], V3[i, 1], V3[i, 2],
                marker=marker,
                s=size,
                alpha=alpha,
                facecolors="none",     # hollow
                edgecolors=edge_c,
                linewidths=0.8,
                label=label
            )

    ax.set_title(title)
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    ax.set_zlabel("PCA-3")
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"[Saved figure] {save_path}")

    if show:
        plt.show()
    plt.close(fig)


# =========================
# Pipeline
# =========================
def run_pipeline(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading all phases...")
    X, meta = load_all_phases(PHASE_ROOTS, SUBFOLDERS)
    print("[Data] X:", X.shape, "N_meta:", len(meta))

    # 1) Scale
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    # 2) Optional PCA pre-embedding
    pca_pre = None
    X_in = Xs
    if args.use_pca:
        pca_pre = PCA(n_components=args.pca_dim, whiten=args.pca_whiten, random_state=args.seed)
        X_in = pca_pre.fit_transform(Xs)
        print(f"[Pre-PCA] dim={args.pca_dim}, whiten={args.pca_whiten}")

    # 3) UMAP in high-D (Z)
    um = umap.UMAP(
        n_components=args.umap_dim,
        n_neighbors=args.neighbors,
        min_dist=args.min_dist,
        metric=args.metric,
        random_state=args.seed,
        transform_seed=args.seed,
    )
    Z = um.fit_transform(X_in)
    print("[UMAP] Z:", Z.shape)

    # 4) kNN eval in Z
    y_zone, y_phase = build_labels(meta)
    acc_zone = knn_eval(Z, y_zone,  "zone (001/110/111)", k=args.knn_k, test_size=args.test_size, seed=args.seed)
    acc_phase = knn_eval(Z, y_phase, "phase (Ni/Ferrite)",  k=args.knn_k, test_size=args.test_size, seed=args.seed)

    # 5) Z -> PCA(3) for visualization
    pca_vis = PCA(n_components=3, random_state=args.seed)
    V3 = pca_vis.fit_transform(Z)
    exp3 = float(np.sum(pca_vis.explained_variance_ratio_))
    print(f"[PCA-vis] 3D explained variance ratio (sum): {exp3:.4f}")

    # 6) Plot & save
    tag = f"umap{args.umap_dim}_nn{args.neighbors}_md{args.min_dist}_metric{args.metric}"
    if args.use_pca:
        tag = f"prePCA{args.pca_dim}_w{int(args.pca_whiten)}_" + tag

    fig_path = out_dir / f"V3_{tag}.png"
    plot_3d_scatter_v3(
        V3, meta,
        title=f"Segmentation in Z{args.umap_dim} (kNN zone={acc_zone:.3f}, phase={acc_phase:.3f}) — Visualized PCA-3D",
        save_path=fig_path,
        show=args.show_plot
    )

    # 7) Append results to CSV
    csv_path = out_dir / "results.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "use_pca", "pca_dim", "pca_whiten",
                "umap_dim", "neighbors", "min_dist", "metric", "seed",
                "knn_k", "test_size",
                "acc_zone", "acc_phase",
                "pca3_explained_sum",
                "figure"
            ])
        w.writerow([
            int(args.use_pca), args.pca_dim, int(args.pca_whiten),
            args.umap_dim, args.neighbors, args.min_dist, args.metric, args.seed,
            args.knn_k, args.test_size,
            f"{acc_zone:.6f}", f"{acc_phase:.6f}",
            f"{exp3:.6f}",
            str(fig_path)
        ])

    print(f"[Saved results] {csv_path}")
    return acc_zone, acc_phase, exp3


def parse_args():
    p = argparse.ArgumentParser(description="UMAP pipeline for simulated Kikuchi patterns (multi-phase, multi-noise).")
    p.add_argument("--out_dir", type=str, default="umap_runs", help="Output directory for figures and results.csv")

    p.add_argument("--use_pca", action="store_true", help="Use PCA as pre-embedding before UMAP")
    p.add_argument("--pca_dim", type=int, default=50, help="Pre-PCA components (if --use_pca)")
    p.add_argument("--pca_whiten", action="store_true", help="Whiten in pre-PCA (often helps)")

    p.add_argument("--umap_dim", type=int, default=12, help="UMAP embedding dimension for segmentation")
    p.add_argument("--neighbors", type=int, default=50, help="UMAP n_neighbors")
    p.add_argument("--min_dist", type=float, default=0.15, help="UMAP min_dist")
    p.add_argument("--metric", type=str, default="cosine", help="UMAP metric (cosine/correlation/euclidean)")

    p.add_argument("--knn_k", type=int, default=10, help="k in kNN evaluation")
    p.add_argument("--test_size", type=float, default=0.2, help="Test split fraction")

    p.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    p.add_argument("--show_plot", action="store_true", help="Show plot window (otherwise only save)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
