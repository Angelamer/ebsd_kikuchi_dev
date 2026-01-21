import re
from pathlib import Path

import numpy as np
from PIL import Image

import umap
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

# -----------------------------
# Config
# -----------------------------
DATA_ROOT = Path("simulated_patterns_random_ferrite")
SUBFOLDERS = ["clean_norm", "noisy_10", "noisy_20", "noisy_50"]
# SUBFOLDERS = ["clean_norm"]
# UMAP parameters (reasonable defaults for pattern embeddings)
UMAP_N_COMPONENTS = 3
UMAP_N_NEIGHBORS = 150
UMAP_MIN_DIST = 0.05
UMAP_METRIC = "cosine"         # often robust to intensity scaling
RANDOM_STATE = 0

# Image preprocessing
IMG_MODE = "L"                 # grayscale
RESIZE_TO = None               # e.g. (120, 120) if you want to force
PER_IMAGE_NORM = True          # normalize each pattern to zero-mean unit-std


# -----------------------------
# Helpers: filename parsing
# -----------------------------
# Example filename:
# 001_xp0123_ym0456_zp0789_07p50deg.png
FNAME_RE = re.compile(
    r"^(?P<zone>\d{3})_x(?P<xsign>[pm])(?P<xnum>\d+)_y(?P<ysign>[pm])(?P<ynum>\d+)_z(?P<zsign>[pm])(?P<znum>\d+)_(?P<ang>\d+p\d+)deg\.(png|jpg|jpeg)$",
    re.IGNORECASE,
)

def parse_filename(fp: Path):
    m = FNAME_RE.match(fp.name)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fp.name}")

    zone = m.group("zone")  # '001'/'011'/'111'
    # Display mapping for cubic: 011 is commonly written as 110
    zone_display = "110" if zone == "011" else zone

    ang = float(m.group("ang").replace("p", "."))  # '07p50' -> 7.50

    # We don't strictly need axis for coloring, but you may want it later:
    def sign_to_float(sign, num, ndp=3):
        # We encoded as e.g. 0123 for 0.123 if ndp=3
        v = float(num) / (10 ** ndp)
        return v if sign == "p" else -v

    ax = sign_to_float(m.group("xsign"), m.group("xnum"))
    ay = sign_to_float(m.group("ysign"), m.group("ynum"))
    az = sign_to_float(m.group("zsign"), m.group("znum"))

    return {
        "zone_raw": zone,
        "zone": zone_display,   # '001'/'110'/'111'
        "angle_deg": ang,
        "axis": (ax, ay, az),
    }


# -----------------------------
# Helpers: load images -> feature vectors
# -----------------------------
def load_image_as_vector(fp: Path):
    img = Image.open(fp).convert(IMG_MODE)
    if RESIZE_TO is not None:
        img = img.resize(RESIZE_TO)

    arr = np.asarray(img, dtype=np.float32) / 255.0  # [0,1]
    vec = arr.reshape(-1)

    if PER_IMAGE_NORM:
        vec = vec - vec.mean()
        std = vec.std()
        if std > 1e-8:
            vec = vec / std

    return vec


def load_dataset(root: Path, subfolders):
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
            meta = parse_filename(fp)
            meta["noise_level"] = sub  # track which folder it came from
            vec = load_image_as_vector(fp)

            X_list.append(vec)
            meta_list.append(meta)

    X = np.vstack(X_list)  # (N, D)
    return X, meta_list


# -----------------------------
# Visualization: 3D scatter by zone
# -----------------------------
def plot_3d_scatter(Y, meta_list, title="UMAP (3D) colored by zone axis", 
                    save_path=None,
                    dpi=300,
                    show=True,
                    close=True,):
    zone_to_color = {
        "001": "r",
        "110": "g",
        "111": "b",
    }

    # helper: parse noise string like "clean_norm"->0, "noisy_10"->10
    def noise_value(noise_str):
        if "clean" in noise_str:
            return 0.0
        m = re.search(r"(\d+)", noise_str)
        return float(m.group(1)) if m else 0.0

    noise_vals_all = np.array([noise_value(m["noise_level"]) for m in meta_list])
    min_n, max_n = float(noise_vals_all.min()), float(noise_vals_all.max())
    if max_n == min_n:
        max_n = min_n + 1.0  # avoid div-by-zero

    # map noise -> alpha: smaller noise => larger alpha (darker)
    min_alpha = 0.2
    def noise_to_alpha(n):
        norm = (n - min_n) / (max_n - min_n)  # 0..1 small->0
        inv = 1.0 - norm
        return min_alpha + inv * (1.0 - min_alpha)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    legend_handles = []
    legend_labels = []

    for zone in ["001", "110", "111"]:
        idx = [i for i, m in enumerate(meta_list) if m["zone"] == zone]
        if not idx:
            continue
        pts = Y[idx]
        noises = noise_vals_all[idx]
        alphas = [noise_to_alpha(n) for n in noises]
        base_color = zone_to_color[zone]
        colors_rgba = [mcolors.to_rgba(base_color, alpha=a) for a in alphas]

        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, c=colors_rgba)

        # proxy for legend (show base color)
        legend_handles.append(Line2D([0], [0], marker='o', color='w', markerfacecolor=base_color, markersize=6))
        legend_labels.append(zone)

    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_zlabel("UMAP-3")
    if legend_handles:
        ax.legend(legend_handles, legend_labels)
    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"[Saved figure] {save_path}")

    if show:
        plt.show()

    if close:
        plt.close(fig)



# -----------------------------
# Main
# -----------------------------
def main():
    print("Loading dataset from:", DATA_ROOT.resolve())
    X, meta = load_dataset(DATA_ROOT, SUBFOLDERS)
    print("X:", X.shape)

    # Optional: global scaling across dataset (helps if patterns have varying contrast)
    # Since we already do per-image normalization, scaler is optional.
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)

    umap_model = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
        # For transform support:
        transform_seed=RANDOM_STATE,
    )

    Y = umap_model.fit_transform(Xs)
    print("Embedding Y:", Y.shape)

    save_path = "umap_train_results/umap_train_simualted_embedding_all_ferrite.png"
    plot_3d_scatter(Y, meta, title="UMAP (3D) — train on clean+noisy, colored by zone (001/110/111)", save_path=save_path)

    # ------------- Demonstrate "transform" for cross-dataset comparison -------------
    # Example: take ONLY noisy_50 as a "new dataset" and transform into the same space.
    # X_new, meta_new = load_dataset(DATA_ROOT, ["noisy_50"])
    # X_new_s = scaler.transform(X_new)
    # Y_new = umap_model.transform(X_new_s)
    # save_path_transform_for_noisy = "umap_train_simualted_embedding_only_noisy_50_with_clean"
    # plot_3d_scatter(
    #     Y_new,
    #     meta_new,
    #     title="UMAP (3D) — TRANSFORM only noisy_50 into the trained space (clean)", save_path=save_path_transform_for_noisy
    # )

    # You can save the scaler + umap_model with joblib for later reuse:
    # import joblib
    # joblib.dump({"scaler": scaler, "umap": umap_model}, "umap_kikuchi_model.joblib")
    print("Done.")


if __name__ == "__main__":
    main()
