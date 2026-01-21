import numpy as np
import kikuchipy as kp
from orix.vector import Vector3d
from orix.quaternion import Rotation
from pathlib import Path
from PIL import Image

# ----------------------------
# 1) Load Ni (FCC) EBSD master pattern (EMsoft, via kikuchipy.data)/ Can use other phases to see if phase segmentation possible
# ----------------------------
# Notes:
# - Choose hemisphere="upper" for centrosymmetric phases (Ni: m-3m) is typically fine
# - Choose an energy that exists in the dataset (e.g., 20 kV)
mp = kp.data.ebsd_master_pattern(
    "steel_sigma", #ni
    allow_download=True,
    projection="lambert",
    hemisphere="upper",
    energy=20,
)

# ----------------------------
# 2) Define detector geometry (size + projection center)
# ----------------------------
# You can adjust detector shape and PC to match your experimental geometry.
det = kp.detectors.EBSDDetector(
    shape=(120, 120),
    pc=np.array([0.5, 0.5, 0.55])  # [PCx, PCy, PCz]
)

# ----------------------------
# 3) Build base rotations for <001>, <011>, <111> zone axes
# ----------------------------
# Goal: align a crystal direction (zone axis) to sample +Z (0,0,1).
z_samp = Vector3d.zvector()  # (0,0,1) in sample frame

# zone_axes = {
#     "<001>": Vector3d([0, 0, 1]),
#     "<011>": Vector3d([0, 1, 1]),
#     "<111>": Vector3d([1, 1, 1]),
# }
#sigma_steel
zone_axes = {
    "<001>": Vector3d([0, 0, 1]),
    "<100>": Vector3d([1, 0, 0]),
    "<110>": Vector3d([1, 1, 0]),
}
# Normalize vectors (Vector3d usually handles, but do explicitly)
for k in zone_axes:
    zone_axes[k] = zone_axes[k].unit

base_rots = {}
for name, v_crys in zone_axes.items():
    # Rotation that aligns v_crys (crystal frame) -> z_samp (sample frame)
    # from_align_vectors(other, initial): transform 'initial' to 'other'
    base_rots[name] = Rotation.from_align_vectors(other=z_samp, initial=v_crys)

# ----------------------------
# 4) Generate misorientation around a chosen axis + sample multiple angles
# ----------------------------
# def make_misoriented_rots(base_rot, angles_deg, axis="x"):
#     """
#     Create rotations = misrotation * base_rot
#     where misrotation is a small rotation about a given sample axis (x/y/z).
#     """
#     if axis == "x":
#         ax = Vector3d.xvector()
#     elif axis == "y":
#         ax = Vector3d.yvector()
#     elif axis == "z":
#         ax = Vector3d.zvector()
#     else:
#         raise ValueError("axis must be 'x', 'y', or 'z'")

#     mis = Rotation.from_axes_angles(ax, angles_deg, degrees=True)
#     # Compose: apply misrotation after base orientation (convention-dependent;
#     # this is a reasonable default for generating a smooth neighborhood)
#     return mis * base_rot

# angles_deg = np.arange(0, 16, 1)  # 0–15 degrees
# mis_axis = "x"  # you can set "y" or "z"

# rots_all = []
# labels = []

# for name, r0 in base_rots.items():
#     rset = make_misoriented_rots(r0, angles_deg=angles_deg, axis=mis_axis)
#     rots_all.append(rset)
#     labels += [(name, a) for a in angles_deg]

# Stack to one Rotation object (shape: (n_total,))
# rots_all = Rotation.stack(rots_all).flatten()
# ----------------------------
# 4) Random misorientation around each base orientation (Scheme A)
# ----------------------------

def sample_random_unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    """
    Uniformly sample n random unit vectors on S^2.
    Method: sample from N(0,1) in R^3 then normalize.
    Returns: (n, 3)
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3)).astype(np.float64)
    v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    return v

def sample_angles_deg(n: int, max_deg: float = 15.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, max_deg, size=(n,)).astype(np.float64)

def make_random_misoriented_rots(base_rot: Rotation,
                                n_samples: int,
                                max_angle_deg: float = 15.0,
                                seed: int = 0):
    """
    Generate random misorientations around a base orientation R0.
    misorientation axis: random unit vector on S^2
    misorientation angle: uniform in [0, max_angle_deg]
    Compose as: R = R0 * mis  (mis defined in crystal-frame neighborhood sense)
    Returns:
      rots: Rotation (n_samples,)
      axes_unit: (n_samples, 3)
      angles_deg: (n_samples,)
    """
    axes_unit = sample_random_unit_vectors(n_samples, seed=seed)
    angles_deg = sample_angles_deg(n_samples, max_deg=max_angle_deg, seed=seed + 1)

    axes_v3 = Vector3d(axes_unit)  # vectorized
    mis = Rotation.from_axes_angles(axes_v3, angles_deg, degrees=True)

    rots = base_rot * mis
    return rots, axes_unit, angles_deg

# How many random samples per zone axis
n_per_zone = 200  # <- you can change
max_deg = 15.0
seed0 = 42

rots_list = []
labels = []  # each label: (zone, ax, ay, az, angle_deg)

for i, (zone_name, r0) in enumerate(base_rots.items()):
    rots_zone, axes_unit, angles_deg = make_random_misoriented_rots(
        base_rot=r0,
        n_samples=n_per_zone,
        max_angle_deg=max_deg,
        seed=seed0 + 1000 * i
    )
    rots_list.append(rots_zone)
    for (ax, ay, az), ang in zip(axes_unit, angles_deg):
        labels.append((zone_name, ax, ay, az, float(ang)))

# Stack rotations into one Rotation object
rots_all = Rotation.stack(rots_list).flatten()

# ----------------------------
# 5) Project patterns from master pattern onto detector (unchanged)
# ----------------------------
s_clean = mp.get_patterns(rots_all, det, energy=20, compute=True, show_progressbar=False)
clean_data = s_clean.data.astype(np.float32)

# Normalize to [0, 1]
dmin = clean_data.min(axis=(1, 2), keepdims=True)
dmax = clean_data.max(axis=(1, 2), keepdims=True)
clean_norm = (clean_data - dmin) / (dmax - dmin + 1e-12)

# ----------------------------
# 6) Add Gaussian noise (e.g. 10%, 20%, 50%)
# ----------------------------
def add_gaussian_noise(imgs, sigma_frac, clip=(0.0, 1.0), seed=0):
    """
    imgs: (N, H, W) in [0,1]
    sigma_frac: noise sigma as a fraction of signal dynamic range (here range=1)
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma_frac, size=imgs.shape).astype(np.float32)
    out = imgs + noise
    if clip is not None:
        out = np.clip(out, clip[0], clip[1])
    return out

noisy_10 = add_gaussian_noise(clean_norm, sigma_frac=0.10, seed=1)
noisy_20 = add_gaussian_noise(clean_norm, sigma_frac=0.20, seed=2)
noisy_50 = add_gaussian_noise(clean_norm, sigma_frac=0.50, seed=3)

# ----------------------------
# 7) Save patterns as images into separate folders (clean / noisy levels)
# ----------------------------

# base_dir = Path("simulated_patterns_random")
base_dir = Path("simulated_patterns_random_sigmasteel")
folders = {
    "clean_norm": base_dir / "clean_norm",
    "noisy_10":   base_dir / "noisy_10",
    "noisy_20":   base_dir / "noisy_20",
    "noisy_50":   base_dir / "noisy_50",
}

# Create folders
for p in folders.values():
    p.mkdir(parents=True, exist_ok=True)

def zone_to_tag(zone_name: str) -> str:
    return zone_name.replace("<", "").replace(">", "").replace(" ", "")

def to_uint8(img_01: np.ndarray) -> np.ndarray:
    img = np.clip(img_01, 0.0, 1.0)
    return (img * 255.0 + 0.5).astype(np.uint8)

def axis_to_tag(ax, ay, az, ndp=3) -> str:
    """
    Convert axis components to filename-safe tag.
    Example: x0p123_y0m456_z0p789  (p=+, m=-) random rotation axis: (0.123,-0.456,0.789)
    """
    def fmt(v):
        sign = "p" if v >= 0 else "m"
        s = f"{abs(v):.{ndp}f}".replace(".", "")
        return f"{sign}{s}"
    return f"x{fmt(ax)}_y{fmt(ay)}_z{fmt(az)}"

def angle_to_tag(angle_deg, ndp=2) -> str:
    """
    Example: 07p50deg (p as decimal separator)
    """
    s = f"{angle_deg:.{ndp}f}"
    if s.startswith("-"):
        raise ValueError("angle should be non-negative")
    s = s.replace(".", "p")
    # pad leading zero for neatness if < 10
    if angle_deg < 10:
        s = "0" + s
    return f"{s}deg"

def save_stack_as_images(stack_01: np.ndarray, out_dir: Path, labels, ext: str = "png"):
    """
    labels: list of (zone_name, ax, ay, az, angle_deg)
    filename: {zone}_{randAxis}_{angle}.png
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    assert stack_01.shape[0] == len(labels), "stack and labels length mismatch"

    for i, (zone_name, ax, ay, az, ang) in enumerate(labels):
        zone_tag = zone_to_tag(zone_name)
        axis_tag = axis_to_tag(ax, ay, az, ndp=3)
        ang_tag = angle_to_tag(ang, ndp=2)
        fname = f"{zone_tag}_{axis_tag}_{ang_tag}.{ext}"

        img_u8 = to_uint8(stack_01[i])
        Image.fromarray(img_u8).save(out_dir / fname)
# Save each dataset to its folder
save_stack_as_images(clean_norm, folders["clean_norm"], labels,  ext="png")
save_stack_as_images(noisy_10,   folders["noisy_10"],   labels,  ext="png")
save_stack_as_images(noisy_20,   folders["noisy_20"],   labels,  ext="png")
save_stack_as_images(noisy_50,   folders["noisy_50"],   labels,  ext="png")

print("Saved to:", base_dir.resolve())
print("Example files in clean_norm:", list(folders["clean_norm"].glob("*.png"))[:3])
