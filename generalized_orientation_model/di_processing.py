import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import kikuchipy as kp
from orix import sampling, plot, io
from orix.vector import Vector3d
from config_loader import load_config


# =========================
# Config
# =========================
CFG = load_config()
PATH_CFG = CFG.get("paths", {})
FILE_CFG = CFG.get("files", {})
SHARED_CFG = CFG.get("shared", {})
SCRIPT_CFG = CFG.get("di_processing", {})

OUT_ROOT = Path(PATH_CFG.get("out_root", "simulated_sampling_nickel_t3"))
OUT_DIR = OUT_ROOT / "experimental_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# DI dictionary parameters (should match your sampling.py as much as possible)
SAMPLING_METHOD = SHARED_CFG.get("sampling", {}).get("method", "cubochoric")
SAMPLING_RESOLUTION = SHARED_CFG.get("sampling", {}).get("resolution", 3)

ENERGY = SHARED_CFG.get("geometry", {}).get("energy", 20)
SAMPLE_TILT = SHARED_CFG.get("geometry", {}).get("sample_tilt", 70)
PC = SHARED_CFG.get("geometry", {}).get("pc", [0.4198, 0.2136, 0.5015])

KEEP_N = SCRIPT_CFG.get("keep_n", 20)
METRIC = SCRIPT_CFG.get("metric", "ncc")
SIGNAL_MASK_KIND = SCRIPT_CFG.get("signal_mask_kind", "circular")


def main():
    # Load experimental dataset
    s = kp.data.nickel_ebsd_large(allow_download=True)
    s.remove_static_background()
    s.remove_dynamic_background()

    # detector geometry
    det = kp.detectors.EBSDDetector(
        shape=s.axes_manager.signal_shape[::-1],
        pc=PC,
        sample_tilt=SAMPLE_TILT,
    )

    # master pattern + phase
    mp = kp.data.nickel_ebsd_master_pattern_small(projection="lambert", energy=ENERGY)
    ni = mp.phase

    # Sample orientations
    R = sampling.get_sample_fundamental(
        method=SAMPLING_METHOD,
        resolution=SAMPLING_RESOLUTION,
        point_group=ni.point_group,
    )

    # Simulated patterns dictionary
    sim = mp.get_patterns(
        rotations=R,
        detector=det,
        energy=ENERGY,
        dtype_out=np.float32,
        compute=True,
    )

    # signal_mask: True means "NOT used", False means "used"
    # You gave: signal_mask = ~Window("circular")
    # That matches kikuchipy tutorial style.
    signal_mask = ~kp.filters.Window(SIGNAL_MASK_KIND, det.shape).astype(bool)

    # Visualize used / not used pixels for one experimental pattern
    p = s.inav[0, 0].data.astype(np.float32)
    fig, ax = plt.subplots(ncols=2, figsize=(10, 5))
    ax[0].imshow(p * signal_mask, cmap="gray")
    ax[0].set_title("Not used in matching")
    ax[0].axis("off")
    ax[1].imshow(p * ~signal_mask, cmap="gray")
    ax[1].set_title("Used in matching")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "di_signal_mask_visualization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Dictionary indexing
    xmap = s.dictionary_indexing(
        sim,
        metric=METRIC,
        keep_n=KEEP_N,
        n_per_iteration=sim.axes_manager.navigation_size // 10,
        signal_mask=signal_mask,
    )

    print("[DI] mean best-score:", float(xmap.scores[:, 0].mean()))

    # Save xmap (h5 + ang) to temp + also copy one into OUT_DIR for traceability
    temp_dir = tempfile.mkdtemp() + "/"
    io.save(temp_dir + "ni.h5", xmap)
    io.save(temp_dir + "ni.ang", xmap)

    # Also save into OUT_DIR
    io.save(str(OUT_DIR / "di_ni.h5"), xmap)
    io.save(str(OUT_DIR / "di_ni.ang"), xmap)

    # IPF key and IPF maps (X/Y/Z)
    pg = ni.point_group
    ckey = plot.IPFColorKeyTSL(pg, direction=Vector3d.xvector())
    O = xmap.orientations

    # Save IPF-X colored map
    rgb_x = ckey.orientation2color(O).reshape(xmap.shape + (3,))
    figx = plt.figure(figsize=(10, 8))
    axx = figx.add_subplot(111)
    axx.imshow(rgb_x)
    axx.set_title("DI result — IPF-X (TSL)")
    axx.axis("off")
    figx.tight_layout()
    figx.savefig(OUT_DIR / "ipf_x_dictionary_index.png", dpi=300, bbox_inches="tight")
    plt.close(figx)

    # Save 3 IPF maps (X/Y/Z)
    v_sample = Vector3d(((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    fig, axes = plt.subplots(figsize=(15, 5), ncols=3)
    for ax, v, title in zip(axes, v_sample, ("X", "Y", "Z")):
        ckey.direction = v
        rgb = ckey.orientation2color(O).reshape(xmap.shape + (3,))
        ax.imshow(rgb)
        ax.axis("off")
        ax.set_title(f"DI — IPF-{title}")
    fig.subplots_adjust(wspace=0.05)
    fig.savefig(OUT_DIR / "ipf_xyz_dictionary_index.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Export CSV with x,y + Euler angles from DI
    # xmap.shape is (ny, nx). We'll write y-major order to match y_x naming.
    ny, nx = xmap.shape
    
    euler_deg = O.to_euler(degrees=True)  # typically (N, 1, 3) or (N,3)
    euler_deg = np.asarray(euler_deg)
    if euler_deg.ndim == 3:
        euler_deg = euler_deg[:, 0, :]

    rows = []
    idx = 0
    for y in range(ny):
        for x in range(nx):
            phi1, Phi, phi2 = map(float, euler_deg[idx])
            rows.append(dict(
                x=int(x),
                y=int(y),
                di_phi1=phi1,
                di_Phi=Phi,
                di_phi2=phi2,
                di_score=float(xmap.scores[idx, 0]),
            ))
            idx += 1

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / FILE_CFG.get("di_csv", "di_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")
    print("Done.")


if __name__ == "__main__":
    main()
