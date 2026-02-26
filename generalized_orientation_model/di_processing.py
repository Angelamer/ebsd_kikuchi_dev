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

def _get_di_candidate_indices(xmap):
    """
    Try to extract top-k dictionary/simulation indices from xmap across kikuchipy/orix versions.
    Expected output shape: (Npix, K)
    """
    # direct attributes first
    for name in ("simulation_indices", "dictionary_indices", "match_indices", "indices"):
        if hasattr(xmap, name):
            arr = np.asarray(getattr(xmap, name))
            if arr.ndim >= 2:
                arr = arr.reshape(arr.shape[0], -1)
                return arr.astype(np.int64, copy=False)

    # property dict-like container on CrystalMap
    prop = getattr(xmap, "prop", None)
    if prop is not None:
        for name in ("simulation_indices", "dictionary_indices", "match_indices", "indices"):
            try:
                if name in prop:
                    arr = np.asarray(prop[name])
                    if arr.ndim >= 2:
                        arr = arr.reshape(arr.shape[0], -1)
                        return arr.astype(np.int64, copy=False)
            except Exception:
                continue

    return None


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
    di_scores = np.asarray(xmap.scores, dtype=np.float32)
    if di_scores.ndim == 1:
        di_scores = di_scores.reshape(-1, 1)
    di_indices = _get_di_candidate_indices(xmap)
    if di_indices is None:
        print("[Warn] Could not extract top-k dictionary indices from xmap. "
              "CSV will contain score columns but idx columns may be NaN.")
    else:
        # Ensure same first dimension as scores if possible
        if di_indices.shape[0] != di_scores.shape[0]:
            print(f"[Warn] dict_idx array shape mismatch: idx={di_indices.shape}, scores={di_scores.shape}. "
                  "Ignoring idx export.")
            di_indices = None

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
    k_scores = di_scores.shape[1]
    k_idx = di_indices.shape[1] if di_indices is not None else 0
    k_export = int(min(int(KEEP_N), int(k_scores), int(k_idx) if di_indices is not None else int(k_scores)))

    for y in range(ny):
        for x in range(nx):
            phi1, Phi, phi2 = map(float, euler_deg[idx])
            row = dict(
                x=int(x),
                y=int(y),
                di_phi1=phi1,
                di_Phi=Phi,
                di_phi2=phi2,
            )

            # Export top-k idx/score pairs as di_1idx, di_1score, ...
            for k in range(k_export):
                row[f"di_{k+1}score"] = float(di_scores[idx, k])
                if di_indices is not None:
                    row[f"di_{k+1}idx"] = int(di_indices[idx, k])
                else:
                    row[f"di_{k+1}idx"] = np.nan

            # Keep backward-compatible alias for best score
            row["di_score"] = float(di_scores[idx, 0])

            rows.append(row)
            idx += 1

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / FILE_CFG.get("di_csv", "di_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"[Saved] {out_csv}")

    # Save top-1 score map and top-1 dict_idx map (if available)
    score1_img = di_scores[:, 0].reshape(ny, nx)
    fig_s = plt.figure(figsize=(10, 8))
    ax_s = fig_s.add_subplot(111)
    im_s = ax_s.imshow(score1_img)
    ax_s.set_title("DI top-1 score map")
    ax_s.axis("off")
    fig_s.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.04)
    fig_s.tight_layout()
    out_score_map = OUT_DIR / "di_top1_score_map.png"
    fig_s.savefig(out_score_map, dpi=300, bbox_inches="tight")
    plt.close(fig_s)
    print(f"[Saved] {out_score_map}")

    if di_indices is not None:
        idx1_img = di_indices[:, 0].reshape(ny, nx)
        fig_i = plt.figure(figsize=(10, 8))
        ax_i = fig_i.add_subplot(111)
        im_i = ax_i.imshow(idx1_img)
        ax_i.set_title("DI top-1 dictionary index map")
        ax_i.axis("off")
        fig_i.colorbar(im_i, ax=ax_i, fraction=0.046, pad=0.04)
        fig_i.tight_layout()
        out_idx_map = OUT_DIR / "di_top1_dict_idx_map.png"
        fig_i.savefig(out_idx_map, dpi=300, bbox_inches="tight")
        plt.close(fig_i)
        print(f"[Saved] {out_idx_map}")

    print("Done.")


if __name__ == "__main__":
    main()
