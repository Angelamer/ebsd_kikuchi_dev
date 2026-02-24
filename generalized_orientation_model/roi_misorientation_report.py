from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config_loader import load_config

# =========================
# Config
# =========================
CFG = load_config()
PATH_CFG = CFG.get("paths", {})
FILE_CFG = CFG.get("files", {})
SCRIPT_CFG = CFG.get("roi_misorientation_report", {})

OUT_ROOT = Path(PATH_CFG.get("out_root", "simulated_sampling_nickel_t3"))
OUT_DIR = OUT_ROOT / "experimental_results"

CSV_PATH = OUT_DIR / FILE_CFG.get("di_with_umap_csv", "di_results_with_umap.csv")

# Must match your run settings
RUN_ID = SCRIPT_CFG.get("run_id", "umap_simonly_run1")
ROI_XRANGE = tuple(SCRIPT_CFG.get("roi", {}).get("x", [0, 74]))
ROI_YRANGE = tuple(SCRIPT_CFG.get("roi", {}).get("y", [0, 54]))

# Plot settings
BINS = SCRIPT_CFG.get("bins", 60)

# =========================
# Main
# =========================
def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing CSV: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    col_mis = f"{RUN_ID}_mis_umap_vs_di_deg"
    if col_mis not in df.columns:
        raise ValueError(f"Column not found: {col_mis}")

    # ROI mask (inclusive)
    x0, x1 = ROI_XRANGE
    y0, y1 = ROI_YRANGE
    m_roi = (
        (df["x"].astype(int) >= x0) & (df["x"].astype(int) <= x1) &
        (df["y"].astype(int) >= y0) & (df["y"].astype(int) <= y1)
    )

    roi = df.loc[m_roi, ["x", "y", col_mis]].copy()
    roi_valid = roi[np.isfinite(roi[col_mis].to_numpy())]

    if len(roi) == 0:
        raise RuntimeError("ROI selection returned 0 rows. Check ROI_XRANGE / ROI_YRANGE.")
    if len(roi_valid) == 0:
        raise RuntimeError("ROI has no valid misorientation values (all NaN).")

    mis = roi_valid[col_mis].to_numpy(np.float32)

    # -------------------------
    # Stats
    # -------------------------
    mean_mis = float(np.mean(mis))
    median_mis = float(np.median(mis))
    p90 = float(np.quantile(mis, 0.90))
    p95 = float(np.quantile(mis, 0.95))
    print(f"[ROI] n_total={len(roi)}, n_valid={len(roi_valid)}")
    print(f"[ROI] mean={mean_mis:.3f} deg, median={median_mis:.3f} deg, p90={p90:.3f}, p95={p95:.3f}")

    # -------------------------
    # Histogram
    # -------------------------
    out_hist = OUT_DIR / f"{RUN_ID}_roi_misorientation_hist_x{x0}-{x1}_y{y0}-{y1}.png"
    fig = plt.figure(figsize=(7.5, 5.5))
    ax = fig.add_subplot(111)
    ax.hist(mis, bins=BINS)
    ax.set_title(f"ROI misorientation distribution (UMAP vs DI)\n{RUN_ID}  ROI x=[{x0},{x1}] y=[{y0},{y1}]")
    ax.set_xlabel("misorientation (deg)")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_hist, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_hist}")

    # -------------------------
    # Spatial map (ROI)
    # -------------------------
    roi_w = (x1 - x0 + 1)
    roi_h = (y1 - y0 + 1)

    # Build grid (y,x) for imshow
    grid = np.full((roi_h, roi_w), np.nan, dtype=np.float32)

    for _, r in roi_valid.iterrows():
        x = int(r["x"])
        y = int(r["y"])
        grid[y - y0, x - x0] = float(r[col_mis])

    out_map = OUT_DIR / f"{RUN_ID}_roi_misorientation_map_x{x0}-{x1}_y{y0}-{y1}.png"
    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111)
    im = ax2.imshow(grid)  # default colormap
    ax2.set_title(f"ROI misorientation map (deg): UMAP vs DI\n{RUN_ID}  ROI x=[{x0},{x1}] y=[{y0},{y1}]")
    ax2.set_xlabel("x (ROI local index)")
    ax2.set_ylabel("y (ROI local index)")
    cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("deg")
    fig2.tight_layout()
    fig2.savefig(out_map, dpi=300, bbox_inches="tight")
    plt.close(fig2)
    print(f"[Saved] {out_map}")

    # -------------------------
    # Save a tiny summary txt
    # -------------------------
    out_txt = OUT_DIR / f"{RUN_ID}_roi_misorientation_summary.txt"
    with open(out_txt, "w") as f:
        f.write(f"RUN_ID: {RUN_ID}\n")
        f.write(f"ROI_XRANGE: {ROI_XRANGE}\n")
        f.write(f"ROI_YRANGE: {ROI_YRANGE}\n")
        f.write(f"n_total: {len(roi)}\n")
        f.write(f"n_valid: {len(roi_valid)}\n")
        f.write(f"mean_deg: {mean_mis:.6f}\n")
        f.write(f"median_deg: {median_mis:.6f}\n")
        f.write(f"p90_deg: {p90:.6f}\n")
        f.write(f"p95_deg: {p95:.6f}\n")
    print(f"[Saved] {out_txt}")

    print("Done.")

if __name__ == "__main__":
    main()
