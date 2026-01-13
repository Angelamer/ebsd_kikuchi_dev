#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute grain-size distribution from EBSD-like CSV data (with phase + Euler angles)
using orientation symmetry (via orix).

Input CSV must contain:
    x_indice, y_indice, phase_id, eul1, eul2, eul3

Output:
    - PDF vector histogram of equivalent circular diameters
    - Area-weighted mean grain size
    - (optional) CSV with per-grain diameter and area
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import deque

# --- orix for symmetry-aware misorientation ---
from orix.quaternion import Rotation, Orientation
from orix.quaternion.symmetry import get_point_group

def weighted_median(values, weights=None):
    """
    Weighted median (50th percentile). If weights is None -> regular median.
    values, weights: 1D arrays, non-negative weights.
    """
    v = np.asarray(values, float)
    if weights is None:
        return float(np.median(v)) if v.size else np.nan
    w = np.asarray(weights, float)
    if v.size == 0 or w.size == 0:
        return np.nan
    order = np.argsort(v)
    v_sorted = v[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    idx = np.searchsorted(cdf, 0.5)
    idx = min(idx, len(v_sorted)-1)
    return float(v_sorted[idx])

# =========================
# 1) Build orientation grid
# =========================
def build_orientation_grid_from_csv(df, x_col="x_indice", y_col="y_indice"):
    """
    Build a regular 2D grid of Orientation objects (ny×nx)
    and corresponding phase map from a CSV containing pixel indices.

    Missing or unindexed pixels are set to None.
    """
    xs = df[x_col].to_numpy(int)
    ys = df[y_col].to_numpy(int)
    W = int(xs.max()) + 1
    H = int(ys.max()) + 1

    phase_2d = np.full((H, W), -1, dtype=int)
    ori_map  = np.empty((H, W), dtype=object)

    # Define phase → symmetry mapping
    phase_symmetry_dict = {
        1: get_point_group(229),  # Iron (bcc)
        3: get_point_group(167),  # Hematite
        4: get_point_group(227),  # Magnetite
        5: get_point_group(225),  # Wuestite
    }

    # Fill in data
    for _, row in df.iterrows():
        x, y = int(row[x_col]), int(row[y_col])
        pid = int(row["phase_id"])
        eul = (float(row["eul1"]), float(row["eul2"]), float(row["eul3"]))

        phase_2d[y, x] = pid
        if pid == -1 or any(np.isnan(v) for v in eul):
            ori_map[y, x] = None
        else:
            sym = phase_symmetry_dict.get(pid, get_point_group(225))  # default cubic
            R = Rotation.from_euler(eul, degrees=True)  # Bunge ZXZ convention
            ori_map[y, x] = Orientation(R, symmetry=sym)

    return ori_map, phase_2d


# ==========================================
# 2) Misorientation angle with symmetry (°)
# ==========================================
def disorientation_deg(o1: Orientation, o2: Orientation) -> float:
    """
    Return smallest disorientation angle (in degrees) between two orix Orientation objects,
    considering symmetry when available. Works across different orix versions.
    """
    if (o1 is None) or (o2 is None):
        return float("inf")

    # 1) Preferred in recent orix: angle_with (considers symmetry)
    if hasattr(o1, "angle_with"):
        ang = o1.angle_with(o2, degrees=True)  # may return scalar/array-like
        return float(np.asarray(ang).ravel()[0])

    # Fallback (no symmetry reduction): angle of relative rotation
    #    Note: this ignores crystal symmetry; use only as a last resort.
    #    Depending on orix version the attribute may be `.rotation` or `.rot`.
    R1 = getattr(o1, "rotation", getattr(o1, "rot", None))
    R2 = getattr(o2, "rotation", getattr(o2, "rot", None))
    if (R1 is None) or (R2 is None):
        return float("inf")
    rel = R1 * R2.inverse()
    ang = np.asarray(rel.angle)  # radians
    return float(np.degrees(np.asarray(ang)).ravel()[0])

# ======================================
# 3) Grain segmentation by disorientation
# ======================================
def segment_grains(ori_map, phase_2d, deg_threshold=2.0, connectivity=4):
    """
    Flood-fill segmentation based on:
      - same phase
      - disorientation angle <= threshold

    Returns a grain_id map (H,W), starting from 1; 0 = unassigned.
    """
    H, W = phase_2d.shape
    grain_id = np.zeros((H, W), dtype=np.int32)
    curr_id = 0

    if connectivity == 8:
        neigh = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    else:
        neigh = [(-1,0),(1,0),(0,-1),(0,1)]

    for y in range(H):
        for x in range(W):
            if phase_2d[y, x] == -1 or ori_map[y, x] is None:
                continue
            if grain_id[y, x] != 0:
                continue

            curr_id += 1
            q = deque()
            q.append((y, x))
            grain_id[y, x] = curr_id
            pid_seed = phase_2d[y, x]
            o_seed   = ori_map[y, x]

            while q:
                yy, xx = q.popleft()
                for dy, dx in neigh:
                    y2, x2 = yy + dy, xx + dx
                    if not (0 <= y2 < H and 0 <= x2 < W):
                        continue
                    if grain_id[y2, x2] != 0:
                        continue
                    if phase_2d[y2, x2] != pid_seed:
                        continue
                    o2 = ori_map[y2, x2]
                    if o2 is None:
                        continue
                    ang = disorientation_deg(o_seed, o2)
                    if ang <= deg_threshold:
                        grain_id[y2, x2] = curr_id
                        q.append((y2, x2))

    return grain_id


# =================================
# 4) Grain diameter and statistics
# =================================
def grain_stats(grain_id, pixel_size_um=1.0, min_pixels=1):
    """
    Compute equivalent circular diameters (ECD) for each grain.
    Returns (diam_um, area_um2, ids)
    """
    valid = grain_id > 0
    if not np.any(valid):
        return np.array([]), np.array([]), np.array([])

    ids, counts = np.unique(grain_id[valid], return_counts=True)
    keep = counts >= min_pixels
    ids, counts = ids[keep], counts[keep]

    area_px = counts.astype(float)
    area_um2 = area_px * (pixel_size_um ** 2)
    diam_um = 2.0 * np.sqrt(area_um2 / np.pi)  # Equivalent circular diameter

    return diam_um, area_um2, ids


def area_weighted_mean_diameter(diam_um, area_um2):
    """Area-weighted mean grain size."""
    if len(diam_um) == 0:
        return np.nan
    return float(np.sum(area_um2 * diam_um) / np.sum(area_um2))


# =================
# 5) Main function
# =================
def main():
    ap = argparse.ArgumentParser(
        description="Compute grain-size (ECD) distribution using symmetry-aware disorientation (orix)."
    )
    ap.add_argument("csv", help="Input CSV with columns: x_indice, y_indice, phase_id, eul1, eul2, eul3")
    ap.add_argument("--deg-threshold", type=float, default=2.0,
                    help="Disorientation threshold in degrees (default: 2.0)")
    ap.add_argument("--connectivity", type=int, choices=[4, 8], default=4,
                    help="Neighborhood connectivity (4 or 8). Default: 4")
    ap.add_argument("--pixel-size-um", type=float, default=1.0,
                    help="Pixel size (µm) to convert ECD to micrometers. Default: 1.0")
    ap.add_argument("--min-pixels", type=int, default=1,
                    help="Minimum grain area (in pixels) to keep (denoise). Default: 1")
    ap.add_argument("--nbins", type=int, default=20, help="Number of histogram bins. Default: 20")
    ap.add_argument("--out", default="grain_diameter_fraction.pdf",
                    help="Output figure (PDF, vector graphics). Default: grain_diameter_fraction.pdf")
    ap.add_argument("--export-csv", default=None,
                    help="Optional: export per-grain ECD to a CSV file.")
    args = ap.parse_args()

    # 1) Read CSV and build orientation map
    df = pd.read_csv(args.csv)
    ori_map, phase_2d = build_orientation_grid_from_csv(df)

    # 2) Segment grains
    print(f"[info] Segmenting with threshold={args.deg_threshold}°, connectivity={args.connectivity} ...")
    grain_id = segment_grains(
        ori_map, phase_2d,
        deg_threshold=args.deg_threshold,
        connectivity=args.connectivity
    )

    # 3) Compute grain diameters
    diam_um, area_um2, ids = grain_stats(
        grain_id,
        pixel_size_um=args.pixel_size_um,
        min_pixels=args.min_pixels
    )
    aw_mean = area_weighted_mean_diameter(diam_um, area_um2)
    num_mean  = float(np.mean(diam_um)) if len(diam_um) else np.nan 
    # number-weighted (unweighted) median
    # num_median = np.median(diam_um) if len(diam_um) else np.nan
    # # area-weighted median (by cumulative area)
    # aw_median  = weighted_median(diam_um, weights=area_um2)
    # 4) Plot fraction distribution (PDF)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    ax.hist(
        diam_um,
        bins=args.nbins,
        weights=np.ones_like(diam_um) / max(len(diam_um), 1) * 100,
        alpha=0.85,
        edgecolor="black"
    )
    ax.set_xlabel("Grain diameter (µm)")
    ax.set_ylabel("Percent (%)")
    ax.grid(alpha=0.25)
    
    ymax = ax.get_ylim()[1]

    ax.axvline(num_mean, linestyle=":",  linewidth=1.6, color="C2", label=f"Number mean = {num_mean:.2f} µm")
    ax.axvline(aw_mean,   linestyle="--", linewidth=1.6, color="C1", label=f"Area-wtd mean = {aw_mean:.2f} µm")
    # ax.axvline(num_median, linestyle="-.", linewidth=1.4, color="C2", label=f"Number median = {num_median:.2f} µm")
    # ax.axvline(aw_median,  linestyle=":",  linewidth=1.8, color="C3", label=f"Area-wtd median = {aw_median:.2f} µm")

    ax.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out)  # PDF = vector
    plt.close(fig)

    # 5) Optional export
    if args.export_csv:
        out_df = pd.DataFrame({"grain_id": ids, "ecd_um": diam_um, "area_um2": area_um2})
        os.makedirs(os.path.dirname(args.export_csv) or ".", exist_ok=True)
        out_df.to_csv(args.export_csv, index=False)

    print(f"[done] Grains kept: {len(ids)} (min_pixels={args.min_pixels})")
    print(f"[done] Area-weighted mean ECD: {aw_mean:.4f} µm")
    # print(f"[done] Number median ECD: {num_median:.4f} µm")
    # print(f"[done] Area-weighted median ECD: {aw_median:.4f} µm")
    print(f"[done] Figure saved: {args.out}")
    if args.export_csv:
        print(f"[done] Grain table saved: {args.export_csv}")


if __name__ == "__main__":
    main()
