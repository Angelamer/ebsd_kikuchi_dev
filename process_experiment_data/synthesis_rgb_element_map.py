#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build and save an RGB synthetic element map from a CSV of (x, y, elem...) with ROI selection.

CSV requirements:
  - Must contain columns: 'x', 'y' (integer pixel indices), plus element columns (e.g., 'Fe','O','...').
  - Values are element contents (e.g., atomic% or wt%) — any non-negative scale works.

Outputs:
  - PNG image of the RGB map for the ROI.
  - NPZ file with arrays: rgb (H,W,3), r,g,b channels, mask (H,W) for pixels present, and metadata json.

Example:
  python synth_rgb_from_csv.py \\
      --csv path/to/elements.csv \\
      --out out_dir \\
      --x-range 250 300 --y-range 30 70 \\
      --r Fe --g O --b Ti \\
      --norm per_channel_roi

Normalization modes:
  - per_channel_roi: min-max each chosen channel over ROI (robust, default)
  - per_channel_all: min-max over whole CSV
  - joint_roi: one min-max over the sum of three channels (ROI)
  - none: no normalization (expects data already 0..1)

Missing pixels:
  - Pixels not present in the CSV remain black (0,0,0). Optionally you can enable nearest fill.

Author: you :)
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------- helpers ---------------------

def parse_args():
    ap = argparse.ArgumentParser(description="RGB synthetic element map from CSV + ROI")
    ap.add_argument("--csv", required=True, help="Input CSV with columns x,y and element columns")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--x-range", nargs=2, type=int, required=True, metavar=("X0","X1"),
                    help="Inclusive x-range (min max) of ROI in pixel indices")
    ap.add_argument("--y-range", nargs=2, type=int, required=True, metavar=("Y0","Y1"),
                    help="Inclusive y-range (min max) of ROI in pixel indices")
    ap.add_argument("--r", required=True, help="Column name to use as Red channel (e.g., Fe)")
    ap.add_argument("--g", required=True, help="Column name to use as Green channel (e.g., O)")
    ap.add_argument("--b", required=True, help="Column name to use as Blue channel (e.g., Ti)")
    ap.add_argument("--norm", default="per_channel_roi",
                    choices=["per_channel_roi", "per_channel_all", "joint_roi", "none"],
                    help="Normalization strategy for channels")
    ap.add_argument("--clip", action="store_true",
                    help="Clip negatives to 0 before normalization (recommended)")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="Gamma correction on normalized channels (1.0 = none)")
    ap.add_argument("--nearest-fill", action="store_true",
                    help="Fill missing pixels in ROI with nearest available sample (slow on huge grids)")
    ap.add_argument("--png-name", default=None, help="Custom output PNG filename (default auto)")
    ap.add_argument("--dpi", type=int, default=200, help="PNG DPI")
    return ap.parse_args()


def roi_mask_from_ranges(x, y, x_range, y_range):
    x0, x1 = min(x_range), max(x_range)
    y0, y1 = min(y_range), max(y_range)
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def minmax(arr, eps=1e-12):
    a = np.nanmin(arr)
    b = np.nanmax(arr)
    if not np.isfinite(a) or not np.isfinite(b) or abs(b - a) < eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - a) / (b - a)).astype(np.float32)


def apply_gamma(x, gamma):
    if gamma is None or abs(gamma - 1.0) < 1e-8:
        return x
    x = np.clip(x, 0.0, 1.0)
    return np.power(x, 1.0 / float(gamma)).astype(np.float32)


def to_grid(x_roi, y_roi, vals_roi, x_range, y_range, fill_value=np.nan):
    """Scatter 1D ROI samples onto a dense (H,W) grid in ROI bbox."""
    x0, x1 = min(x_range), max(x_range)
    y0, y1 = min(y_range), max(y_range)
    W = x1 - x0 + 1
    H = y1 - y0 + 1
    grid = np.full((H, W), fill_value, dtype=np.float32)
    mask = np.zeros((H, W), dtype=bool)
    xs = (x_roi - x0).astype(int)
    ys = (y_roi - y0).astype(int)
    grid[ys, xs] = vals_roi.astype(np.float32)
    mask[ys, xs] = True
    return grid, mask


def nearest_fill(grid, mask):
    """Fill NaNs in grid using nearest neighbor (very simple CPU version)."""
    if mask.all():
        return grid
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return grid
    coords = np.stack([ys, xs], axis=1)

    H, W = grid.shape
    filled = grid.copy()
    # brute-force nearest (O(HW * Npts)) — OK for typical ROIs; skip if huge
    for i in range(H):
        for j in range(W):
            if not mask[i, j]:
                d2 = (coords[:, 0] - i)**2 + (coords[:, 1] - j)**2
                k = np.argmin(d2)
                filled[i, j] = grid[coords[k, 0], coords[k, 1]]
    return filled


def save_png_rgb(out_png, rgb):
    rgb_8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    plt.figure(figsize=(max(3, rgb.shape[1] / 100), max(3, rgb.shape[0] / 100)))
    plt.imshow(rgb_8)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(out_png, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()


# --------------------- main ---------------------

def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Load CSV
    df = pd.read_csv(args.csv)
    required = {"x", "y", args.r, args.g, args.b}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    # Extract columns
    x_all = df["x"].to_numpy(dtype=int)
    y_all = df["y"].to_numpy(dtype=int)
    r_all = df[args.r].to_numpy(dtype=np.float32)
    g_all = df[args.g].to_numpy(dtype=np.float32)
    b_all = df[args.b].to_numpy(dtype=np.float32)

    if args.clip:
        r_all = np.clip(r_all, 0, None)
        g_all = np.clip(g_all, 0, None)
        b_all = np.clip(b_all, 0, None)

    # ROI select
    roi_mask = roi_mask_from_ranges(x_all, y_all, args.x_range, args.y_range)
    if roi_mask.sum() == 0:
        raise RuntimeError("ROI selection returned zero rows. Check ranges and coordinates.")
    x_roi, y_roi = x_all[roi_mask], y_all[roi_mask]
    r_roi, g_roi, b_roi = r_all[roi_mask], g_all[roi_mask], b_all[roi_mask]

    # Normalization
    if args.norm == "per_channel_roi":
        r_n = minmax(r_roi); g_n = minmax(g_roi); b_n = minmax(b_roi)
    elif args.norm == "per_channel_all":
        r_n = (r_roi - np.nanmin(r_all)) / max(1e-12, (np.nanmax(r_all) - np.nanmin(r_all)))
        g_n = (g_roi - np.nanmin(g_all)) / max(1e-12, (np.nanmax(g_all) - np.nanmin(g_all)))
        b_n = (b_roi - np.nanmin(b_all)) / max(1e-12, (np.nanmax(b_all) - np.nanmin(b_all)))
        r_n = r_n.astype(np.float32); g_n = g_n.astype(np.float32); b_n = b_n.astype(np.float32)
    elif args.norm == "joint_roi":
        s = r_roi + g_roi + b_roi
        s_n = minmax(s)
        # distribute proportionally (avoid division by 0)
        denom = np.where((r_roi + g_roi + b_roi) > 0, (r_roi + g_roi + b_roi), 1.0)
        r_n = s_n * (r_roi / denom)
        g_n = s_n * (g_roi / denom)
        b_n = s_n * (b_roi / denom)
        # re-minmax each to keep in [0,1]
        r_n = np.clip(r_n, 0, None); g_n = np.clip(g_n, 0, None); b_n = np.clip(b_n, 0, None)
        r_n = minmax(r_n); g_n = minmax(g_n); b_n = minmax(b_n)
    elif args.norm == "none":
        r_n, g_n, b_n = r_roi.astype(np.float32), g_roi.astype(np.float32), b_roi.astype(np.float32)
        # naive clamp to [0,1] if they happen to be percentages
        r_n = np.clip(r_n, 0, 1); g_n = np.clip(g_n, 0, 1); b_n = np.clip(b_n, 0, 1)
    else:
        raise ValueError(f"Unknown norm: {args.norm}")

    # Gamma
    r_n = apply_gamma(r_n, args.gamma)
    g_n = apply_gamma(g_n, args.gamma)
    b_n = apply_gamma(b_n, args.gamma)

    # Scatter to ROI grid
    R, mask = to_grid(x_roi, y_roi, r_n, args.x_range, args.y_range)
    G, _    = to_grid(x_roi, y_roi, g_n, args.x_range, args.y_range)
    B, _    = to_grid(x_roi, y_roi, b_n, args.x_range, args.y_range)

    if args.nearest_fill:
        R = nearest_fill(R, mask)
        G = nearest_fill(G, mask)
        B = nearest_fill(B, mask)
    else:
        # replace NaNs with 0 (black) if any
        R = np.nan_to_num(R, nan=0.0); G = np.nan_to_num(G, nan=0.0); B = np.nan_to_num(B, nan=0.0)

    rgb = np.stack([R, G, B], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0).astype(np.float32)

    # Save outputs
    x0, x1 = min(args.x_range), max(args.x_range)
    y0, y1 = min(args.y_range), max(args.y_range)
    tag = f"rgb_{args.r}-{args.g}-{args.b}_x{x0}-{x1}_y{y0}-{y1}_{args.norm}_gamma{args.gamma:g}"
    out_png = os.path.join(args.out, (args.png_name if args.png_name else f"{tag}.png"))
    out_npz = os.path.join(args.out, f"{tag}.npz")
    out_meta = os.path.join(args.out, f"{tag}.json")

    save_png_rgb(out_png, rgb)
    np.savez_compressed(out_npz,
                        rgb=rgb, R=R, G=G, B=B,
                        mask=mask.astype(np.uint8),
                        x_range=np.array([x0, x1], dtype=int),
                        y_range=np.array([y0, y1], dtype=int),
                        r_name=np.array(args.r),
                        g_name=np.array(args.g),
                        b_name=np.array(args.b),
                        norm=np.array(args.norm))

    meta = {
        "csv": args.csv,
        "out_png": out_png,
        "x_range": [x0, x1],
        "y_range": [y0, y1],
        "channels": {"R": args.r, "G": args.g, "B": args.b},
        "norm": args.norm,
        "clip_nonneg": bool(args.clip),
        "gamma": float(args.gamma),
        "nearest_fill": bool(args.nearest_fill),
        "roi_pixels": int(mask.size),
        "present_pixels": int(mask.sum()),
    }
    with open(out_meta, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[SAVE] PNG: {out_png}")
    print(f"[SAVE] NPZ: {out_npz}")
    print(f"[SAVE] META: {out_meta}")
    print(f"[INFO] ROI size: H={rgb.shape[0]} W={rgb.shape[1]} present={mask.sum()}/{mask.size}")


if __name__ == "__main__":
    main()