#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, re, json, math, argparse
import numpy as np
from math import ceil
import matplotlib.pyplot as plt
from apply_journal_style import apply_journal_style
import matplotlib.ticker as mticker
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

def to_float_safe(x):
    try:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return np.nan
        return float(x)
    except Exception:
        return np.nan

def find_partition_dirs(root):
    """Return [(N, path_to_partitions_N), ...] sorted by N."""
    out = []
    for name in os.listdir(root):
        if not name.startswith("partitions_"):
            continue
        m = re.match(r"partitions_(\d+)$", name)
        if not m: 
            continue
        n = int(m.group(1))
        out.append((n, os.path.join(root, name)))
    return sorted(out, key=lambda x: x[0])

def load_summary_for_partition(dir_path, n):
    """Load partitions_<n>/summary_partitions_<n>.json if exists."""
    path = os.path.join(dir_path, f"summary_partitions_{n}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

def load_subsection_nmis(dir_path):
    """Scan partitions_* folder for n*_sub*.json and collect 'nmi' values."""
    nmis = []
    for fname in os.listdir(dir_path):
        if not (fname.endswith(".json") and fname.startswith("n")):
            continue
        # expect names like n9_sub00.json etc.
        fpath = os.path.join(dir_path, fname)
        try:
            with open(fpath, "r") as jf:
                d = json.load(jf)
            if "nmi" in d:
                nmis.append(to_float_safe(d["nmi"]))
        except Exception:
            pass
    return np.array(nmis, dtype=float) if nmis else np.array([], dtype=float)

def main():
    ap = argparse.ArgumentParser(
        description="Plot mean NMI vs partitions (with min/max band) and mean PCA-k bars from a root results folder."
    )
    ap.add_argument("root", help="Root folder containing partitions_* subfolders (e.g. roi_partition_results_final/)")
    ap.add_argument("--out", default="mean_nmi_and_mean_pca_k.pdf",
                    help="Output figure path (pdf/png/svg). Default: mean_nmi_and_mean_pca_k.pdf")
    args = ap.parse_args()

    apply_journal_style()

    parts_dirs = find_partition_dirs(args.root)
    if not parts_dirs:
        raise SystemExit(f"No partitions_* folders found under: {args.root}")

    parts, mean_nmi, mean_pca_k, nmi_min, nmi_max = [], [], [], [], []

    for n, d in parts_dirs:
        summ = load_summary_for_partition(d, n)
        if summ is None:
            print(f"[WARN] Missing summary_partitions_{n}.json in {d}")
            continue

        parts.append(n)
        mean_nmi.append(to_float_safe(summ.get("mean_nmi")))
        mean_pca_k.append(to_float_safe(summ.get("mean_pca_k")))

        # collect per-subsection NMI range (if n*_sub*.json exist)
        nmis = load_subsection_nmis(d)
        if nmis.size:
            nmi_min.append(np.nanmin(nmis))
            nmi_max.append(np.nanmax(nmis))
        else:
            nmi_min.append(np.nan)
            nmi_max.append(np.nan)

    if not parts:
        raise SystemExit("No valid summaries loaded.")

    parts = np.array(parts, int)
    order = np.argsort(parts)
    parts = parts[order]
    mean_nmi = np.array(mean_nmi, float)[order]
    mean_pca_k = np.array(mean_pca_k, float)[order]
    nmi_min = np.array(nmi_min, float)[order]
    nmi_max = np.array(nmi_max, float)[order]

    # --- presentation params ---
    LABEL_FS = 12  # axis-label font size
    TICK_FS  = 10  # tick-label font size
    LEGEND_FS = 10

    # pick coordinated colors
    c_left  = "#1f77b4"  # blue for NMI (left axis)
    c_right = "#d62728"  # red  for mean PCA-k (right axis)

    # bar width (nice spacing)
    if len(parts) > 1:
        diffs = np.diff(parts)
        barw = 0.7 * np.min(diffs)
    else:
        barw = 0.7

    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=600)

    # --- Left axis: mean NMI (line) + range band ---
    ln1, = ax1.plot(parts, mean_nmi, color=c_left, marker="o", lw=2.0, ms=5,
                    label="Mean NMI")
    ax1.fill_between(parts, nmi_min, nmi_max, color=c_left, alpha=0.18,
                    label="NMI range")

    ax1.set_xlabel("Partitions (m×m)", fontsize=LABEL_FS)
    ax1.set_ylabel("NMI (PCA vs cNMF)", fontsize=LABEL_FS, color=c_left)
    ax1.tick_params(axis="both", labelsize=TICK_FS)
    ax1.tick_params(axis="y", colors=c_left)
    ax1.yaxis.label.set_color(c_left)

    # --- Right axis: mean PCA-k as bars ---
    ax2 = ax1.twinx()
    bars = ax2.bar(parts, mean_pca_k, width=barw,
                color=c_right, edgecolor=c_right, alpha=0.35, linewidth=0.6,
                label="Mean PCA k")

    ax2.set_ylabel("Mean PCA k", fontsize=LABEL_FS, color=c_right)
    ax2.tick_params(axis="y", colors=c_right, labelsize=TICK_FS)
    ax2.yaxis.label.set_color(c_right)

    # x ticks as integers
    # target = 4
    # n = len(parts)
    # stride = max(1, ceil(n / target))
    # tick_idx = np.arange(0, n, stride)

    # ax1.set_xticks(parts[tick_idx])
    # def n_to_mm(n):
    #     m = int(round(np.sqrt(n)))
    #     return f"{m}×{m}"

    # ax1.set_xticklabels([n_to_mm(int(v)) for v in parts[tick_idx]], fontsize=10)

    # ax1.xaxis.set_major_locator(mticker.MaxNLocator(nbins=target, integer=True))
    # ax1.set_xticklabels([n_to_mm(int(v)) for v in ax1.get_xticks()], fontsize=10)
    # ---- Fixed numeric ticks on X axis: 0, 200, 400, 600, 800 ...
    x0, x1, step = 0, 900, 100
    ax1.set_xticks(np.arange(x0, x1 + step, step))
    pad = 0.03 * (x1 - x0)          # 3% padding each side
    ax1.set_xlim(x0 - pad, x1 + pad)
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%d'))
    ax1.tick_params(axis='x', labelsize=10) 

    # --- Legend (combined) ---
    handles = [ln1, bars]
    labels  = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper right", fontsize=LEGEND_FS, frameon=True)

    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"[OK] Saved: {args.out}")

if __name__ == "__main__":
    main()

