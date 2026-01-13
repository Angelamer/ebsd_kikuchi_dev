import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from orix.quaternion import Orientation, Rotation
from orix.quaternion.symmetry import get_point_group
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm

import os

def add_indices_to_dataframe(df, x_col="x", y_col="y", round_decimals=6):
    """
    Given a DataFrame with float x,y scan coordinates,
    compute integer indices (x_indice, y_indice) by ranking unique coordinate values,
    insert them after x,y columns, and return a new DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing x,y coordinates
        x_col (str): Column name for x coordinates
        y_col (str): Column name for y coordinates
        round_decimals (int): Rounding precision before ranking floats

    Returns:
        df_out (pd.DataFrame): DataFrame with new x_indice, y_indice
    """
    # Round coords to mitigate float jitter
    x_rounded = df[x_col].round(round_decimals)
    y_rounded = df[y_col].round(round_decimals)

    # Unique sorted levels → index mapping
    x_levels = np.sort(x_rounded.unique())
    y_levels = np.sort(y_rounded.unique())
    x_map = {v: i for i, v in enumerate(x_levels)}
    y_map = {v: i for i, v in enumerate(y_levels)}

    # Apply mapping
    df = df.copy()
    df["x_indice"] = x_rounded.map(x_map).astype(int)
    df["y_indice"] = y_rounded.map(y_map).astype(int)

    # Reorder columns: put x_indice after x, y_indice after y
    cols = []
    for c in df.columns:
        cols.append(c)
        if c == x_col:
            cols.append("x_indice")
        if c == y_col:
            cols.append("y_indice")
    # Ensure no duplicates
    cols = [c for i, c in enumerate(cols) if c not in cols[:i]]
    df_out = df[cols]

    print("x range:", df_out['x_indice'].min(), "→", df_out['x_indice'].max(),
          "n unique:", df_out['x_indice'].nunique())
    print("y range:", df_out['y_indice'].min(), "→", df_out['y_indice'].max(),
          "n unique:", df_out['y_indice'].nunique())
    
    return df_out


def plot_phase_map_roi(
    df,
    roi_x=None,                  # tuple (xmin, xmax) in index space, inclusive
    roi_y=None,                  # tuple (ymin, ymax) in index space, inclusive
    phase_colors=None,           # dict {phase_id: [r,g,b]} in 0..1
    phase_labels=None,           # dict {phase_id: "name"}
    figsize=(12, 9),
    show_legend=True,
    save_path=None,               # e.g. "phase_map_roi.svg" / ".pdf" / ".png"
    dpi=300,
    include_minus1_in_legend=True, 
    minus1_label="Not indexed",
):
    """
    Plot a phase map from integer-indexed EBSD dataframe, optionally cropped to a ROI.

    The dataframe must contain at least: 'x_indice', 'y_indice', 'phase_id'.
    If 'eul1','eul2','eul3' exist, Euler angle grids are also constructed and returned.

    Args
    ----
    df : pandas.DataFrame
        Must include columns: x_indice (int), y_indice (int), phase_id (int).
        Optional columns: eul1, eul2, eul3 (floats).
    roi_x : tuple(int, int) or None
        Inclusive x-index range (xmin, xmax). If None, uses full [0 .. max_x].
    roi_y : tuple(int, int) or None
        Inclusive y-index range (ymin, ymax). If None, uses full [0 .. max_y].
    phase_colors : dict or None
        Mapping {phase_id: [r,g,b]} in 0..1. Unspecified phase_ids default to light gray.
    phase_labels : dict or None
        Mapping {phase_id: "label"} for legend. Unspecified get str(phase_id).
    figsize : tuple
        Matplotlib figure size.
    show_legend : bool
        Whether to draw the legend.
    save_path : str or None
        If provided, saves the figure (supports vector formats like .svg/.pdf).
    """
    if not {"x_indice", "y_indice", "phase_id"}.issubset(df.columns):
        raise ValueError("df must contain 'x_indice', 'y_indice', 'phase_id' columns.")

    x_idx = df["x_indice"].to_numpy(dtype=int)
    y_idx = df["y_indice"].to_numpy(dtype=int)
    pid   = df["phase_id"].to_numpy()

    max_x = int(x_idx.max())
    max_y = int(y_idx.max())

    # Full grid
    phase_grid = np.full((max_y + 1, max_x + 1), fill_value=-1, dtype=int)
    phase_grid[y_idx, x_idx] = pid

    # ROI handling
    if roi_x is None:
        roi_x = (0, max_x)
    if roi_y is None:
        roi_y = (0, max_y)

    xmin, xmax = map(int, roi_x)
    ymin, ymax = map(int, roi_y)
    xmin = max(0, xmin); xmax = min(max_x, xmax)
    ymin = max(0, ymin); ymax = min(max_y, ymax)
    if xmin > xmax or ymin > ymax:
        raise ValueError("Invalid ROI ranges after clipping to grid bounds.")

    roi_phase_id = phase_grid[ymin:ymax, xmin:xmax]

    # Colors
    present_pids = np.unique(roi_phase_id)
    if phase_colors is None:
        phase_colors = {-1: [1, 1, 1]}  # white for not indexed
    for p in present_pids:
        if p not in phase_colors:
            phase_colors[p] = [0.8, 0.8, 0.8]

    # Build RGB image
    rgb = np.zeros(roi_phase_id.shape + (3,), dtype=float)
    for p in present_pids:
        rgb[roi_phase_id == p] = phase_colors[p]

    # Plot
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.imshow(rgb, origin="upper")
    ax.axis("off")

    if show_legend:
        legend_pids = [p for p in present_pids if p != -1]
        legend_pids.sort()
        if include_minus1_in_legend and (-1 in present_pids):
            legend_pids.append(-1)
        patches = []
        for p in legend_pids:
            if p == -1:
                label = minus1_label
            else:
                label = phase_labels.get(p, str(p)) if phase_labels else str(p)
            patches.append(mpatches.Patch(color=phase_colors[p], label=label))
        if patches:
            leg = ax.legend(
                handles=patches,
                loc="upper right",
                bbox_to_anchor=(1, 1),
                borderaxespad=0.0,
                frameon=True,
                fontsize=10,
                handlelength=1.4,
                labelspacing=0.3,
            )
            fr = leg.get_frame()
            fr.set_facecolor("white")
            fr.set_alpha(1.0)
            fr.set_edgecolor("#D0D0D0")
            fr.set_linewidth(0.8)
    
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

def mark_phase_boundaries_and_plot(
    df: pd.DataFrame,
    roi_xrange=None,          # e.g. (xmin, xmax), inclusive indices; None = full range
    roi_yrange=None,          # e.g. (ymin, ymax), inclusive indices; None = full range
    phase_colors=None,        # dict {phase_id: [r,g,b]} in 0..1
    phase_labels=None,        # dict {phase_id: "label"} for legend. Unspecified IDs → str(phase_id)
    figsize=(10, 8),          # figure size (width, height)
    show_legend=True
):
    """
    Add boundary masks to df and plot a phase map (optionally within an ROI).

    New columns added to df:
      - 'phase_boundary': True if among the 8-neighborhood there are >= 2 distinct non-(-1) phases.
      - 'points_on_the_border': True if (current_phase != -1), at least one neighbor == -1,
                                and all non-(-1) neighbors equal current_phase.

    Args:
        df (pd.DataFrame): Must contain columns ['x_indice','y_indice','phase_id'].
        roi_xrange (tuple[int,int] | None): (xmin, xmax) inclusive indices to display; None = full.
        roi_yrange (tuple[int,int] | None): (ymin, ymax) inclusive indices to display; None = full.
        phase_colors (dict|None): {phase_id: [r,g,b]} (0..1). If None, a small default is used.
        phase_labels (dict|None): {phase_id: "label"} for legend. Unspecified IDs → str(phase_id).
        figsize (tuple[float,float]): Figure size in inches (width, height).
        show_legend (bool): Whether to draw a legend.

    Returns:
        pd.DataFrame: same df with two new boolean columns.
    """
    required = {"x_indice", "y_indice", "phase_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")

    # ---- build dense grid (rows = y, cols = x); fill missing with -1 ----
    xs = df["x_indice"].to_numpy(int)
    ys = df["y_indice"].to_numpy(int)
    phases = df["phase_id"].to_numpy(int)

    nx = int(xs.max()) + 1
    ny = int(ys.max()) + 1

    phase_grid = np.full((ny, nx), -1, dtype=int)
    phase_grid[ys, xs] = phases  # fill known points

    # ---- compute masks over 8-neighborhood ----
    phase_boundary = np.zeros_like(phase_grid, dtype=bool)
    points_on_the_border = np.zeros_like(phase_grid, dtype=bool)

    # 8-connected neighbor offsets
    nbrs = [(-1,-1), (-1,0), (-1,1),
            ( 0,-1),         ( 0,1),
            ( 1,-1), ( 1,0), ( 1,1)]

    for i in range(ny):
        for j in range(nx):
            c = phase_grid[i, j]
            neighbor_vals = []
            has_unindexed_neighbor = False

            for di, dj in nbrs:
                ii, jj = i + di, j + dj
                if 0 <= ii < ny and 0 <= jj < nx:
                    v = phase_grid[ii, jj]
                    neighbor_vals.append(v)
                    if v == -1:
                        has_unindexed_neighbor = True

            # distinct non-(-1) phases around
            nonneg = [v for v in neighbor_vals if v != -1]
            distinct_nonneg = set(nonneg)

            # (1) boundary if ≥2 distinct non-(-1) phases around
            if len(distinct_nonneg) >= 2:
                phase_boundary[i, j] = True

            # (2) points_on_the_border: has at least one -1 neighbor,
            #     current phase is not -1, and all non-(-1) neighbors equal current phase.
            if c != -1 and has_unindexed_neighbor:
                if len(distinct_nonneg) == 0:
                    # neighbors are all -1 → treat as on-the-border too
                    points_on_the_border[i, j] = True
                else:
                    if len(distinct_nonneg) == 1 and (c in distinct_nonneg):
                        points_on_the_border[i, j] = True

    # ---- write back to df (index by y,x) ----
    df = df.copy()
    df["phase_boundary"] = phase_boundary[ys, xs]
    df["points_on_the_border"] = points_on_the_border[ys, xs]

    # ---- plotting ----
    if phase_colors is None:
        phase_colors = {
            -1: [1, 1, 1],        # unindexed -> white
             1: [0.94, 0.5, 0.5], # Iron bcc (old)
             3: [0.85, 0.65, 0.13], # Hematite
             4: [0.53, 0.81, 0.98], # Magnetite
             5: [0.0, 0.0, 0.55], # Wuestite
        }

    # ROI selection (indices are inclusive)
    if roi_xrange is None:
        xmin, xmax = 0, nx - 1
    else:
        xmin, xmax = int(roi_xrange[0]), int(roi_xrange[1])
        xmin = max(0, xmin); xmax = min(nx-1, xmax)

    if roi_yrange is None:
        ymin, ymax = 0, ny - 1
    else:
        ymin, ymax = int(roi_yrange[0]), int(roi_yrange[1])
        ymin = max(0, ymin); ymax = min(ny-1, ymax)

    roi_phase = phase_grid[ymin:ymax, xmin:xmax].copy()
    roi_boundary = phase_boundary[ymin:ymax, xmin:xmax]
    roi_borderpts = points_on_the_border[ymin:ymax, xmin:xmax]

    H, W = roi_phase.shape
    rgb = np.zeros((H, W, 3), dtype=float)
    for pid, rgb_val in phase_colors.items():
        mask = (roi_phase == pid)
        rgb[mask] = rgb_val

    # overlay: points_on_the_border (light gray), then boundaries (black) on top
    rgb[roi_borderpts] = [0.75, 0.75, 0.75]  # light gray
    rgb[roi_boundary] = [0.0, 0.0, 0.0]      # black

    plt.figure(figsize=figsize)
    plt.imshow(rgb, origin="upper")
    plt.axis("off")

    if show_legend:
        patches = []
        for pid, color in phase_colors.items():
            label = phase_labels[pid] if (phase_labels and pid in phase_labels) else str(pid)
            patches.append(mpatches.Patch(color=color, label=label))
        patches += [
            mpatches.Patch(color=[0.75, 0.75, 0.75], label="points_on_the_border"),
            mpatches.Patch(color=[0.0, 0.0, 0.0], label="phase_boundary"),
        ]
        plt.legend(
            handles=patches,
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            borderaxespad=0,
            fontsize=10,
            frameon=True
        )


    plt.show()

    return df


def compute_kam_gb_from_df(
    df,
    phase_symmetry_dict,
    ny,
    nx,
    kernel_radius: int = 1,
    kam_tolerance: float = 5.0,          # neighbors with mis < this (deg) contribute to KAM
    gb_thresholds=(1.0, 2.0, 5.0, 10.0), # misorientation (deg) above which a pixel is flagged as GB
    include_phase_boundaries: bool = True,
):
    """
    Compute KAM (kernel average misorientation), per-pixel maximum misorientation,
    and grain-boundary maps at one or more thresholds, on a regular ny×nx grid.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain columns:
        - 'phase_id'   : int phase identifier (use -1 for unindexed/background)
        - 'eul1','eul2','eul3' : Euler angles (degrees) per pixel.
        The data must be ordered such that `len(df) == ny * nx`, and row-major
        reshaping (ny, nx, ...) matches your grid layout (y rows, x columns).
    phase_symmetry_dict : dict[int, orix.quaternion.symmetry.Symmetry]
        Mapping {phase_id: Symmetry}. If a phase_id is missing, cubic (432) is used.
    ny, nx : int
        Grid height (rows, y) and width (cols, x).
    kernel_radius : int, default 1
        Neighborhood radius. When set to 1, this function uses 4-neighbors
        (up, down, left, right). For radius > 1, a square neighborhood is used.
    kam_tolerance : float, default 5.0
        Only neighbor misorientations <= this value (degrees) are averaged for KAM.
    gb_thresholds : iterable of float, default (1.0, 2.0, 5.0, 10.0)
        One or more GB thresholds (degrees). A pixel is marked True in a GB map
        if its *maximum* neighbor misorientation exceeds the given threshold.
    include_phase_boundaries : bool, default True
        If True, any neighbor belonging to a different phase causes the center
        pixel to be flagged as GB for *all* thresholds.

    Returns
    -------
    kam_map : np.ndarray, shape (ny, nx)
        KAM value per pixel (NaN where not computed).
    max_mis_map : np.ndarray, shape (ny, nx)
        Maximum neighbor misorientation (degrees) per pixel (NaN where missing).
    gb_maps : dict[float, np.ndarray]
        For each threshold T in `gb_thresholds`, a boolean array (ny, nx) where
        True marks grain-boundary pixels (max misorientation > T), optionally
        also including phase boundaries if `include_phase_boundaries=True`.
    result_df : pandas.DataFrame
        Copy of `df` plus:
        - 'KAM'
        - 'max_misorientation'
        - one boolean column per threshold, named 'GB_<T>' (e.g., 'GB_5' or 'GB_2.5').

    Notes
    -----
    * Background/unindexed pixels should have phase_id == -1; they are skipped.
    * Euler-to-rotation conversion uses `orix.quaternion.Rotation.from_euler`
      with degrees=True. Adjust if your convention differs.
    """
    total = len(df)
    if ny * nx != total:
        raise ValueError(f"Grid {ny}x{nx}={ny*nx}, but df has {total} rows.")

    # Prepare outputs
    kam_map = np.full((ny, nx), np.nan, dtype=float)
    max_mis_map = np.full((ny, nx), np.nan, dtype=float)
    gb_maps = {float(T): np.zeros((ny, nx), dtype=bool) for T in gb_thresholds}

    # Reshape core columns
    phase_2d = df["phase_id"].to_numpy().reshape(ny, nx)
    eul_2d = df[["eul1", "eul2", "eul3"]].to_numpy().reshape(ny, nx, 3)

    background_id = -1

    # Build Rotation objects (None for NaNs)
    rotations_2d = np.empty((ny, nx), dtype=object)
    for i in range(ny):
        for j in range(nx):
            ang = eul_2d[i, j]
            if not np.isnan(ang).any():
                # Adjust convention if needed (default here assumes degrees=True)
                rotations_2d[i, j] = Rotation.from_euler(ang, degrees=True)
            else:
                rotations_2d[i, j] = None

    # Neighborhood offsets
    offsets = []
    for di in range(-kernel_radius, kernel_radius + 1):
        for dj in range(-kernel_radius, kernel_radius + 1):
            if di == 0 and dj == 0:
                continue
            if kernel_radius == 1 and (abs(di) + abs(dj) != 1):
                # 4-neighbors when radius=1
                continue
            offsets.append((di, dj))

    # Main loop
    for i in range(ny):
        for j in range(nx):
            phase_c = phase_2d[i, j]
            rot_c = rotations_2d[i, j]
            if rot_c is None or phase_c == background_id:
                continue

            sym_c = phase_symmetry_dict.get(phase_c)
            ori_c = Orientation(rot_c, symmetry=sym_c)

            mis_list = []
            has_phase_boundary = False

            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if not (0 <= ni < ny and 0 <= nj < nx):
                    continue

                phase_n = phase_2d[ni, nj]
                rot_n = rotations_2d[ni, nj]
                if rot_n is None or phase_n == background_id:
                    # treat as missing / void — no misorientation added
                    continue

                if phase_n != phase_c:
                    has_phase_boundary = True
                    continue

                # same phase → compute misorientation
                sym_n = phase_symmetry_dict.get(phase_n)
                ori_n = Orientation(rot_n, symmetry=sym_n)
                mis = ori_c.angle_with(ori_n, degrees=True)
                # angle_with can return array-like; take scalar
                mis = float(np.atleast_1d(mis)[0])
                mis_list.append(mis)

            # KAM
            if mis_list:
                arr = np.asarray(mis_list, dtype=float)
                valid = arr[arr <= kam_tolerance]
                if valid.size > 0:
                    kam_map[i, j] = float(valid.mean())
                max_mis_map[i, j] = float(arr.max())

                # GB masks from max misorientation
                max_mis = float(arr.max())
                for T in gb_maps:
                    if max_mis > T:
                        gb_maps[T][i, j] = True

            # Optionally include phase boundaries in GB maps
            if include_phase_boundaries and has_phase_boundary:
                for T in gb_maps:
                    gb_maps[T][i, j] = True

    # Assemble result DataFrame
    result_df = df.copy()
    result_df["KAM"] = kam_map.ravel()
    result_df["max_misorientation"] = max_mis_map.ravel()
    for T, gmask in gb_maps.items():
        # Clean column name (GB_1 or GB_2.5)
        col = f"GB_{int(T)}" if float(T).is_integer() else f"GB_{T}"
        result_df[col] = gmask.ravel()

    return kam_map, max_mis_map, gb_maps, result_df


def plot_kam_with_overlays(
    df,
    ny: int,
    nx: int,
    *,
    roi_xrange=None,          # e.g. (xmin, xmax)
    roi_yrange=None,          # e.g. (ymin, ymax)
    overlays=("phase_boundary", "points_on_the_border",
              "GB_0.1", "GB_0.2", "GB_0.5", "GB_1", "GB_2", "GB_5", "GB_10"),
    overlay_styles=None,
    fill_overlays=False,
    figsize=(12, 8),
    vmax_percentile=95,
    show_legend=True,         #
    show_colorbar=True,       # 
    show_axes=True,           # 
    show_roi_box=True,        #
    save_path=None,
    dpi=300,
    add_scalebar: bool = False,
    field_width_um: float = 13.0, 
    scalebar_um: float = 1.0,
    scalebar_loc: str = "lower left",
):
    """
    Plot a KAM heatmap with optional ROI, overlays, and display controls.
    """

    # --------- build KAM 2D ----------
    if "KAM" not in df.columns:
        raise ValueError("DataFrame must contain a 'KAM' column.")
    kam_2d = df["KAM"].to_numpy().reshape(ny, nx)

    kam_cmap = LinearSegmentedColormap.from_list(
        'kam', [
            "#fff5f5", "#ffdada", "#ffbcbc", "#ff9b9b",
            "#ff7b7b", "#ff5c5c", "#e64545", "#cc3030", "#b21a1a"
        ]
    )

    # --------- ROI slicing ----------
    x0, x1 = 0, nx - 1
    y0, y1 = 0, ny - 1
    if roi_xrange is not None:
        x0 = max(0, int(roi_xrange[0]))
        x1 = min(nx - 1, int(roi_xrange[1]))
        if x1 < x0:
            raise ValueError("roi_xrange must satisfy xmin <= xmax.")
    if roi_yrange is not None:
        y0 = max(0, int(roi_yrange[0]))
        y1 = min(ny - 1, int(roi_yrange[1]))
        if y1 < y0:
            raise ValueError("roi_yrange must satisfy ymin <= ymax.")

    kam_roi = kam_2d[y0:y1, x0:x1]
    finite_vals = kam_roi[np.isfinite(kam_roi)]
    vmax_val = np.nanpercentile(finite_vals, vmax_percentile) if finite_vals.size > 0 else 1.0

    # --------- default overlay styles ----------
    default_styles = {
        "phase_boundary":       dict(color="#111111", linestyle="-",  linewidth=1.2, alpha=0.12),
        "points_on_the_border": dict(color="#6e6e6e", linestyle="--", linewidth=0.9, alpha=0.10),
        "GB_0.1":               dict(color="#17becf", linestyle=":",  linewidth=1.0, alpha=0.10),
        "GB_0.2":               dict(color="#8c564b", linestyle="-.", linewidth=1.0, alpha=0.10),
        "GB_0.5":               dict(color="#e377c2", linestyle="--", linewidth=1.0, alpha=0.10),
        "GB_1":                 dict(color="#1f77b4", linestyle="-",  linewidth=1.0, alpha=0.10),
        "GB_2":                 dict(color="#2ca02c", linestyle="--", linewidth=1.0, alpha=0.10),
        "GB_5":                 dict(color="#d62728", linestyle="-.", linewidth=1.2, alpha=0.10),
        "GB_10":                dict(color="#9467bd", linestyle=":",  linewidth=1.2, alpha=0.10),
    }
    styles = {**default_styles, **(overlay_styles or {})}

    # --------- prepare overlays ----------
    overlay_masks = []
    legend_handles = []
    for name in overlays:
        if name not in df.columns:
            continue
        mask_2d = df[name].to_numpy().reshape(ny, nx)[y0:y1, x0:x1].astype(bool)
        if mask_2d.any():
            st = styles.get(name, default_styles.get(name, dict(color="k", linestyle="-", linewidth=1.0, alpha=0.10)))
            overlay_masks.append((name, mask_2d, st))
            legend_handles.append(Line2D([0], [0],
                color=st["color"], linestyle=st["linestyle"], linewidth=st["linewidth"], label=name)
            )

    # --------- plot base KAM map ----------
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    im = ax.imshow(
        kam_roi,
        cmap=kam_cmap,
        vmin=0.0,
        vmax=vmax_val,
        origin="upper",
        interpolation="nearest"
    )
    # --------- scalebar (optional) ----------
    if add_scalebar and field_width_um is not None:
        
        um_per_pixel = field_width_um / nx              # µm / pixel
        bar_len_px = scalebar_um / um_per_pixel         # = scalebar_um * nx / field_width_um

        fontprops = fm.FontProperties(size=6)

        scalebar = AnchoredSizeBar(
            ax.transData,
            bar_len_px,                                 
            f"{scalebar_um} µm",
            loc=scalebar_loc,                           
            pad=0.8,                                    
            borderpad=0.8,                              
            sep=2,
            frameon=True,                              
            color="white",                              
            fontproperties=fontprops,
            size_vertical=0,                            
            fill_bar=False,
        )

        
        bar_rect = scalebar.size_bar.get_children()[0]
        bar_rect.set_linewidth(2)
        bar_rect.set_edgecolor("white")
        bar_rect.set_facecolor("white")

        
        patch = scalebar.patch
        patch.set_facecolor("black")
        patch.set_alpha(0.5)        
        patch.set_edgecolor("none") 
        patch.set_linewidth(0.0)

        ax.add_artist(scalebar)
    # Optional colorbar
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    if show_colorbar:
        divider = make_axes_locatable(ax)
        # control the width of colorband
        cax = divider.append_axes("right", size="3%", pad=0.02)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label('KAM (degrees)', fontsize=11)
        # optional
        cbar.ax.tick_params(labelsize=9)

    # --------- overlays ----------
    if fill_overlays:
        for _, mask, st in overlay_masks:
            overlay_rgb = np.zeros((*mask.shape, 4))
            rgb = np.array(plt.matplotlib.colors.to_rgb(st["color"]))
            overlay_rgb[..., :3] = rgb
            overlay_rgb[..., 3] = st.get("alpha", 0.10) * mask.astype(float)
            ax.imshow(overlay_rgb, origin="upper", interpolation="nearest")

    for name, mask, st in overlay_masks:
        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors=[st["color"]],
            linestyles=[st["linestyle"]],
            linewidths=[st["linewidth"]],
            alpha=1.0
        )

    # --------- ROI box ----------
    if show_roi_box and (roi_xrange or roi_yrange):
        # ROI should be shift down 0.5
        rect = plt.Rectangle(
            (-0.5, -0.5),                
            (x1 - x0),               
            (y1 - y0),               
            edgecolor="black",
            facecolor="none",
            lw=1.2,
            linestyle="--"
        )
        ax.add_patch(rect)

    # --------- axes / legend controls ----------
    if not show_axes:
        ax.set_axis_off()
    else:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    if show_legend and legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(1.25, 1.0),
                  borderaxespad=0.0, frameon=False)
        fig.subplots_adjust(right=0.8)

    fig.tight_layout()

    # --------- save or show ----------
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def plot_kam_histogram(
    df: pd.DataFrame,
    kam_col: str = "KAM",
    x_col: str = "x_indice",
    y_col: str = "y_indice",
    # ROI（[min,max)）
    roi_xrange: tuple | None = None,
    roi_yrange: tuple | None = None,
    # histogram
    bins: int | str | None = "fd",     # "fd"=Freedman–Diaconis, "auto", or int
    weights: str = "percent",          # "percent" or "count"
    log_y: bool = False,               # True is recommended for extremely uneven conditions.
    cumulative: bool = False,          # if cumulative percent curve overlaid
    kde: bool = False,                 # whether to superimpose simple kernel densities
    # Cutting and cleaning
    dropna: bool = True,
    clip_min: float | None = 0.0,      # KAM is usually ≥0; None indicates no clipping.
    clip_max: float | None = None,
    # Statistical labeling
    show_stats: bool = True,           # label the mean/median
    threshold_deg: tuple[float, float] = (2.0, 15.0),  # NEW: thresholds in degrees
    show_thresholds: bool = True,      # NEW: draw lines + annotate percents
    # save and plot
    figsize=(6,4),
    dpi=300,
    save_path: str | None = None,      
):
    """
    Plot a KAM distribution histogram from a DataFrame containing (x_indice, y_indice, KAM).
        - ROI: Filter by index using roi_xrange=(xmin,xmax), roi_yrange=(ymin,ymax) (half-open intervals)
        - bins: "fd" uses Freedman–Diaconis adaptive binning, suitable for heavy-tailed/uneven distributions
        - weights="percent" outputs y-axis as a percentage; "count" outputs frequency
        - log_y: Logarithmic scale, for handling long tails
        - cumulative: Overlays cumulative percentage curves (right axis)
        - kde: Overlays simple kernel density estimates (for shape reference only)
        - clip_min/clip_max: Clip extreme values ​​for robust plotting

        - save_path: Save to a file if provided; otherwise, plt.show()
    """
    # 1) Extract columns and perform ROI filtering
    if not {x_col, y_col, kam_col}.issubset(df.columns):
        raise ValueError(f"df must contain: {x_col}, {y_col}, {kam_col}")

    x = df[x_col].to_numpy()
    y = df[y_col].to_numpy()
    kam = df[kam_col].to_numpy(dtype=float)

    mask = np.ones(len(kam), dtype=bool)
    if roi_xrange is not None:
        xmin, xmax = roi_xrange
        mask &= (x >= xmin) & (x < xmax)
    if roi_yrange is not None:
        ymin, ymax = roi_yrange
        mask &= (y >= ymin) & (y < ymax)

    kam = kam[mask]

    if dropna:
        kam = kam[np.isfinite(kam)]

    if clip_min is not None:
        kam = kam[kam >= clip_min]
    if clip_max is not None:
        kam = kam[kam <= clip_max]

    if kam.size == 0:
        raise RuntimeError("No valid KAM samples were found after filtering. Please check the ROI or clip parameters.")

    # 2) select bins
    if isinstance(bins, str):
        if bins.lower() == "fd":
            # Freedman–Diaconis：bin width = 2*IQR*n^(-1/3)
            q25, q75 = np.percentile(kam, [25, 75])
            iqr = max(q75 - q25, 1e-12)
            bw = 2 * iqr * (kam.size ** (-1/3))
            if bw <= 0:
                n_bins = 10
            else:
                n_bins = int(np.ceil((kam.max() - kam.min()) / bw)) or 10
            bins_to_use = n_bins
        else:
            bins_to_use = bins  
    else:
        bins_to_use = bins

    # 3) Percent/ Frequency
    if weights == "percent":
        w = np.ones_like(kam) / kam.size * 100.0
        y_label = "Percent (%)"
    elif weights == "count":
        w = None
        y_label = "Count"
    else:
        raise ValueError("weights must be 'percent' or 'count'")

    # 4) statistic
    mean_val = float(np.mean(kam))
    median_val = float(np.median(kam))
    min_val    = float(np.min(kam))          # NEW
    max_val    = float(np.max(kam))          # NEW

    
    # thresholds
    t1, t2 = threshold_deg
    frac_lt_t1 = float(np.mean(kam < t1) * 100.0)  # NEW
    frac_lt_t2 = float(np.mean(kam < t2) * 100.0)  # NEW

    # 5) plot
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    n, b, _ = ax.hist(
        kam, bins=bins_to_use, weights=w,
        alpha=0.85, edgecolor="black", linewidth=0.6
    )
    ax.set_xlabel("KAM (degrees)")
    ax.set_ylabel(y_label)
    if log_y:
        ax.set_yscale("log")

    # cumulative percent
    if cumulative:
        hist_vals = n if weights == "percent" else (n / max(kam.size, 1) * 100.0)
        c = np.cumsum(hist_vals)
        c = c / (c[-1] if c[-1] > 0 else 1) * 100.0
        ax2 = ax.twinx()
        
        centers = 0.5 * (b[:-1] + b[1:])
        ax2.plot(centers, c, "-", linewidth=1.5)
        ax2.set_ylabel("Cumulative (%)")
        ax2.set_ylim(0, 100)

    # Simple KDE (for shape reference only, not recommended for quantitative purposes)
    if kde:
        try:
            from scipy.stats import gaussian_kde
            xs = np.linspace(kam.min(), kam.max(), 400)
            kde_fn = gaussian_kde(kam)
            yy = kde_fn(xs)
            # Normalized to percentage height (roughly matches the top of the bar).
            if weights == "percent":
                area = np.trapz(yy, xs)
                yy = yy / area * 100.0
            ax.plot(xs, yy, linewidth=1.2)
        except Exception:
            pass 

    # denote the statistics
    if show_stats:
        ylim = ax.get_ylim()
        ax.axvline(mean_val,   linestyle="--", linewidth=1.4, label=f"mean={mean_val:.3g}")
        ax.axvline(median_val, linestyle=":",  linewidth=1.6, label=f"median={median_val:.3g}")
        ax.legend(loc="upper right", frameon=True)
        ax.set_ylim(ylim)  

    fig.tight_layout()

    # NEW: threshold lines + annotation
    if show_thresholds:
        ylim = ax.get_ylim()
        ax.axvline(t1, color="#8c564b", lw=1.2, ls="--",
                   label=f"<{t1:g}° = {frac_lt_t1:.1f}%")
        ax.axvline(t2, color="#9467bd", lw=1.2, ls="--",
                   label=f"<{t2:g}° = {frac_lt_t2:.1f}%")
        ax.set_ylim(ylim)
    # legend (if any of the above added handles)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    fig.tight_layout()

    # ---- 6) save/show ----
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return {
        "n_samples": int(kam.size),
        "mean": mean_val,
        "median": median_val,
        "min": min_val,             # NEW
        "max": max_val,             # NEW
        f"frac_lt_{t1:g}deg": frac_lt_t1,   # (%) NEW
        f"frac_lt_{t2:g}deg": frac_lt_t2,   # (%) NEW
        "bins_used": bins_to_use,
        "save_path": save_path,
    }