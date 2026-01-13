import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from orix.quaternion import Rotation
from orix.quaternion import Orientation
from orix.vector import Vector3d
from orix.plot import IPFColorKeyTSL
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
# Optional: apply your journal style if you have it
try:
    from apply_journal_style import apply_journal_style
    apply_journal_style()
except Exception:
    pass
# --- add: pixel-perfect saving helpers ---
# Option A: save exact pixels via imageio
try:
    import imageio.v3 as iio
    def save_rgb_exact(rgb, path):
        rgb = np.asarray(rgb, float)
        bad = ~np.isfinite(rgb)
        if bad.any():
            rgb = rgb.copy()
            rgb[bad] = 1.0
        arr = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
        iio.imwrite(path, arr) 
except Exception:
    iio = None
    
def upscale_nearest(rgb, scale: int):
    # rgb: (H,W,3) in [0,1]
    rgb = np.asarray(rgb, float)
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1) 

# --- helper: nearest-neighbor upscale then save ---
def save_png_nearest(rgb, path, pixel_scale=1, dpi=300):
    """Save RGB [0,1] as PNG; optionally upscale by nearest-neighbor first."""
    out = rgb
    if int(pixel_scale) > 1:
        out = upscale_nearest(out, int(pixel_scale))
    if 'iio' in globals() and iio is not None:
        save_rgb_exact(out, path)
    else:
        save_rgb_matplotlib_exact(out, path, dpi=dpi)
        
# Option B: use matplotlib forced 1:1 pixels
def save_rgb_matplotlib_exact(rgb, path, dpi=300):
    ny, nx = rgb.shape[:2]
    fig_w = nx / dpi
    fig_h = ny / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.imshow(rgb, origin="upper", interpolation="nearest", resample=False)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
# --- end add ---

def _ensure_dir(p):
    if p is None:
        return
    d = os.path.dirname(p) if os.path.splitext(p)[1] else p
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def _colorize_orientations_per_phase(ori_map, phase_map, phase_symmetry_dict, direction_vec):
    """
    Map orientations to RGB using an IPF color key per phase (TSL convention).
    ori_map: 2D array of Orientation or None, shape (ny, nx)
    phase_map: int array (ny, nx)
    direction_vec: Vector3d (e.g., Vector3d.xvector())
    Returns: float RGB array (ny, nx, 3) in [0,1]
    """
    ny, nx = phase_map.shape
    rgb = np.ones((ny, nx, 3), dtype=float)  # default white for missing/unindexed

    # Pre-build keys per phase_id
    keys = {}
    for pid in np.unique(phase_map):
        if pid == -1:
            continue
        sym = phase_symmetry_dict.get(pid)
        if sym is None:
            # default to cubic if not provided
            from orix.quaternion.symmetry import Symmetry
            sym = Symmetry.cubic()  # Fm-3m (Oh); adjust if needed
        keys[pid] = IPFColorKeyTSL(symmetry=sym, direction=direction_vec)

    # Flatten helpers
    rgb_flat = rgb.reshape(-1, 3)
    phase_flat = phase_map.ravel()

    # Build a flattened mask of where we have valid orientations
    # Also create a flat list of Orientation objects (or None)
    # We keep the same row-major order used by ravel()
    ori_list_flat = []
    valid_mask_flat = np.zeros(ny * nx, dtype=bool)
    k = 0
    for i in range(ny):
        row = ori_map[i]
        for j in range(nx):
            o = row[j]
            ori_list_flat.append(o if isinstance(o, Orientation) else None)
            if isinstance(o, Orientation):
                valid_mask_flat[k] = True
            k += 1

    # Colorize phase-by-phase and assign back in one shot per phase
    for pid, key in keys.items():
        # Pixels that belong to this phase and have a valid orientation
        mask_pid = (phase_flat == pid) & valid_mask_flat
        if not np.any(mask_pid):
            continue

        # Gather the Orientation objects for these pixels
        idxs = np.flatnonzero(mask_pid)
        ori_sel = [ori_list_flat[idx] for idx in idxs]

        # Stack and colorize
        ori_stack = Orientation.stack(ori_sel)   # shape (M,)
        col = key.orientation2color(ori_stack)   # shape (M, 3), floats in [0, 1]

        # Assign colors back in one vectorized shot
        rgb_flat[idxs, :] = col.astype(float)

    return rgb, keys

def _build_orientation_grid(df, ny, nx, phase_symmetry_dict):
    """
    Build (ny,nx) Orientation grid from df (Euler degrees), and phase int grid.
    Assumes df is ordered row-major for reshaping.
    """
    if len(df) != ny * nx:
        raise ValueError(f"Grid {ny}x{nx}={ny*nx}, but df has {len(df)} rows.")

    phase_2d = df["phase_id"].to_numpy(int).reshape(ny, nx)
    eul_2d = df[["eul1", "eul2", "eul3"]].to_numpy(float).reshape(ny, nx, 3)

    # Build Rotation/Orientation per pixel; None for NaNs/unindexed
    ori_map = np.empty((ny, nx), dtype=object)
    for i in range(ny):
        for j in range(nx):
            pid = phase_2d[i, j]
            ang = eul_2d[i, j]
            if pid == -1 or np.isnan(ang).any():
                ori_map[i, j] = None
                continue
            # Choose symmetry for this phase (fallback cubic)
            sym = phase_symmetry_dict.get(pid)
            if sym is None:
                from orix.quaternion.symmetry import Symmetry
                sym = Symmetry.cubic()
            # orix uses ZXZ by default for from_euler; confirm your convention
            R = Rotation.from_euler(ang, degrees=True)
            ori_map[i, j] = Orientation(R, symmetry=sym)
    return ori_map, phase_2d


def _axes_has_artists(ax):
    # True if there is something visible on this axes
    return bool(ax.images or ax.collections or ax.patches or ax.lines or ax.texts)

def _fallback_colormosaic_for_key(key, ax, n=256):
    """Fallback: sample random orientations, color them, show as a little mosaic."""
    # Random orientations (uniform Euler; this is not uniform on SO(3) but fine for a visual swatch)
    eul = np.column_stack([
        np.random.uniform(0, 360, n),
        np.random.uniform(0, 180, n),
        np.random.uniform(0, 360, n),
    ])
    R = Rotation.from_euler(eul, degrees=True)
    ori = Orientation(R, symmetry=key.symmetry)  # use the same symmetry as the key
    col = key.orientation2color(ori)             # (n,3) in [0,1]

    # Build a square-ish mosaic
    s = int(np.ceil(np.sqrt(n)))
    mosaic = np.ones((s*s, 3))
    mosaic[:n, :] = col
    mosaic = mosaic.reshape(s, s, 3)

    ax.imshow(mosaic, origin="upper")
    ax.set_xticks([]); ax.set_yticks([])
    
def save_rgb_vector_pdf_or_svg(rgb, path, fmt="svg"):
    """
    Save an RGB [0,1] (H,W,3) array as vector SVG/PDF with one quad per pixel,
    avoiding anti-aliased seams.
    """
    import matplotlib as mpl
    assert rgb.ndim == 3 and rgb.shape[2] in (3, 4)
    ny, nx = rgb.shape[:2]

    # coordinates to be int
    X = np.arange(nx + 1, dtype=np.float64)
    Y = np.arange(ny + 1, dtype=np.float64)
    Z = np.zeros((ny, nx), dtype=np.float64)

    # Keep a simple ratio between the physical size of the canvas and the number of pixels; do not use tight
    fig = plt.figure(figsize=(nx / 100.0, ny / 100.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], frameon=False) 

    
    ax.set_xlim(0, nx)
    ax.set_ylim(ny, 0)

    # QuadMesh：Disable edges and anti-aliasing, force vectors
    qm = ax.pcolormesh(
        X, Y, Z,
        shading="flat",
        antialiased=False
    )
    qm.set_edgecolor("none")
    qm.set_linewidth(0.0)
    qm.set_rasterized(False)

    if rgb.shape[2] == 3:
        fc = np.concatenate([rgb.reshape(-1, 3), np.ones((ny * nx, 1))], axis=1)
    else:
        fc = rgb.reshape(-1, 4)
    qm.set_facecolors(fc)

    ax.set_axis_off()

    fmt = fmt.lower()
    assert fmt in ("svg", "pdf")
    fig.savefig(
        path,
        format=fmt,
        bbox_inches=None,   
        pad_inches=0,
        facecolor="none"
    )
    plt.close(fig)
def save_rgb_svg_rects(rgb, path, field_width_um=None, scalebar_um=None):
    """
    Minimal self-contained SVG writer: one <rect> per pixel.
    Always crisp; no anti-alias seams by construction.
    """
    H, W, _ = rgb.shape
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" 'f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n')
        for y in range(H):
            for x in range(W):
                color = np.clip(rgb[y, x, :], 0, 1)
                r, g, b = (color*255).astype(int)
                f.write(
                    f'<rect x="{x}" y="{y}" width="1" height="1" '
                    f'fill="rgb({r},{g},{b})" />\n'
                )
        if field_width_um is not None and scalebar_um is not None:
            um_per_pixel = field_width_um / W
            bar_len_px = scalebar_um / um_per_pixel

            margin = 10  
            x0 = margin
            y0 = H - margin
            x1 = x0 + bar_len_px

            
            f.write(
                f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" '
                f'stroke="black" stroke-width="1.0" />\n'
            )

            text_x = x0 + bar_len_px / 3
            text_y = y0 - 3
            f.write(
                f'<text x="{text_x}" y="{text_y}" '
                f'font-size="8" fill="black"> {scalebar_um} µm</text>\n'
            )

        
        f.write('</svg>\n')

def save_ipf_key_images(keys_per_phase, out_dir, axis_tag, dpi=300, clean=True):
    """
    Save IPF color key images for each phase for a given axis (X/Y/Z), robust across orix versions.
    Returns: dict {phase_id: path}
    """
    os.makedirs(out_dir, exist_ok=True)
    saved = {}

    for pid, key in keys_per_phase.items():
        fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=dpi)

        drew = False
        # Try plotting onto our axes
        try:
            key.plot(ax=ax)
            drew = _axes_has_artists(ax)
        except TypeError:
            try:
                plt.sca(ax)
                key.plot()
                drew = _axes_has_artists(ax)
            except Exception:
                pass

        if not drew:
            try:
                res = key.plot()
                ca = plt.gca()
                drew = _axes_has_artists(ca)
                if drew and ca is not ax:
                    for im in list(ca.images):
                        im.remove(); ax.add_image(im)
                    for co in list(ca.collections):
                        co.remove(); ax.add_collection(co)
                    for pa in list(ca.patches):
                        pa.remove(); ax.add_patch(pa)
                    for ln in list(ca.lines):
                        ln.remove(); ax.add_line(ln)
                    for tx in list(ca.texts):
                        tx.remove(); ax.add_artist(tx)
            except Exception:
                pass

        if not drew:
            _fallback_colormosaic_for_key(key, ax, n=256)

        # —— Clean everything: no axes/ticks/labels/titles ——
        if clean:
            for a in fig.axes:
                a.set_axis_off()
                a.set_xticks([]); a.set_yticks([])
                a.set_xlabel(""); a.set_ylabel(""); a.set_title("")
                for sp in a.spines.values():
                    sp.set_visible(False)
            # Fill the canvas; no margins
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        path = os.path.join(out_dir, f"ipf_key_phase{pid}_{axis_tag}.png")
        
        fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.0)
        plt.close(fig)
        saved[pid] = path

    return saved
def save_ipf_svg_with_scalebar(
    rgb: np.ndarray,
    out_path: str,
    field_width_um: float,     
    scalebar_um: float = 1.0,  
    loc: str = "lower left",   # "lower left"/"lower right"/"upper left"/"upper right"
    dpi: int = 300,
):

    h, w, _ = rgb.shape

    
    fig_w = w / dpi
    fig_h = h / dpi

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    ax.imshow(rgb, origin="upper", interpolation="nearest", aspect="equal")
    ax.axis("off")


    um_per_pixel = field_width_um / w
    
    bar_len_px = scalebar_um / um_per_pixel   # == scalebar_um * w / field_width_um

   
    fontprops = fm.FontProperties(size=2.5)

    scalebar = AnchoredSizeBar(
        ax.transData,
        bar_len_px,                 
        f"{scalebar_um} µm",         
        loc=loc,
        pad=0.05,                   
        borderpad=0.15,              
        sep=1,                       
        frameon=False,
        color="black",              
        fontproperties=fontprops,
        size_vertical=0,             
        fill_bar=False,
    )


    bar_rect = scalebar.size_bar.get_children()[0]
    bar_rect.set_linewidth(1.2)     
    bar_rect.set_edgecolor("black")
    bar_rect.set_facecolor("black")


    scalebar.patch.set_boxstyle("square,pad=0.15")
    scalebar.patch.set_facecolor("white")
    # scalebar.patch.set_edgecolor("black")
    scalebar.patch.set_linewidth(0.4)
    scalebar.patch.set_alpha(0.9)

    ax.add_artist(scalebar)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0, format="svg")
    plt.close(fig)



def plot_and_save_ipf_maps_from_df(
    df: pd.DataFrame,
    phase_symmetry_dict: dict,
    ny: int,
    nx: int,
    save_dir: str,
    basename: str = "ipf",
    dpi: int = 300,
    show: bool = False,
    background_color=(1.0, 1.0, 1.0),
    # --- ROI controls ---
    roi_xrange: tuple | None = None,   # (x0, x1)
    roi_yrange: tuple | None = None,   # (y0, y1)
    save_full: bool = True,
    save_roi: bool = True,
    roi_dir: str | None = None,
    roi_basename: str | None = None,
    # --- whether to save IPF keys ---
    save_keys: str = "full_only",      # "always" | "full_only" | "none"
    pixel_scale: int =1, 
    add_scalebar: bool = True,
    field_width_um: float | None = None, 
    scalebar_um: float = 1.0,
    scalebar_loc: str = "lower left",
):
    """
    Create and save IPF maps in X/Y/Z + (optionally) color keys.
    If roi_xrange/roi_yrange provided, also save cropped ROI maps.

    save_keys:
      - "always":     save keys regardless of ROI/full.
      - "full_only":  save keys only when saving full-field maps (default).
      - "none":       never save keys.
    """
    _ensure_dir(save_dir)
    if roi_dir is None:
        roi_dir = os.path.join(save_dir, "roi")
    if roi_basename is None:
        roi_basename = f"{basename}_roi"

    # Validate ROI if given
    if (roi_xrange is not None) ^ (roi_yrange is not None):
        raise ValueError("Provide both roi_xrange and roi_yrange, or neither.")
    if roi_xrange is not None and roi_yrange is not None:
        x0, x1 = map(int, roi_xrange)
        y0, y1 = map(int, roi_yrange)
        if not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny):
            raise ValueError(f"ROI out of bounds: x[{x0},{x1}), y[{y0},{y1}) with nx={nx}, ny={ny}")
        _ensure_dir(roi_dir)

    # Build orientation grid
    ori_map, phase_2d = _build_orientation_grid(df, ny, nx, phase_symmetry_dict)

    # Directions for IPF
    dir_specs = {"X": Vector3d.xvector(),
                "Y": Vector3d.yvector(),
                "Z": Vector3d.zvector()}

    results = {}
    for tag, vdir in dir_specs.items():
        # Colorize per phase
        rgb, keys = _colorize_orientations_per_phase(ori_map, phase_2d, phase_symmetry_dict, vdir)

        # Background for missing/unindexed
        missing = np.array([[not isinstance(ori_map[i, j], Orientation) for j in range(nx)] for i in range(ny)], bool)
        rgb[missing] = np.asarray(background_color, float)
        
        # ---- Save full field (optional) ----
        # svg_full = None
        # if save_full:
        #     _ensure_dir(save_dir)
        #     # full_png = os.path.join(save_dir, f"{basename}_{tag}.png")
        #     svg_full = os.path.join(save_dir, f"{basename}_{tag}.svg")
            # save_png_nearest(rgb, full_png, pixel_scale=pixel_scale, dpi=dpi)
            # save_rgb_vector_pdf_or_svg(rgb, svg_full, fmt="svg")   # or fmt="pdf"
            # save_rgb_svg_rects(rgb, svg_full)
            # if 'iio' in globals() and iio is not None:
            #     save_rgb_exact(rgb, full_png)
            # else:
            #     save_rgb_matplotlib_exact(rgb, full_png, dpi=dpi)
        svg_full = None
        if save_full:
            _ensure_dir(save_dir)
            svg_full = os.path.join(save_dir, f"{basename}_{tag}.svg")

            # if add_scalebar and field_width_um is not None:
                
            #     save_ipf_svg_with_scalebar(
            #         rgb,
            #         svg_full,
            #         field_width_um=field_width_um,
            #         scalebar_um=scalebar_um,
            #         loc=scalebar_loc,
            #         dpi=dpi
            #     )
            # else:
                
            #     save_rgb_svg_rects(rgb, svg_full)
            save_rgb_svg_rects(rgb, svg_full, field_width_um=field_width_um, scalebar_um=scalebar_um)
        # ---- Save ROI crop (optional) ----
        pdf_roi = None
        if save_roi and roi_xrange is not None:
            x0, x1 = map(int, roi_xrange)
            y0, y1 = map(int, roi_yrange)
            rgb_roi = rgb[y0:y1, x0:x1, :]
            _ensure_dir(roi_dir)
            # roi_png = os.path.join(roi_dir, f"{roi_basename}_{tag}_x{x0}_{x1}_y{y0}_{y1}.png")
            # save_png_nearest(rgb_roi, roi_png, pixel_scale=pixel_scale, dpi=dpi)
            pdf_roi = os.path.join(roi_dir, f"{roi_basename}_{tag}_x{x0}_{x1}_y{y0}_{y1}.svg")
            # save_rgb_vector_pdf_or_svg(rgb_roi, pdf_roi, fmt="pdf")
            save_rgb_svg_rects(rgb_roi, pdf_roi)
            # if 'iio' in globals() and iio is not None:
            #     save_rgb_exact(rgb_roi, roi_png)
            # else:
            #     save_rgb_matplotlib_exact(rgb_roi, roi_png, dpi=dpi)

        # ---- Save IPF keys depending on policy ----
        key_paths = {}
        if save_keys == "always" or (save_keys == "full_only" and save_full):
            key_dir = os.path.join(save_dir, "ipf_keys")
            key_paths = save_ipf_key_images(keys, key_dir, axis_tag=tag)

        results[tag] = {
            # "png_full": full_png,
            # "png_roi": roi_png,
            "svg_full": svg_full,
            "pdf_roi": pdf_roi,
            "rgb": rgb,
            "keys": key_paths  # empty dict if not saved
        }

        if show:
            # show full or ROI view
            if roi_xrange is None:
                plt.imshow(rgb, origin="upper", interpolation="nearest", resample=False, aspect="equal")
            else:
                x0, x1 = map(int, roi_xrange)
                y0, y1 = map(int, roi_yrange)
                plt.imshow(rgb[y0:y1, x0:x1, :], origin="upper", interpolation="nearest", resample=False, aspect="equal")
            plt.axis("off")
            plt.show()

    return results

if __name__ == "__main__":
    from orix.quaternion.symmetry import get_point_group

    phase_symmetry_dict = {
        1: get_point_group(229),   # Iron bcc
        3: get_point_group(167),     # Hematite
        4: get_point_group(227),    # Magnetite
        5: get_point_group(225)     # Wuestite
    }

    result_df = pd.read_csv("ebsd_processed_with_grain_boundary.csv")

    # Provide grid size (rows=ny, cols=nx)
    ny, nx = result_df["y_indice"].max() + 1, result_df["x_indice"].max() + 1

    out = plot_and_save_ipf_maps_from_df(
        df=result_df,
        phase_symmetry_dict=phase_symmetry_dict,
        ny=ny,
        nx=nx,
        save_dir="mtex_py_processed_output/ipf_maps",
        basename="ipf",
        show=False,
        save_full=True,
        add_scalebar=True,
        field_width_um=13,
        scalebar_um=1,
    )
    
    # out = plot_and_save_ipf_maps_from_df(
    #     df=result_df,
    #     phase_symmetry_dict=phase_symmetry_dict,
    #     ny=ny, nx=nx,
    #     save_dir="mtex_py_processed_output/ipf_maps",
    #     basename="ipf",
    #     show=False,
    #     roi_xrange=(365, 385),
    #     roi_yrange=(115, 135),
    #     save_full=False,        
    #     save_roi=True,          
    #     save_keys="full_only",
    # )


