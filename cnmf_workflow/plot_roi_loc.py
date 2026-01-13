import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg

# Apply your journal plotting style if available
try:
    from apply_journal_style import apply_journal_style
    apply_journal_style()
except Exception:
    pass

def draw_rois_on_image(
    image_path: str,
    grid_height: int,
    grid_width: int,
    roi_ranges,
    small_roi_ranges=None,
    save_path: str = None,
    # Style options:
    big_edge_colors=None,        # edge colors for large ROIs (cycled)
    small_fill_colors=None,      # fill colors for small ROIs (cycled)
    small_alpha: float = 0.70,   # transparency for small ROIs
    big_linewidth: float = 1.0,
    label_big_prefix: str = "R",
    label_small_prefix: str = "X",
    title: str = None
):
    """
    Draw multiple rectangular Regions of Interest (ROIs) directly on an image.

    Coordinate system
    -----------------
    - Origin (0,0) is at the TOP-LEFT of the image.
    - You define ROIs in a discrete H×W grid of *indices* (not pixels).
      The image is conceptually split into `grid_height` rows and `grid_width` columns.
    - Each ROI range uses half-open intervals: [x0, x1) × [y0, y1), like Python slicing.

    What is drawn
    -------------
    - Large ROIs (roi_ranges): hollow rectangles with labels R1, R2, ... at the top-left corner.
    - Small ROIs (small_roi_ranges): semi-transparent filled rectangles inside their corresponding large ROI,
      with labels X1, X2, ... at the top-left corner.
    - No grid lines are drawn on the image.

    Parameters
    ----------
    image_path : str
        Path to the background image.
    grid_height, grid_width : int
        Number of grid rows and columns. These define the index coordinate system for ROIs.
    roi_ranges : list[tuple(int,int,int,int)]
        Large ROIs as (x0, x1, y0, y1), half-open intervals in grid indices.
    small_roi_ranges : None | list[tuple] | list[list[tuple]]
        Small ROIs to overlay:
          * If a flat list of 4-tuples with the same length as roi_ranges: one small ROI per large ROI.
          * If a nested list: each element corresponds to one large ROI and contains 0..N small ROIs.
    save_path : str | None
        If provided, saves the figure to this path; otherwise calls plt.show().
    big_edge_colors : list[str] | None
        Colors cycled for large ROI borders. A palette of 10 colors is used by default.
    small_fill_colors : list[str] | None
        Colors cycled for small ROI fills. A palette of 10 colors is used by default.
    small_alpha : float
        Transparency for small ROI fills (0..1).
    big_linewidth : float
        Line width for large ROI borders.
    label_big_prefix, label_small_prefix : str
        Text prefixes for large/small ROI labels (“R” and “X” by default).
    title : str | None
        Optional title.

    Returns
    -------
    dict
        {"image_shape": (H_img, W_img),
         "grid": (grid_height, grid_width),
         "n_large": <int>,
         "n_small": <int>,
         "save_path": <str or None>}
    """
    # Load image
    img = mpimg.imread(image_path)
    H_img, W_img = img.shape[0], img.shape[1]

    # Pixel size of one grid cell
    cell_w = W_img / float(grid_width)
    cell_h = H_img / float(grid_height)

    # Default color cycles (10 colors each)
    if big_edge_colors is None:
        big_edge_colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728","#9467bd",
                        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
    if small_fill_colors is None:
        small_fill_colors = ["#aec7e8", "#98df8a", "#ffbb78", "#ff9896","#c5b0d5",
                            "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]

    # Normalize small_roi_ranges to a nested list: one list per large ROI
    if small_roi_ranges is None:
        small_list = [[] for _ in range(len(roi_ranges))]
    else:
        # Flat list: one small ROI per large ROI
        if (isinstance(small_roi_ranges, (list, tuple)) and len(small_roi_ranges) > 0 and
            all(isinstance(t, (list, tuple)) and len(t) == 4 for t in small_roi_ranges) and
            (len(small_roi_ranges) == len(roi_ranges))):
            small_list = [[t] for t in small_roi_ranges]
        # Nested list: per large ROI, a list of small ROIs
        elif (isinstance(small_roi_ranges, (list, tuple)) and
            all(isinstance(sub, (list, tuple)) for sub in small_roi_ranges)):
            small_list = small_roi_ranges
            if len(small_list) != len(roi_ranges):
                raise ValueError("If small_roi_ranges is nested, it must have the same length as roi_ranges.")
        else:
            raise ValueError("small_roi_ranges must be None, a list of 4-tuples (same length as roi_ranges), "
                            "or a list of list-of-4-tuples.")

    # Bounds checking
    def _check_range(x0, x1, y0, y1, label="ROI"):
        if not (0 <= x0 <= x1 <= grid_width and 0 <= y0 <= y1 <= grid_height):
            raise ValueError(f"{label} out of bounds: (x0={x0}, x1={x1}, y0={y0}, y1={y1}) "
                            f"with grid W={grid_width}, H={grid_height}")

    for (x0, x1, y0, y1) in roi_ranges:
        _check_range(x0, x1, y0, y1, "Large ROI")

    for i_big, sublist in enumerate(small_list, start=1):
        x0b, x1b, y0b, y1b = roi_ranges[i_big-1]
        for (x0s, x1s, y0s, y1s) in sublist:
            _check_range(x0s, x1s, y0s, y1s, "Small ROI")
            if not (x0b <= x0s and x1s <= x1b and y0b <= y0s and y1s <= y1b):
                raise ValueError(f"Small ROI #{i_big} not inside its large ROI: "
                                f"small=({x0s},{x1s},{y0s},{y1s}) vs large=({x0b},{x1b},{y0b},{y1b})")

    # Figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=300)
    ax.imshow(img, origin="upper")       # keep (0,0) at top-left
    ax.set_axis_off()
    if title:
        ax.set_title(title)

    # Draw small ROIs first (semi-transparent fills), then large ROI boxes on top
    small_counter = 1
    for i_big, sublist in enumerate(small_list):
        for (x0s, x1s, y0s, y1s) in sublist:
            x_pix = x0s * cell_w
            y_pix = y0s * cell_h
            w_pix = (x1s - x0s) * cell_w
            h_pix = (y1s - y0s) * cell_h
            color = small_fill_colors[(small_counter - 1) % len(small_fill_colors)]
            rect = mpatches.Rectangle(
                (x_pix, y_pix), w_pix, h_pix,
                linewidth=1, edgecolor=color, facecolor=color, alpha=small_alpha,
                hatch="///"  # <- hatched small ROI
            )
            ax.add_patch(rect)
            # top-left label X*
            ax.text(
                x_pix + 2, y_pix + 12, f"{label_small_prefix}{small_counter}",
                color="black", fontsize=4, fontweight="bold",
                va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.8, lw=1.0)
            )
            small_counter += 1

    # Large ROIs (hollow boxes + label R*)
    for i, (x0, x1, y0, y1) in enumerate(roi_ranges, start=1):
        x_pix = x0 * cell_w
        y_pix = y0 * cell_h
        w_pix = (x1 - x0) * cell_w
        h_pix = (y1 - y0) * cell_h
        color = big_edge_colors[(i - 1) % len(big_edge_colors)]
        rect = mpatches.Rectangle(
            (x_pix, y_pix), w_pix, h_pix,
            linewidth=big_linewidth, edgecolor=color, facecolor="none",linestyle="--"
        )
        ax.add_patch(rect)
        # top-left label R*
        ax.text(
            x_pix + w_pix - 2, y_pix + h_pix - 2, f"{label_big_prefix}{i}",
            color=color, fontsize=6, fontweight="bold",
            va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.9, lw=1.0)
        )

    # Save or show
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return {
        "image_shape": (H_img, W_img),
        "grid": (grid_height, grid_width),
        "n_large": len(roi_ranges),
        "n_small": sum(len(s) for s in small_list),
        "save_path": save_path
    }

if __name__ == "__main__":
    result = draw_rois_on_image(
    image_path="/home/users/zhangqn8/workflow/process_experiment_data/mtex_py_processed_output/phase_maps/phase_x_0_495_y_0_266.png",
    grid_height=266, grid_width=495,  # define the index grid
    roi_ranges=[(20, 90,190,260), (230, 300, 20, 90),(350,420,70,140)],      # R1, R2
    small_roi_ranges=[[(20,40,190,210)], # inside R1: X1, X2
                    [(250,270,40,60)],
                    [(365,385,115,135)]],                  # inside R2: X3
    save_path="output_figure/roi_overlay_on_phase_map_legends_new.png",
    title=""
)
print(result)