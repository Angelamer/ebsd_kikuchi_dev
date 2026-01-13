import pandas as pd
from extract_preprocess_ebsd import plot_kam_with_overlays, plot_phase_map_roi,compute_kam_gb_from_df, plot_kam_histogram

if __name__ == "__main__":

    result_df = pd.read_csv("ebsd_processed_with_grain_boundary.csv")

    # roi_xrange = (365,385)
    # roi_yrange = (115,135)
    roi_xrange = (0,495)
    roi_yrange = (0,266)
    
    plot_kam_with_overlays(result_df, ny=266, nx=495, roi_xrange=roi_xrange, roi_yrange=roi_yrange,
                        overlays={}, fill_overlays=False, figsize=(8,6), 
                        show_legend=False, show_colorbar=True, show_axes=False, 
                        save_path=f"mtex_py_processed_output/kam_maps/kam_x_{roi_xrange[0]}_{roi_xrange[1]}_y_{roi_yrange[0]}_{roi_yrange[1]}.pdf", add_scalebar=True)
    # plot_kam_histogram(result_df, kam_col="KAM", save_path="kam_hist.pdf")
    # Custom phase colors
    # phase_colors = {
    #     -1: [1, 1, 1],       # not_indexed
    #     1: [0.94, 0.5, 0.5],      # Iron bcc (old)
    #     3: [0.85, 0.65, 0.13],    # Hematite
    #     4: [0.53, 0.81, 0.98],    # Magnetite
    #     5: [0, 0, 0.55]           # Wuestite
    # }

    # phase_labels = {
    #     -1: 'not_indexed',
    #     1: 'Iron',
    #     3: 'Hematite',
    #     4: 'Magnetite',
    #     5: 'Wuestite'
    # }
    # plot_phase_map_roi(result_df, roi_xrange, roi_yrange, phase_colors, phase_labels,(13,7), save_path=f"mtex_py_processed_output/phase_maps/phase_x_{roi_xrange[0]}_{roi_xrange[1]}_y_{roi_yrange[0]}_{roi_yrange[1]}.png")