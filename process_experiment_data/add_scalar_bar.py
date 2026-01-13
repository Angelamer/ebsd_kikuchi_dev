import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm

def add_scalebar_to_png(
    in_path,
    out_path,
    total_width_um=13.0,   # physical width（µm）
    bar_um=1.0,            # plot scalar bar（µm）
    loc="lower left"      # location of bar："lower left"/"lower right"/"upper left"/"upper right"
):

    img = plt.imread(in_path)
    h, w = img.shape[:2]  


    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.axis("off")        
    bar_len_px = bar_um * w / total_width_um


    fontprops = fm.FontProperties(size=10)
    scalebar = AnchoredSizeBar(
        ax.transData,
        bar_len_px,              
        f"{bar_um} µm",          
        loc=loc,
        pad=0.2,
        borderpad=0.4,
        sep=3,
        frameon=True,            
        color="white",         
        fontproperties=fontprops, size_vertical=2
    )


    scalebar.patch.set_boxstyle("square,pad=0.4")
    scalebar.patch.set_facecolor("black")
    scalebar.patch.set_edgecolor("white")
    scalebar.patch.set_linewidth(0.8)
    scalebar.patch.set_alpha(0.5)    

    ax.add_artist(scalebar)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0, dpi=300)
    plt.close(fig)


add_scalebar_to_png("mtex_py_processed_output/ipf_maps/ipf_Z.svg", "mtex_py_processed_output/ipf_maps/ipf_Z_scalar_bar.svg")
