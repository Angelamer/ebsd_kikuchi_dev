import numpy as np
import h5py
import cv2
import kikuchipy as kp
from tqdm import tqdm

def img_normalization(pattern):
    """
    Uses the rescale_intensity function to transform grayscale values between 0-1
    """
    from skimage.exposure import rescale_intensity

    # temp = np.zeros((300,300)) # the size of the image.
    pattern = rescale_intensity(
        pattern, out_range="float"
    )  # out_range can be adjusted.
    # print('pattern_normalized')
    return pattern

def signal_process(temp, flag, pattern_height=239, pattern_width=239, 
                slice_x=(45, 195), slice_y=(45, 195)):
    """
    Process Electron Backscatter Diffraction (EBSD) pattern signals, including component extraction and ROI processing.
    
    Parameters:
    ----------
    temp : various types
        - When flag="component": A 1D array that needs to be reshaped to (scan_rows, scan_cols, pattern_height, pattern_width)
        - When flag="ROI": A file path string pointing to the EBSD image file to be read
    
    flag : str
        Processing mode identifier:
        - "component": Process component extraction, input is an array, output is processed component data
        - "ROI": Process region of interest, input is a file path, output is processed ROI data
    
    pattern_height : int, optional
        Height of the EBSD pattern (default: 239)
    
    pattern_width : int, optional
        Width of the EBSD pattern (default: 239)
    
    slice_x : tuple, optional
        Slice coordinates in x-direction as (start, end) (default: (45, 195))
    
    slice_y : tuple, optional
        Slice coordinates in y-direction as (start, end) (default: (45, 195))
    
    Returns:
    -------
    numpy.ndarray
        - When flag="component": Returns processed component data with shape (pattern_height * pattern_width,)
        - When flag="ROI": Returns processed ROI data with shape (1, pattern_height * pattern_width)
    """
    
    # Extract slice coordinates from tuples
    slice_x_start, slice_x_end = slice_x
    slice_y_start, slice_y_end = slice_y
    
    if flag == "component":
        # Reshape input array to EBSD object
        c1 = kp.signals.EBSD(np.reshape(temp, (3, 3, pattern_height, pattern_width)))
        
        # Slice to focus on specific parts of Kikuchi patterns, remove edges with artifacts
        # Corrected order: x first, then y
        c2 = c1.isig[slice_x_start:slice_x_end, slice_y_start:slice_y_end]
        
        # Average EBSP with its neighbors using Gaussian window
        c2.average_neighbour_patterns(window="gaussian", std=1)
        
        # Correct dynamic background variation in EBSD
        c2.remove_dynamic_background(
            operation="subtract",  # Default
            filter_domain="frequency",  # Default
            std=8,  # Default is 1/8 of pattern width
            truncate=4,  # Default
            inplace=True,
        )
        
        # Select first EBSP in the 3x3 window
        comp = c2.inav[0, 0].data
        
        # Return a copy of array collapsed into one dimension (pixel width * height)
        comp = img_normalization(comp).flatten()
        return comp

    elif flag == "ROI":
        # Return normalized EBSD object, every EBSD has feature dimensions of pattern_width * pattern_height
        file = temp
        temp_img = cv2.imread(file, 0)
        
        # Create EBSD signal and apply slicing with corrected order
        temp2 = (kp.signals.EBSD(temp_img)).isig[slice_x_start:slice_x_end, slice_y_start:slice_y_end]
        
        # Remove dynamic background
        temp3 = temp2.remove_dynamic_background(
            operation="subtract",  # Default
            filter_domain="frequency",  # Default
            std=8,  # Default is 1/8 of pattern width
            truncate=4,  # Default
            inplace=False,
        )

        dump = img_normalization(temp3.data).flatten()  # dump (pattern_width * pattern_height,)
        shape = np.shape(dump)[0] 
        input_X = np.reshape(dump, (1, shape))

        return input_X
    
def get_processed_signals_local_h5(
    ROI,
    loc,
    h,
    w,
    slice_x,
    slice_y,
    save_path,
    *,
    chunks=None,                  # e.g., (1, 1, H_slice, W_slice) or (16, 1, H_slice, W_slice)
    compression="gzip",           # "gzip" | "lzf" | None
    compression_opts=4,           # gzip level (1-9)
    shuffle=True,                 # enable HDF5 shuffle filter (helps gzip)
    fletcher32=False,             # integrity checksum
    progress_every=100            # print progress every N samples
):
    """
    Process signals and save as HDF5 with chunking.

    Args (same semantics as your Parquet writer):
        ROI: list of file paths
        loc: list of (x, y) integer coordinates
        h, w: original pattern size passed to signal_process
        slice_x, slice_y: tuples defining ROI slices
        save_path: output .h5 file path
        chunks: HDF5 chunks (N-dim). If None, defaults to per-sample chunk: (1, 1, H_slice, W_slice).
        compression/compression_opts: HDF5 compression settings
        shuffle/fletcher32: optional HDF5 filters
    """
    if save_path is None:
        raise ValueError("save_path must be provided (e.g., 'signals.h5').")
    if not isinstance(slice_x, (tuple, list)) or not isinstance(slice_y, (tuple, list)):
        raise ValueError("slice_x and slice_y must be (start, end) tuples.")

    N = len(ROI)
    if N != len(loc):
        raise ValueError("ROI and loc must have the same length.")

    H_slice = int(slice_x[1] - slice_x[0])
    W_slice = int(slice_y[1] - slice_y[0])

    # Default chunking: per-sample chunk for fast random access
    if chunks is None:
        chunks = (1, 1, H_slice, W_slice)

    with h5py.File(save_path, "w") as f:
        # Metadata
        f.attrs["original_h"] = int(h)
        f.attrs["original_w"] = int(w)
        f.attrs["slice_x_start"] = int(slice_x[0])
        f.attrs["slice_x_end"]   = int(slice_x[1])
        f.attrs["slice_y_start"] = int(slice_y[0])
        f.attrs["slice_y_end"]   = int(slice_y[1])
        f.attrs["num_samples"]   = int(N)

        # Datasets
        coords_dset = f.create_dataset(
            "coords",
            shape=(N, 2),
            dtype="int32",
            chunks=(min(N, 1024), 2),
            fletcher32=fletcher32
        )
        img_dset = f.create_dataset(
            "images",
            shape=(N, 1, H_slice, W_slice),
            dtype="float32",
            chunks=chunks,
            compression=compression,
            compression_opts=compression_opts if compression == "gzip" else None,
            shuffle=shuffle,
            fletcher32=fletcher32
        )

        for i, (fp, (x, y)) in enumerate(tqdm(zip(ROI, loc), total=N)):
            feat = signal_process(
                fp,
                flag="ROI",
                pattern_height=h,
                pattern_width=w,
                slice_x=slice_x,
                slice_y=slice_y
            )
            arr = np.asarray(feat, dtype=np.float32)

            # Expecting H_slice * W_slice values; reshape to (1, H_slice, W_slice)
            if arr.size != H_slice * W_slice:
                raise ValueError(
                    f"Processed feature length {arr.size} != H_slice*W_slice {H_slice*W_slice} "
                    f"for sample {i} (x={x}, y={y})."
                )
            arr = arr.reshape(1, H_slice, W_slice)

            coords_dset[i] = (int(x), int(y))
            img_dset[i] = arr

            if progress_every and (i % progress_every == 0):
                print(f"[{i}/{N}] written")

    print(f"Saved {N} samples to HDF5: {save_path}")

if __name__ == "__main__":
    roi_xrange = (0, 495)
    roi_yrange = (0, 266)
    path = "/home/users/zhangqn8/storage/Partially reduced oxides 20 minutes Arbeitsbereich 3 Elementverteilungsdaten 5/Images_Valid/"
    height = 512
    width = 672
    slice_x = (86, 586)
    slice_y = (56, 456)
    path_to_phase_map = "phase_map.png"

    from visualize_grid import read_data, set_ROI
    grid = read_data(path, path_to_phase_map)
    X2, loc2 = set_ROI(roi_xrange, roi_yrange, path, grid, path_to_phase_map)

    # Choose chunks to match your I/O pattern:
    # - For random single-sample reads: (1, 1, H_slice, W_slice)
    # - For mini-batch (e.g., 16): (16, 1, H_slice, W_slice)
    Hs, Ws = slice_x[1]-slice_x[0], slice_y[1]-slice_y[0]
    chunks = (1, 1, Hs, Ws)

    get_processed_signals_local_h5(
        X2, loc2,
        height, width,
        slice_x, slice_y,
        save_path="/home/users/zhangqn8/storage/20min_processed_signals_fullimage.h5",
        chunks=chunks,
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        fletcher32=False,
        progress_every=100
    )