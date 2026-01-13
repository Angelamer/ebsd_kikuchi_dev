#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDF5-based grid visualization & ROI/component selection for EBSD/Kikuchi datasets.

- Reads coordinates directly from HDF5 instead of scanning image files.
- Provides functions to visualize the full grid on a phase map.
- Allows selecting rectangular ROIs or components from the grid and plotting them.
- Returns HDF5 indices + coordinates (no file paths).

Licensed under GNU GPL3, see license file LICENSE_GPL3.
"""

from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import h5py

# Reuse your existing plotting utilities
import utils


# -------------------------------
# Read HDF5 & visualize full grid
# -------------------------------
def read_data(
    h5_path: str,
    path_to_phasemap: str,
    *,
    key_coords: str = "coords",
    key_images: str = "images",
    plot: bool = True,
):
    """
    Read coordinates from HDF5 and optionally plot the full grid on a phase map.

    Args:
        h5_path (str): Path to the preprocessed HDF5 file. Must contain:
                    - coords: (N, 2) int32 array of (x, y) coordinates
                    - images: (N, 1, Hs, Ws) float32 (only used to read shape)
        path_to_phasemap (str): Path to phase map image (png/jpg/tiff) used as background.
        key_coords (str): Name of dataset containing coordinates (default: "coords").
        key_images (str): Name of dataset containing images (default: "images").
        plot (bool): If True, overlay grid scatter plot on phase map.

    Returns:
        coords (np.ndarray): Array of shape (N, 2) with all sample coordinates.
        meta (dict): Metadata dictionary with:
            - Hs, Ws: image slice dimensions
            - N: number of samples
            - h5_path, key_coords, key_images
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if key_coords not in f:
            raise KeyError(f"'{key_coords}' not in HDF5.")
        coords = f[key_coords][:]  # (N, 2)

        if key_images in f:
            imgs_shape = f[key_images].shape  # (N, 1, Hs, Ws)
            if len(imgs_shape) != 4:
                raise ValueError(f"Dataset '{key_images}' should be (N,1,Hs,Ws), got {imgs_shape}.")
            N, _, Hs, Ws = imgs_shape
        else:
            N = coords.shape[0]
            Hs = Ws = None

    meta = {
        "Hs": Hs,
        "Ws": Ws,
        "N": int(coords.shape[0]),
        "h5_path": h5_path,
        "key_coords": key_coords,
        "key_images": key_images,
    }

    if plot:
        img = mpimg.imread(path_to_phasemap)
        utils._plot_grid(coords, img)

        # Print grid dimensions (like the original function)
        x_dim = int(coords[:, 0].max())
        y_dim = int(coords[:, 1].max())
        print("x dimensions", x_dim + 1, "\n", "y dimensions", y_dim + 1, "\n", "in multiples of 1")

    return coords, meta


# -------------------------------
# Select components / ROI
# -------------------------------
def set_component(
    x_range: tuple[int, int],
    y_range: tuple[int, int],
    coords: np.ndarray,
    path_to_phasemap: str,
    *,
    plot_flag: bool = True,
    inclusive_upper: bool = True,
):
    """
    Select a rectangular region ("component") and return indices + coordinates.

    Note:
      - Original `set_component` used closed intervals (<= upper bound).
        Use inclusive_upper=True to replicate this behavior.
      - If you want half-open intervals [low, high), set inclusive_upper=False.

    Args:
        x_range (tuple[int, int]): Range of x coordinates (low, high).
        y_range (tuple[int, int]): Range of y coordinates (low, high).
        coords (np.ndarray): Array of all sample coordinates (N, 2).
        path_to_phasemap (str): Path to phase map image.
        plot_flag (bool): If True, plot selection overlay.
        inclusive_upper (bool): If True, include the upper bound.

    Returns:
        indices (np.ndarray): Indices of selected samples in HDF5.
        coords_roi (np.ndarray): Coordinates of selected samples, shape (M, 2).
    """
    x_l, x_u = x_range
    y_l, y_u = y_range

    if inclusive_upper:
        mask = (
            (coords[:, 0] >= x_l) & (coords[:, 0] <= x_u) &
            (coords[:, 1] >= y_l) & (coords[:, 1] <= y_u)
        )
    else:
        mask = (
            (coords[:, 0] >= x_l) & (coords[:, 0] < x_u) &
            (coords[:, 1] >= y_l) & (coords[:, 1] < y_u)
        )

    indices = np.nonzero(mask)[0]
    coords_roi = coords[indices]

    if plot_flag:
        img = mpimg.imread(path_to_phasemap)
        roi_stub = [(int(i), int(x), int(y)) for i, (x, y) in zip(indices, coords_roi)]
        utils._plot_component(roi_stub, coords, img)

    return indices, coords_roi


def set_ROI(
    x_range: tuple[int, int],
    y_range: tuple[int, int],
    coords: np.ndarray,
    path_to_phasemap: str,
    *,
    plot_flag: bool = True,
    inclusive_upper: bool = False,
):
    """
    Select a rectangular ROI (default half-open interval [low, high)).

    Args:
        x_range (tuple[int, int]): Range of x coordinates (low, high).
        y_range (tuple[int, int]): Range of y coordinates (low, high).
        coords (np.ndarray): Array of all sample coordinates (N, 2).
        path_to_phasemap (str): Path to phase map image.
        plot_flag (bool): If True, plot selection overlay.
        inclusive_upper (bool): If True, switch to closed interval [low, high].

    Returns:
        indices (np.ndarray): Indices of selected samples in HDF5.
        coords_roi (np.ndarray): Coordinates of selected samples, shape (M, 2).
    """
    x_l, x_u = x_range
    y_l, y_u = y_range

    if inclusive_upper:
        mask = (
            (coords[:, 0] >= x_l) & (coords[:, 0] <= x_u) &
            (coords[:, 1] >= y_l) & (coords[:, 1] <= y_u)
        )
    else:
        mask = (
            (coords[:, 0] >= x_l) & (coords[:, 0] < x_u) &
            (coords[:, 1] >= y_l) & (coords[:, 1] < y_u)
        )

    indices = np.nonzero(mask)[0]
    coords_roi = coords[indices]

    if plot_flag:
        img = mpimg.imread(path_to_phasemap)
        roi_stub = [(int(i), int(x), int(y)) for i, (x, y) in zip(indices, coords_roi)]
        utils._plot_ROI(roi_stub, coords, img)

    return indices, coords_roi
