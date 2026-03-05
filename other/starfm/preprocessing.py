# preprocessing.py
import numpy as np
import config as cfg
from utils import Timer # Assuming Timer class is moved to utils.py

def spectral_distance(im0, im1):
    """Calculate spectral difference and distance."""
    # Ensure nodata values are handled (e.g., ignored in distance)
    # We rely on padding with nodata, and the kernel should handle it.
    # Adding 1 to prevent division by zero in weight calculation later.
    spec_diff = im0 - im1
    spec_dist = np.abs(spec_diff) + 1.0 # Add 1 here
    return spec_diff, spec_dist

def spatial_distance_weights():
    """Calculate spatial distance weights for the window."""
    # Original calculation: sqrt((x-mid)^2 + (y-mid)^2) / mid + 1
    y, x = np.mgrid[0:cfg.WINDOW_SIZE, 0:cfg.WINDOW_SIZE]
    center_dist = np.sqrt((x - cfg.MID_IDX)**2 + (y - cfg.MID_IDX)**2)
    # Adding a small epsilon to avoid division by zero if mid_idx is 0 (though windowSize >= 1)
    # Add 1.0 as per original formula to ensure weight is >= 1
    rel_spat_dist = (center_dist / (cfg.MID_IDX + 1e-9)) + 1.0
    # Return as the specified float type, ensure C-contiguous for CUDA
    return np.ascontiguousarray(rel_spat_dist, dtype=cfg.T_FLOAT)

def calculate_similarity_threshold(fine_image_t0):
    """Define the threshold based on standard deviation."""
    # Use nanstd to ignore potential nodata values if they exist before masking
    fine_image_t0_masked = np.where(fine_image_t0 == cfg.IMG_NODATA, np.nan, fine_image_t0)
    # Calculate std dev per band (axis=(1, 2))
    st_dev = np.nanstd(fine_image_t0_masked, axis=(1, 2), keepdims=False)
    sim_threshold = (st_dev * 2) / cfg.NUM_CLASSES
    print(f'\tCalculated Similarity Thresholds: {sim_threshold}')
    return sim_threshold.astype(cfg.T_FLOAT)

def prepare_starfm_inputs(coarse_t0, coarse_t1, fine_t0, data_mask=None):
    """
    Prepares the input matrix (Ma) for the STARFM kernel, handles padding,
    and calculates distances and similarity thresholds.

    Args:
        coarse_t0 (np.ndarray): Coarse image at t0 (C, H, W).
        coarse_t1 (np.ndarray): Coarse image at t1 (C, H, W).
        fine_t0 (np.ndarray): Fine image at t0 (C, H, W).
        data_mask (np.ndarray, optional): Boolean mask (H, W) where True means valid data.
                                         If None, assumes all data is valid unless marked by IMG_NODATA.

    Returns:
        tuple: (
            Ma (np.ndarray): Combined input data (C, 4, H_pad, W_pad),
                             axis 1: [fine_t0_pad, spec_dist, temp_dist, temp_diff],
            sim_threshold (np.ndarray): Similarity threshold per channel (C,),
            spat_dist_weights (np.ndarray): Spatial distance weights (Win, Win),
            original_shape (tuple): Original (H, W) shape before padding,
            num_channels (int): Number of channels
        )
    """
    if not (coarse_t0.shape == coarse_t1.shape == fine_t0.shape):
        raise ValueError("Input image dimensions do not match.")

    num_channels, H, W = coarse_t0.shape
    original_shape = (H, W)

    # 1. Apply Mask (if provided) -> Set to IMG_NODATA
    # This ensures IMG_NODATA is consistent across inputs before padding
    if data_mask is not None:
         if data_mask.shape != original_shape:
              raise ValueError("Mask shape does not match image shape.")
         # Apply mask to all bands
         coarse_t0 = np.where(data_mask[np.newaxis, :, :], coarse_t0, cfg.IMG_NODATA)
         coarse_t1 = np.where(data_mask[np.newaxis, :, :], coarse_t1, cfg.IMG_NODATA)
         fine_t0 = np.where(data_mask[np.newaxis, :, :], fine_t0, cfg.IMG_NODATA)

    # 2. Apply scaling factors (as done in original script)
    # It's generally better to do this *after* loading and masking.
    with Timer("Apply Scaling"):
        coarse_t0 = (coarse_t0 + cfg.ADD_FACTOR) * cfg.MUL_FACTOR
        coarse_t1 = (coarse_t1 + cfg.ADD_FACTOR) * cfg.MUL_FACTOR
        fine_t0 = (fine_t0 + cfg.ADD_FACTOR) * cfg.MUL_FACTOR
        # Re-apply mask in case scaling turned non-nodata into nodata, or vice-versa if factors are weird
        if data_mask is not None:
             coarse_t0 = np.where(data_mask[np.newaxis, :, :], coarse_t0, cfg.IMG_NODATA)
             coarse_t1 = np.where(data_mask[np.newaxis, :, :], coarse_t1, cfg.IMG_NODATA)
             fine_t0 = np.where(data_mask[np.newaxis, :, :], fine_t0, cfg.IMG_NODATA)
        # Also ensure any original IMG_NODATA values remain so after scaling
        coarse_t0[coarse_t0 == (cfg.IMG_NODATA + cfg.ADD_FACTOR) * cfg.MUL_FACTOR] = cfg.IMG_NODATA
        coarse_t1[coarse_t1 == (cfg.IMG_NODATA + cfg.ADD_FACTOR) * cfg.MUL_FACTOR] = cfg.IMG_NODATA
        fine_t0[fine_t0 == (cfg.IMG_NODATA + cfg.ADD_FACTOR) * cfg.MUL_FACTOR] = cfg.IMG_NODATA


    # 3. Calculate Similarity Threshold (using original fine_t0 before padding)
    with Timer("Similarity Threshold"):
        sim_threshold = calculate_similarity_threshold(fine_t0) # Pass unpadded

    # 4. Pad images
    with Timer("Pad Data"):
        pad_width = ((0, 0), (cfg.MID_IDX, cfg.MID_IDX), (cfg.MID_IDX, cfg.MID_IDX))
        # Use 'constant' padding with the defined NODATA value
        coarse_t0_pad = np.pad(coarse_t0, pad_width, mode='constant', constant_values=cfg.IMG_NODATA)
        coarse_t1_pad = np.pad(coarse_t1, pad_width, mode='constant', constant_values=cfg.IMG_NODATA)
        fine_t0_pad = np.pad(fine_t0, pad_width, mode='constant', constant_values=cfg.IMG_NODATA)

    # 5. Calculate Spectral and Temporal Distances (on padded data)
    with Timer("Distance Calculations"):
        # Spectral distance (Fine t0 vs Coarse t0)
        _, spec_dist = spectral_distance(fine_t0_pad, coarse_t0_pad)
        # Temporal distance/difference (Coarse t1 vs Coarse t0)
        temp_diff, temp_dist = spectral_distance(coarse_t1_pad, coarse_t0_pad)

    # 6. Calculate Spatial Distance Weights
    with Timer("Spatial Distance Weights"):
        spat_dist_weights = spatial_distance_weights() # Only needs to be calculated once

    # 7. Combine into the Ma matrix (C, 4, H_pad, W_pad)
    # Make sure it's C-contiguous for efficient CUDA access
    with Timer("Combine Matrix"):
        Ma = np.stack(
            [fine_t0_pad, spec_dist, temp_dist, temp_diff], axis=1 # Stack along a new axis=1
        ).astype(cfg.T_FLOAT)
        Ma = np.ascontiguousarray(Ma)

    print(f"\tPrepared Matrix Ma shape: {Ma.shape}")

    return Ma, sim_threshold, spat_dist_weights, original_shape, num_channels