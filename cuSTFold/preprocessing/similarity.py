# cuSTFold/preprocessing/similarity.py
# Description: Functions related to pixel similarity calculation.
# 说明: 与像素相似性计算相关的功能函数。

import numpy as np
import warnings
from .. import config_global as cfg # Use global config

def calculate_similarity_threshold(fine_image_chw, num_classes=cfg.STARFM_NUM_CLASSES, DIY=True):
    """
    Calculates the similarity threshold based on standard deviation per channel.
    根据每个通道的标准差计算相似性阈值。

    Assumes input is (C, H, W) and scaled [0, 1], potentially containing nodata.
    假设输入是 (C, H, W) 并且已缩放至 [0, 1]，可能包含 nodata。

    Args:
        fine_image_chw (np.ndarray): Fine resolution image (C, H, W). 精细分辨率影像。
        num_classes (int): Number of classes for threshold calculation. 用于阈值计算的类别数。
        DIY (bool): If True, use custom threshold calculation. 如果为 True，则使用自定义算法计算。

    Returns:
        np.ndarray: Array of similarity thresholds per channel (C,). 每个通道的相似性阈值数组 (C,)。
    """
    if DIY:
        f_img = np.where(fine_image_chw < 0, np.nan, fine_image_chw)
        st_dev = np.nanstd(f_img, axis=(1, 2))
        thresholds = (st_dev * 2.0) / float(num_classes)
        return thresholds.astype(cfg.T_FLOAT)

    C = fine_image_chw.shape[0]
    thresholds = np.zeros(C, dtype=cfg.T_FLOAT)

    for c in range(C):
        band_data = fine_image_chw[c, :, :]
        # Calculate standard deviation ignoring potential nodata values
        valid_pixels = band_data[band_data != cfg.IMG_NODATA]
        if valid_pixels.size > 1: # Need at least 2 points for std dev
            st_dev = np.std(valid_pixels)
            thresholds[c] = (st_dev * 2.0) / float(num_classes)
        elif valid_pixels.size == 1:
             thresholds[c] = 0.0 # Std dev is 0 for single point
             warnings.warn(f"Only one valid pixel found in channel {c} for similarity threshold calculation. Setting threshold to 0.")
        else:
             thresholds[c] = np.inf # Or 0? If no valid pixels, threshold is meaningless. Let's use Inf.
             warnings.warn(f"No valid pixels found in channel {c} for similarity threshold calculation. Setting threshold to infinity.")

    # print(f'\tCalculated Similarity Thresholds: {thresholds}')
    return thresholds.astype(cfg.T_FLOAT)

def spectral_distance(im0_chw, im1_chw):
    """
    Calculate spectral difference and spectral distance.
    计算光谱差异和光谱距离。
    Distance = abs(difference) + 1.0 to avoid zero weights later.
    距离 = abs(差异) + 1.0，以避免后续权重为零。

    Args:
        im0_chw (np.ndarray): First image (C, H, W). 第一个影像。
        im1_chw (np.ndarray): Second image (C, H, W). 第二个影像。

    Returns:
        tuple: (np.ndarray, np.ndarray)
            - spec_diff: Spectral difference (im0 - im1). 光谱差异。
            - spec_dist: Spectral distance (abs(diff) + 1.0). 光谱距离。
    """
    if im0_chw.shape != im1_chw.shape:
        raise ValueError("Input image shapes must match for spectral distance calculation.")
    spec_diff = im0_chw - im1_chw
    # Add 1.0 to prevent division by zero in weight calculation later.
    spec_dist = np.abs(spec_diff) + 1.0
    return spec_diff.astype(cfg.T_FLOAT), spec_dist.astype(cfg.T_FLOAT)

def spatial_distance_weights(window_size):
    """
    Calculate spatial distance weights for a square window.
    计算方形窗口的空间距离权重。
    Weight = 1.0 + (distance_from_center / half_window_size)

    Args:
        window_size (int): The full size of the square window (must be odd). 方形窗口的完整尺寸（必须是奇数）。

    Returns:
        np.ndarray: 2D array (window_size, window_size) of spatial distance weights. 空间距离权重的二维数组。
    """
    if not isinstance(window_size, int) or window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer.")

    mid_idx = window_size // 2
    if mid_idx == 0: # Handle 1x1 window
        return np.ones((1, 1), dtype=cfg.T_FLOAT)

    y, x = np.mgrid[0:window_size, 0:window_size]
    center_dist = np.sqrt((x - mid_idx)**2 + (y - mid_idx)**2)

    # Add 1.0 as per original STARFM formula to ensure weight is >= 1
    # Add epsilon to mid_idx division for numerical stability if mid_idx could be 0 (though prevented by check)
    rel_spat_dist = (center_dist / (float(mid_idx) + 1e-9)) + 1.0

    return np.ascontiguousarray(rel_spat_dist, dtype=cfg.T_FLOAT)