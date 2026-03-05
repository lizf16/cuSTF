# cuSTFold/preprocessing/resampling.py
# Description: Functions for resampling image data (downscaling/upscaling).
# 说明: 用于重采样影像数据（降尺度/升尺度）的功能函数。

import numpy as np
import warnings
try:
    # Use scikit-image for reliable resampling
    from skimage.transform import downscale_local_mean as skimage_downscale
    from skimage.transform import resize as skimage_resize
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False
    warnings.warn("scikit-image not found. Resampling functions will be disabled.")
    # Define dummy functions if skimage not available
    def skimage_downscale(image, factors, cval=0): return image
    def skimage_resize(image, output_shape, order=1, mode='reflect', cval=0, clip=True, preserve_range=False, anti_aliasing=None, anti_aliasing_sigma=None): return image

from .. import config_global as cfg # Use global config

def downscale_local_mean(image_hwc, scale_factor):
    """
    Downscales an image (H, W, C) using local mean averaging.
    使用局部均值平均对影像 (H, W, C) 进行降尺度。

    Requires scikit-image.
    需要 scikit-image。

    Args:
        image_hwc (np.ndarray): Input image array (H, W, C). 输入影像数组 (H, W, C)。
        scale_factor (int): Integer factor by which to downscale height and width.
                            高度和宽度降尺度的整数因子。

    Returns:
        np.ndarray: Downscaled image array (Hc, Wc, C). 降尺度后的影像数组 (Hc, Wc, C)。

    Raises:
        ImportError: If scikit-image is not installed. 如果 scikit-image 未安装。
        ValueError: If input dimensions are incorrect or scale_factor is invalid. 如果输入维度不正确或 scale_factor 无效。
    """
    if not SKIMAGE_AVAILABLE:
        raise ImportError("scikit-image is required for downscale_local_mean.")
    if image_hwc.ndim != 3:
        raise ValueError("Input image for downscaling must be 3D (H, W, C).")
    if not isinstance(scale_factor, int) or scale_factor < 1:
        raise ValueError("scale_factor must be a positive integer.")
    if scale_factor == 1:
        return image_hwc # No downscaling needed

    factors = (scale_factor, scale_factor, 1) # Don't downscale channel dimension
    # Ensure input is float for averaging precision
    return skimage_downscale(image_hwc.astype(np.float64), factors=factors).astype(cfg.T_FLOAT)

def resize_image_cpu(image, output_shape, order=1, anti_aliasing=True):
    """
    Resizes an image using CPU-based interpolation (skimage.transform.resize).
    使用基于 CPU 的插值 (skimage.transform.resize) 调整影像大小。

    Requires scikit-image.
    需要 scikit-image。

    Args:
        image (np.ndarray): Input image array (H, W, C or C, H, W or H, W). 输入影像数组。
        output_shape (tuple): Desired output shape (H_new, W_new) or (C, H_new, W_new).
                              期望的输出形状 (H_new, W_new) 或 (C, H_new, W_new)。
        order (int): Interpolation order (0: Nearest, 1: Bilinear, 3: Bicubic, etc.).
                     插值阶数（0: 最近邻, 1: 双线性, 3: 双三次等）。
        anti_aliasing (bool): Whether to apply anti-aliasing filter before downscaling.
                              是否在降尺度前应用抗锯齿滤波器。

    Returns:
        np.ndarray: Resized image array with dtype float64 (convert if needed).
                    调整大小后的影像数组，数据类型为 float64（如果需要，请转换）。
    """
    if not SKIMAGE_AVAILABLE:
        raise ImportError("scikit-image is required for resize_image_cpu.")

    # Note: skimage.resize typically expects float images in [0, 1] or [-1, 1]
    # It outputs float64 by default. preserve_range=True helps maintain value range.
    # Handle different input dimensions (assume CHW if first dim is smallest)
    original_shape = image.shape
    is_chw = False
    if image.ndim == 3 and original_shape[0] < original_shape[1] and original_shape[0] < original_shape[2]:
        is_chw = True
        image_to_resize = np.transpose(image, (1, 2, 0)) # Convert to HWC for resize
        if len(output_shape) == 3: # Expecting (H_new, W_new) for spatial dims
            target_spatial_shape = output_shape[1:]
        elif len(output_shape) == 2:
            target_spatial_shape = output_shape
        else: raise ValueError("Invalid output_shape for CHW input.")
    elif image.ndim == 3: # Assume HWC
        image_to_resize = image
        if len(output_shape) == 3: target_spatial_shape = output_shape[:2] # Use first two dims
        elif len(output_shape) == 2: target_spatial_shape = output_shape
        else: raise ValueError("Invalid output_shape for HWC input.")
    elif image.ndim == 2: # HW
        image_to_resize = image
        if len(output_shape) != 2: raise ValueError("output_shape must be (H, W) for 2D input.")
        target_spatial_shape = output_shape
    else:
        raise ValueError("Input image must be 2D or 3D.")

    # Perform resize
    resized_image = skimage_resize(image_to_resize, target_spatial_shape, order=order,
                                   preserve_range=True, # Keep original value range
                                   anti_aliasing=anti_aliasing)

    # Transpose back if original was CHW
    if is_chw:
        resized_image = np.transpose(resized_image, (2, 0, 1)) # Back to CHW

    # Convert back to original or standard float type
    return resized_image.astype(cfg.T_FLOAT)

# Note: GPU-based resizing (e.g., bilinear) is complex in Numba CUDA.
# It often requires manual implementation or using libraries like CuPy with cupyx.scipy.ndimage.zoom
# For this framework, CPU resizing is used when needed between steps (like in original Fit-FC).