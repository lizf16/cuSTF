
# spatiotemporal_fusion/preprocessing/resampling.py
import numpy as np
from skimage.transform import downscale_local_mean as skimage_downscale
from skimage.transform import resize as skimage_resize

def downscale_local_mean(image_hwc, scale_factor):
    """Downscales an image (H, W, C) using local mean."""
    if image_hwc.ndim != 3:
        raise ValueError("Input image must be 3D (H, W, C)")
    factors = (scale_factor, scale_factor, 1) # Don't downscale channel dim
    return skimage_downscale(image_hwc, factors=factors)

def resize_image(image, output_shape, order=1, anti_aliasing=True):
    """Resizes an image using skimage.transform.resize."""
    # Note: skimage.resize typically expects float images in [0, 1] or [-1, 1]
    # It outputs float64 by default, might need type conversion
    return skimage_resize(image, output_shape, order=order,
                          preserve_range=True, # Keep original range
                          anti_aliasing=anti_aliasing)