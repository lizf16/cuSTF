# spatiotemporal_fusion/preprocessing/padding.py
import numpy as np

def pad_image(image, pad_width_hw, mode='reflect'):
    """
    Pads an image (H, W, C) or (C, H, W).

    Args:
        image (np.ndarray): Input image.
        pad_width_hw (int or tuple): Padding width for height and width dims.
                                     If int, same padding applied to H and W.
                                     If tuple (pad_h, pad_w), specific padding.
        mode (str): Padding mode (e.g., 'reflect', 'symmetric', 'constant').

    Returns:
        np.ndarray: Padded image.
    """
    if isinstance(pad_width_hw, int):
        pad_h = pad_w = pad_width_hw
    elif isinstance(pad_width_hw, (tuple, list)) and len(pad_width_hw) == 2:
        pad_h, pad_w = pad_width_hw
    else:
        raise ValueError("pad_width_hw must be an int or a tuple/list of two ints")

    if image.ndim == 3:
        # Detect if C is first or last dimension
        if image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]: # Likely (C, H, W)
            pad_conf = ((0, 0), (pad_h, pad_h), (pad_w, pad_w))
        else: # Likely (H, W, C)
            pad_conf = ((pad_h, pad_h), (pad_w, pad_w), (0, 0))
    elif image.ndim == 2: # (H, W)
        pad_conf = ((pad_h, pad_h), (pad_w, pad_w))
    else:
        raise ValueError("Padding only supported for 2D or 3D images.")

    return np.pad(image, pad_conf, mode=mode)
