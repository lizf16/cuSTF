# cuSTFold/preprocessing/padding.py
# Description: Functions for padding image arrays.
# 说明: 用于填充影像数组的功能函数。

import numpy as np
import warnings

def pad_image(image, pad_width_hw, mode='reflect', constant_values=0):
    """
    Pads a 2D (H, W) or 3D (C, H, W or H, W, C) numpy array.
    填充 2D (H, W) 或 3D (C, H, W 或 H, W, C) numpy 数组。

    Args:
        image (np.ndarray): Input image array. 输入影像数组。
        pad_width_hw (int or tuple/list): Padding width for height and width dimensions.
                                          If int, same padding applied symmetrically (pad_width_hw, pad_width_hw).
                                          If tuple/list (pad_h, pad_w), applies symmetric padding (pad_h, pad_h) and (pad_w, pad_w).
                                          高度和宽度维度的填充宽度。
                                          如果是整数，则对称应用相同的填充 (pad_width_hw, pad_width_hw)。
                                          如果是元组/列表 (pad_h, pad_w)，则应用对称填充 (pad_h, pad_h) 和 (pad_w, pad_w)。
        mode (str): Padding mode ('reflect', 'symmetric', 'constant', 'edge', etc.). See numpy.pad documentation.
                    填充模式（'reflect', 'symmetric', 'constant', 'edge' 等）。请参阅 numpy.pad 文档。
        constant_values (scalar or sequence, optional): Value(s) to use ONLY for 'constant' padding mode.
                                                        仅用于 'constant' 填充模式的值。

    Returns:
        np.ndarray: Padded image array. 填充后的影像数组。

    Raises:
        ValueError: If input dimensions are not 2D or 3D, or pad_width_hw is invalid.
                    如果输入维度不是 2D 或 3D，或者 pad_width_hw 无效。
    """
    if isinstance(pad_width_hw, int):
        pad_h = pad_w = pad_width_hw
    elif isinstance(pad_width_hw, (tuple, list)) and len(pad_width_hw) == 2:
        pad_h, pad_w = pad_width_hw
    else:
        raise ValueError("pad_width_hw must be an int or a tuple/list of two non-negative ints")

    if pad_h < 0 or pad_w < 0:
         raise ValueError("Padding widths must be non-negative.")

    pad_conf = None
    if image.ndim == 3:
        shape = image.shape
        # Heuristic for CHW vs HWC
        if shape[0] < shape[1] and shape[0] < shape[2] and shape[0] <= 100: # Likely (C, H, W)
            pad_conf = ((0, 0), (pad_h, pad_h), (pad_w, pad_w))
        elif shape[2] < shape[0] and shape[2] < shape[1] and shape[2] <= 100: # Likely (H, W, C)
            pad_conf = ((pad_h, pad_h), (pad_w, pad_w), (0, 0))
        else:
            warnings.warn(f"Ambiguous 3D shape {shape}. Assuming CHW format for padding. Verify results.")
            pad_conf = ((0, 0), (pad_h, pad_h), (pad_w, pad_w))
    elif image.ndim == 2: # (H, W)
        pad_conf = ((pad_h, pad_h), (pad_w, pad_w))
    else:
        raise ValueError(f"Padding only supported for 2D or 3D images. Got {image.ndim}D.")

    # --- FIX: Conditionally pass constant_values ---
    if mode == 'constant':
        return np.pad(image, pad_conf, mode=mode, constant_values=constant_values)
    else:
        # For other modes, do not pass constant_values
        # Check if the mode is valid first (numpy.pad will raise error anyway, but good practice)
        valid_modes = ['reflect', 'symmetric', 'edge', 'linear_ramp', 'maximum', 'mean', 'median', 'minimum', 'wrap', 'empty']
        if mode not in valid_modes:
             # numpy.pad will raise a more specific error, but we can catch it here too
             warnings.warn(f"Padding mode '{mode}' might be invalid for numpy.pad.")
        return np.pad(image, pad_conf, mode=mode)