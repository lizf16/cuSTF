# cuSTFold/preprocessing/scaling.py
# Description: Functions for scaling image data.
# 说明: 用于缩放影像数据的功能函数。

import numpy as np
from .. import config_global as cfg # Use global config

def scale_to_01(data, add=cfg.SCALE_FACTOR_ADD, mul=cfg.SCALE_FACTOR_MUL):
    """
    Scales data assumed to be in [-1, 1] to [0, 1] using global config defaults.
    使用全局配置默认值将假定在 [-1, 1] 范围内的数据缩放到 [0, 1]。

    Args:
        data (np.ndarray): Input data array. 输入数据数组。
        add (float): Additive factor. 加法因子。
        mul (float): Multiplicative factor. 乘法因子。

    Returns:
        np.ndarray: Scaled data array (float32). 缩放后的数据数组 (float32)。
    """
    # Ensure float calculation and correct type
    return (data.astype(np.float32) + float(add)) * float(mul)

def scale_from_01(data, add=cfg.SCALE_FACTOR_ADD, mul=cfg.SCALE_FACTOR_MUL):
    """
    Scales data from [0, 1] back to original range (inverse of scale_to_01).
    将 [0, 1] 范围内的数据缩放回原始范围（scale_to_01 的逆运算）。

    Args:
        data (np.ndarray): Input data array (scaled [0, 1]). 输入数据数组（已缩放至 [0, 1]）。
        add (float): Additive factor used in original scaling. 原始缩放中使用的加法因子。
        mul (float): Multiplicative factor used in original scaling. 原始缩放中使用的乘法因子。

    Returns:
        np.ndarray: Data array in original scale (float32). 原始尺度的数据数组 (float32)。
    """
    # Ensure float calculation and correct type
    if float(mul) == 0:
        raise ValueError("Multiplicative factor cannot be zero for inverse scaling.")
    return (data.astype(np.float32) / float(mul)) - float(add)

# Add other potential scaling functions here if needed, e.g., min-max scaling
# def scale_min_max(data, min_out=0.0, max_out=1.0):
#     min_in = np.min(data)
#     max_in = np.max(data)
#     if max_in == min_in:
#         return np.full_like(data, min_out, dtype=np.float32)
#     return min_out + ((data - min_in) * (max_out - min_out) / (max_in - min_in))