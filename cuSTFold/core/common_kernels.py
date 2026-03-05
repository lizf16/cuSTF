# cuSTFold/core/common_kernels.py
# Description: Common CUDA device functions used by multiple algorithms.
# 说明: 多个算法使用的通用 CUDA 设备函数。

import numba as nb
import numba.cuda
# Import config relative to package structure
from .. import config_global as cfg

@nb.cuda.jit(device=True, inline=True, cache=True)
def clip_gpu(val, min_val=cfg.INTERNAL_MIN_VAL, max_val=cfg.INTERNAL_MAX_VAL):
    """
    Clips a value within the specified range on the GPU using global defaults.
    在 GPU 上使用全局默认值将值裁剪到指定范围内。

    Args:
        val (float): Value to clip. 要裁剪的值。
        min_val (float): Minimum allowed value. 允许的最小值。
        max_val (float): Maximum allowed value. 允许的最大值。

    Returns:
        float: Clipped value. 裁剪后的值。
    """
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    else:
        return val

# Add other common device functions here as needed.
# Example: A function to calculate distance might be shared.
# @nb.cuda.jit(device=True, inline=True)
# def calculate_something_on_gpu(...):
#     # ... implementation ...
#     pass