# spatiotemporal_fusion/core/common_kernels.py
import numba as nb
import numba.cuda

@nb.cuda.jit(device=True, inline=True)
def clip_gpu(val, min_val, max_val):
    """Clips a value within the specified range on the GPU."""
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    else:
        return val

# Add other common device functions if needed (e.g., specific math operations)