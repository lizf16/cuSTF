# fitfc_core_cuda.py
import numba as nb
import numba.cuda
import numpy as np
import math
from utils import Timer # Assuming Timer class is in utils.py
import fitFC.config as cfg # Use config for constants

# --- 本地常量定义 (解决 local.array 编译错误) ---
# 这个值必须与 config.py 中的 SIMILAR_NUM 匹配
# 或者根据需要调整，但必须是字面常量
_SIMILAR_NUM_CONST = 20 # 直接使用 config.py 中的值

# ===================================================================
# CUDA Device Functions
# ===================================================================
# ... (clip_gpu, linear_regression_3x3_gpu 函数保持不变) ...
@nb.cuda.jit(device=True, inline=True)
def clip_gpu(val, min_val, max_val):
    """Clips a value within the specified range on the GPU."""
    if val < min_val:
        return min_val
    elif val > max_val:
        return max_val
    else:
        return val

@nb.cuda.jit(device=True, inline=True)
def linear_regression_3x3_gpu(X_pad, Y_pad, row_c, col_c, c):
    """
    Performs 3x3 simple linear regression (y = a*x + b) on GPU.
    Assumes X_pad, Y_pad are coarse images padded by RM_WIN_MID (1).
    (row_c, col_c) are top-left coordinates of the 3x3 window in padded space.
    """
    N = 9 # 3x3 window size
    sum_x = cfg.T_FLOAT(0.0)
    sum_y = cfg.T_FLOAT(0.0)
    sum_xy = cfg.T_FLOAT(0.0)
    sum_xx = cfg.T_FLOAT(0.0)

    # Unrolled loop for 3x3 window
    for i in range(3): # RM_WIN_SIZE
        for j in range(3): # RM_WIN_SIZE
            x_val = X_pad[row_c + i, col_c + j, c]
            y_val = Y_pad[row_c + i, col_c + j, c]
            sum_x += x_val
            sum_y += y_val
            sum_xy += x_val * y_val
            sum_xx += x_val * x_val

    denominator = cfg.T_FLOAT(N) * sum_xx - sum_x * sum_x
    # Add epsilon to prevent division by very small numbers near zero
    if abs(denominator) < 1e-9:
        a = cfg.T_FLOAT(0.0)
        # If slope is zero, intercept is mean of Y
        b = sum_y / cfg.T_FLOAT(N)
    else:
        a = (cfg.T_FLOAT(N) * sum_xy - sum_x * sum_y) / denominator
        b = (sum_y - a * sum_x) / cfg.T_FLOAT(N)

    # Calculate residual at the center pixel of the window
    # Center coords in padded space: (row_c + 1, col_c + 1)
    center_x = X_pad[row_c + cfg.RM_WIN_MID, col_c + cfg.RM_WIN_MID, c]
    center_y = Y_pad[row_c + cfg.RM_WIN_MID, col_c + cfg.RM_WIN_MID, c]
    residual = center_y - (a * center_x + b)

    return a, b, residual

# ===================================================================
# CUDA Kernels
# ===================================================================

@nb.cuda.jit(fastmath=False)
def select_similar_pixels_kernel(F_t1_pad,           # Fine res t1, padded (H_f_pad, W_f_pad, C)
                                 d_distances_flat,   # Precomputed spatial distances (SIMILAR_WIN_SIZE*SIMILAR_WIN_SIZE,)
                                 similar_indices,    # Output: (H_f, W_f, k) - uint16 for flat index
                                 similar_weights,    # Output: (H_f, W_f, k) - float32
                                 H_f, W_f, C,        # Fine image dimensions (unpadded)
                                 SIMILAR_WIN_SIZE,   # Similarity window size (e.g., 51) - Passed as arg
                                 SIMILAR_WIN_MID,    # Similarity window mid index (e.g., 25) - Passed as arg
                                 SIMILAR_NUM):       # k - number of similar pixels - Passed as arg
    """
    Finds the k most similar pixels within a window for each fine pixel.
    Grid: (H_f, W_f)
    """
    row, col = nb.cuda.grid(2)

    if row < H_f and col < W_f:
        # --- 使用本地常量 _SIMILAR_NUM_CONST 定义 local array ---
        local_top_k_dist = nb.cuda.local.array(_SIMILAR_NUM_CONST, dtype=cfg.T_FLOAT)
        local_top_k_indices = nb.cuda.local.array(_SIMILAR_NUM_CONST, dtype=nb.uint16)

        # Initialize Top-K arrays
        init_val = cfg.T_FLOAT(C + 1.0)
        for k in range(_SIMILAR_NUM_CONST): # 使用本地常量
            local_top_k_dist[k] = init_val
            local_top_k_indices[k] = 0

        # Center pixel coordinates
        center_row_pad = row + SIMILAR_WIN_MID
        center_col_pad = col + SIMILAR_WIN_MID

        # Iterate through the similarity window
        for i in range(SIMILAR_WIN_SIZE):
            for j in range(SIMILAR_WIN_SIZE):
                # Calculate MAD
                mad = cfg.T_FLOAT(0.0)
                neighbor_row_pad = row + i
                neighbor_col_pad = col + j
                for chan in range(C):
                    center_val = F_t1_pad[center_row_pad, center_col_pad, chan]
                    neighbor_val = F_t1_pad[neighbor_row_pad, neighbor_col_pad, chan]
                    mad += abs(center_val - neighbor_val)
                mad /= cfg.T_FLOAT(C)

                flat_idx = nb.uint16(i * SIMILAR_WIN_SIZE + j)

                # Top-K Insertion Sort (using _SIMILAR_NUM_CONST)
                if mad < local_top_k_dist[_SIMILAR_NUM_CONST - 1]:
                    pos = _SIMILAR_NUM_CONST - 1
                    while pos > 0 and mad < local_top_k_dist[pos - 1]:
                        local_top_k_dist[pos] = local_top_k_dist[pos - 1]
                        local_top_k_indices[pos] = local_top_k_indices[pos - 1]
                        pos -= 1
                    local_top_k_dist[pos] = mad
                    local_top_k_indices[pos] = flat_idx

        # Calculate Weights
        # Write indices first (up to SIMILAR_NUM passed as argument)
        # Note: local arrays have size _SIMILAR_NUM_CONST, output arrays have size SIMILAR_NUM
        # Ensure SIMILAR_NUM <= _SIMILAR_NUM_CONST
        for k in range(SIMILAR_NUM): # 循环边界使用传入的参数 SIMILAR_NUM
            similar_indices[row, col, k] = local_top_k_indices[k]

        sum_reciprocal_dist = cfg.T_FLOAT(0.0)
        # Use another local array for temporary weights if SIMILAR_NUM can vary
        # Or assume SIMILAR_NUM is always _SIMILAR_NUM_CONST for simplicity here
        temp_weights = nb.cuda.local.array(_SIMILAR_NUM_CONST, dtype=cfg.T_FLOAT)

        for k in range(SIMILAR_NUM): # 循环边界使用传入的参数 SIMILAR_NUM
            idx_k = local_top_k_indices[k]
            spatial_dist_weight = cfg.T_FLOAT(1.0) / d_distances_flat[idx_k]
            temp_weights[k] = spatial_dist_weight
            sum_reciprocal_dist += spatial_dist_weight

        if sum_reciprocal_dist > 1e-9:
            for k in range(SIMILAR_NUM): # 循环边界使用传入的参数 SIMILAR_NUM
                similar_weights[row, col, k] = temp_weights[k] / sum_reciprocal_dist
        else:
             equal_weight = cfg.T_FLOAT(1.0) / cfg.T_FLOAT(SIMILAR_NUM) # 使用传入的 SIMILAR_NUM
             for k in range(SIMILAR_NUM): # 循环边界使用传入的参数 SIMILAR_NUM
                 similar_weights[row, col, k] = equal_weight


# ... (regression_and_residual_kernel 保持不变) ...
@nb.cuda.jit(fastmath=False)
def regression_and_residual_kernel(C_t1_coarse_pad, # Coarse t1, padded (Hc_pad, Wc_pad, C)
                                   C_t2_coarse_pad, # Coarse t2, padded (Hc_pad, Wc_pad, C)
                                   a_coarse,        # Output: (Hc, Wc, C) - Regression slope
                                   b_coarse,        # Output: (Hc, Wc, C) - Regression intercept
                                   r_coarse,        # Output: (Hc, Wc, C) - Regression residual at center
                                   Hc, Wc, C):      # Coarse image dimensions (unpadded)
    """
    Calculates regression coefficients (a, b) and residual (r) for each coarse pixel.
    Grid: (Hc, Wc, C)
    """
    row_c, col_c, chan = nb.cuda.grid(3)

    if row_c < Hc and col_c < Wc and chan < C:
        # Call the 3x3 regression device function
        # Input coordinates are top-left of window in padded space
        a, b, r = linear_regression_3x3_gpu(C_t1_coarse_pad, C_t2_coarse_pad,
                                            row_c, col_c, chan)

        # Write results to global memory (corresponding to unpadded coords)
        a_coarse[row_c, col_c, chan] = a
        b_coarse[row_c, col_c, chan] = b
        r_coarse[row_c, col_c, chan] = r


# ... (prediction_kernel 保持不变, 注意它接收 SIMILAR_NUM 作为参数) ...
@nb.cuda.jit(fastmath=False)
def prediction_kernel(F_t1,              # Fine res t1, unpadded (H_f, W_f, C)
                      a_coarse,        # Coarse slope (Hc, Wc, C)
                      b_coarse,        # Coarse intercept (Hc, Wc, C)
                      r_coarse,        # Coarse residual (Hc, Wc, C)
                      similar_indices, # Similar pixel indices (H_f, W_f, k)
                      similar_weights, # Similar pixel weights (H_f, W_f, k)
                      F_t2_pred,       # Output: Final prediction (H_f, W_f, C)
                      H_f, W_f, C,     # Fine dimensions
                      Hc, Wc,          # Coarse dimensions
                      scale_factor,    # Upscaling factor
                      SIMILAR_WIN_SIZE,# Similarity window size (used for index conversion)
                      SIMILAR_WIN_MID, # Mid index for similarity window
                      SIMILAR_NUM):    # k - Number of similar pixels to use
    """
    Calculates the final Fit-FC prediction for each fine pixel.
    Includes implicit upsampling, spatial filtering, and residual compensation.
    Grid: (H_f, W_f, C)
    """
    row, col, chan = nb.cuda.grid(3)

    if row < H_f and col < W_f and chan < C:
        # --- Implicit Upsampling of a, b, r (Nearest Neighbor) ---
        row_c = row // scale_factor
        col_c = col // scale_factor
        row_c = min(row_c, Hc - 1)
        col_c = min(col_c, Wc - 1)

        a = a_coarse[row_c, col_c, chan]
        b = b_coarse[row_c, col_c, chan]
        r_center = r_coarse[row_c, col_c, chan] # Nearest neighbor residual

        # --- Spatial Filtering (SF) & Residual Compensation (RC) ---
        sf_sum = cfg.T_FLOAT(0.0)
        rc_sum = cfg.T_FLOAT(0.0)

        # Iterate k times (SIMILAR_NUM passed as argument)
        for k in range(SIMILAR_NUM):
            neighbor_flat_idx = similar_indices[row, col, k]
            weight_k = similar_weights[row, col, k]

            # Convert flat window index to 2D window offsets
            offset_i = neighbor_flat_idx // SIMILAR_WIN_SIZE # Use passed SIMILAR_WIN_SIZE
            offset_j = neighbor_flat_idx % SIMILAR_WIN_SIZE  # Use passed SIMILAR_WIN_SIZE

            # Calculate absolute fine-resolution coordinates of the neighbor
            neighbor_row = row + offset_i - SIMILAR_WIN_MID
            neighbor_col = col + offset_j - SIMILAR_WIN_MID

            # Boundary Handling (clamping)
            neighbor_row = clip_gpu(neighbor_row, 0, H_f - 1)
            neighbor_col = clip_gpu(neighbor_col, 0, W_f - 1)

            # Calculate Neighbor's RM Prediction
            neighbor_row_c = neighbor_row // scale_factor
            neighbor_col_c = neighbor_col // scale_factor
            neighbor_row_c = min(neighbor_row_c, Hc - 1)
            neighbor_col_c = min(neighbor_col_c, Wc - 1)

            a_n = a_coarse[neighbor_row_c, neighbor_col_c, chan]
            b_n = b_coarse[neighbor_row_c, neighbor_col_c, chan]
            f_t1_neighbor = F_t1[neighbor_row, neighbor_col, chan]
            rm_pred_neighbor = a_n * f_t1_neighbor + b_n
            sf_sum += weight_k * rm_pred_neighbor

            # Get Neighbor's Residual (Nearest Neighbor)
            r_neighbor = r_coarse[neighbor_row_c, neighbor_col_c, chan]
            rc_sum += weight_k * r_neighbor

        # Final Prediction
        final_val = sf_sum + rc_sum
        final_val_clipped = clip_gpu(final_val, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)
        F_t2_pred[row, col, chan] = final_val_clipped


# ===================================================================
# Launcher Function (保持不变)
# ===================================================================
def fit_fc_optimized_cuda(F_t1, C_t1_coarse, C_t2_coarse, scale_factor):
    """
    Executes the optimized Fit-FC algorithm on the GPU using Numba.
    (代码与上一版本相同，无需修改)
    """
    H_f, W_f, C = F_t1.shape
    Hc, Wc, _ = C_t1_coarse.shape
    print(f"Fine Res: {H_f}x{W_f}x{C}, Coarse Res: {Hc}x{Wc}x{C}, Scale: {scale_factor}")
    # 使用 config 中的值打印参数
    print(f"RM Win: {cfg.RM_WIN_SIZE}, Similar Win: {cfg.SIMILAR_WIN_SIZE}, Similar k: {cfg.SIMILAR_NUM}")

    # --- 1. Precompute Spatial Distances (CPU) ---
    with Timer("Precompute Spatial Distances", indent=1):
        rows_grid, cols_grid = np.mgrid[0:cfg.SIMILAR_WIN_SIZE, 0:cfg.SIMILAR_WIN_SIZE]
        distances = np.sqrt(np.square(rows_grid - cfg.SIMILAR_WIN_MID) +
                            np.square(cols_grid - cfg.SIMILAR_WIN_MID))
        distances_norm = 1.0 + distances / (cfg.SIMILAR_WIN_MID + 1e-9)
        distances_flat = distances_norm.flatten().astype(cfg.T_FLOAT)

    # --- 2. Padding (CPU) ---
    with Timer("Padding Input Arrays", indent=1):
        F_t1_pad = np.pad(F_t1,
                          pad_width=((cfg.SIMILAR_WIN_MID, cfg.SIMILAR_WIN_MID),
                                     (cfg.SIMILAR_WIN_MID, cfg.SIMILAR_WIN_MID),
                                     (0, 0)),
                          mode="reflect")
        C_t1_coarse_pad = np.pad(C_t1_coarse,
                                 pad_width=((cfg.RM_WIN_MID, cfg.RM_WIN_MID),
                                            (cfg.RM_WIN_MID, cfg.RM_WIN_MID),
                                            (0, 0)),
                                 mode="reflect")
        C_t2_coarse_pad = np.pad(C_t2_coarse,
                                 pad_width=((cfg.RM_WIN_MID, cfg.RM_WIN_MID),
                                            (cfg.RM_WIN_MID, cfg.RM_WIN_MID),
                                            (0, 0)),
                                 mode="reflect")

    # --- 3. Data Transfer to GPU ---
    with Timer("Data Transfer to GPU", indent=1):
        d_F_t1 = nb.cuda.to_device(np.ascontiguousarray(F_t1))
        d_F_t1_pad = nb.cuda.to_device(np.ascontiguousarray(F_t1_pad))
        d_C_t1_coarse_pad = nb.cuda.to_device(np.ascontiguousarray(C_t1_coarse_pad))
        d_C_t2_coarse_pad = nb.cuda.to_device(np.ascontiguousarray(C_t2_coarse_pad))
        d_distances_flat = nb.cuda.to_device(distances_flat)

        # Allocate output arrays on GPU using cfg.SIMILAR_NUM
        d_similar_indices = nb.cuda.device_array((H_f, W_f, cfg.SIMILAR_NUM), dtype=np.uint16)
        d_similar_weights = nb.cuda.device_array((H_f, W_f, cfg.SIMILAR_NUM), dtype=cfg.T_FLOAT)
        d_a_coarse = nb.cuda.device_array((Hc, Wc, C), dtype=cfg.T_FLOAT)
        d_b_coarse = nb.cuda.device_array((Hc, Wc, C), dtype=cfg.T_FLOAT)
        d_r_coarse = nb.cuda.device_array((Hc, Wc, C), dtype=cfg.T_FLOAT)
        d_F_t2_pred = nb.cuda.device_array((H_f, W_f, C), dtype=cfg.T_FLOAT)

    # --- 4. Launch Kernel 1: Select Similar Pixels ---
    with Timer("Kernel 1: Select Similar Pixels", indent=1):
        threads_per_block_2d = (cfg.CUDA_BLOCK_DIM_XY_16, cfg.CUDA_BLOCK_DIM_XY_16)
        blocks_per_grid_x = (H_f + threads_per_block_2d[0] - 1) // threads_per_block_2d[0]
        blocks_per_grid_y = (W_f + threads_per_block_2d[1] - 1) // threads_per_block_2d[1]
        blocks_per_grid_2d = (blocks_per_grid_x, blocks_per_grid_y)

        # 传递 config 中的 SIMILAR_WIN_SIZE, SIMILAR_WIN_MID, SIMILAR_NUM
        select_similar_pixels_kernel[blocks_per_grid_2d, threads_per_block_2d](
            d_F_t1_pad,
            d_distances_flat,
            d_similar_indices,
            d_similar_weights,
            H_f, W_f, C,
            cfg.SIMILAR_WIN_SIZE,
            cfg.SIMILAR_WIN_MID,
            cfg.SIMILAR_NUM # 传递 k 值
        )
        nb.cuda.synchronize()

    # --- 5. Launch Kernel 2: Regression and Residual ---
    with Timer("Kernel 2: Regression and Residual", indent=1):
        threads_per_block_3d_c = (cfg.CUDA_BLOCK_DIM_XY_8, cfg.CUDA_BLOCK_DIM_XY_8, cfg.CUDA_BLOCK_DIM_Z)
        blocks_per_grid_cx = (Hc + threads_per_block_3d_c[0] - 1) // threads_per_block_3d_c[0]
        blocks_per_grid_cy = (Wc + threads_per_block_3d_c[1] - 1) // threads_per_block_3d_c[1]
        blocks_per_grid_3d_c = (blocks_per_grid_cx, blocks_per_grid_cy, C)

        regression_and_residual_kernel[blocks_per_grid_3d_c, threads_per_block_3d_c](
            d_C_t1_coarse_pad,
            d_C_t2_coarse_pad,
            d_a_coarse,
            d_b_coarse,
            d_r_coarse,
            Hc, Wc, C
        )
        nb.cuda.synchronize()

    # --- 6. Launch Kernel 3: Final Prediction ---
    with Timer("Kernel 3: Final Prediction", indent=1):
        threads_per_block_3d_f = (cfg.CUDA_BLOCK_DIM_XY_16, cfg.CUDA_BLOCK_DIM_XY_16, cfg.CUDA_BLOCK_DIM_Z)
        blocks_per_grid_fx = (H_f + threads_per_block_3d_f[0] - 1) // threads_per_block_3d_f[0]
        blocks_per_grid_fy = (W_f + threads_per_block_3d_f[1] - 1) // threads_per_block_3d_f[1]
        blocks_per_grid_3d_f = (blocks_per_grid_fx, blocks_per_grid_fy, C)

        # 传递 config 中的 SIMILAR_WIN_SIZE, SIMILAR_WIN_MID, SIMILAR_NUM
        prediction_kernel[blocks_per_grid_3d_f, threads_per_block_3d_f](
            d_F_t1,
            d_a_coarse,
            d_b_coarse,
            d_r_coarse,
            d_similar_indices,
            d_similar_weights,
            d_F_t2_pred,
            H_f, W_f, C,
            Hc, Wc,
            scale_factor,
            cfg.SIMILAR_WIN_SIZE, # 传递窗口大小
            cfg.SIMILAR_WIN_MID,  # 传递窗口中心
            cfg.SIMILAR_NUM       # 传递 k 值
        )
        nb.cuda.synchronize()

    # --- 7. Data Transfer back to CPU ---
    with Timer("Data Transfer back to CPU", indent=1):
        F_t2_pred_host = d_F_t2_pred.copy_to_host()

    # --- 8. Clean up GPU memory (optional but good practice) ---
    # del d_F_t1, d_F_t1_pad, d_C_t1_coarse_pad, d_C_t2_coarse_pad
    # del d_distances_flat, d_similar_indices, d_similar_weights
    # del d_a_coarse, d_b_coarse, d_r_coarse, d_F_t2_pred
    # nb.cuda.current_context().deallocations.clear() # Or use cfg.clear_cuda_cache()

    return F_t2_pred_host
