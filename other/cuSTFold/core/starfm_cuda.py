# starfm_core_optimized.py

import numba as nb
import numba.cuda
import numpy as np
from .. import config as cfg # Still use cfg for parameters like UNCERTAINTY etc.
from utils import Timer

# --- Define constants *within this file* for Numba ---
# These MUST be literal values for shared memory shape deduction
_WINDOW_SIZE = 51 # Get value from cfg.WINDOW_SIZE
_MID_IDX = _WINDOW_SIZE // 2
_CUDA_BLOCK_DIM_X = 8   # REDUCED BLOCK DIM
_CUDA_BLOCK_DIM_Y = 8   # REDUCED BLOCK DIM
_CUDA_BLOCK_DIM_Z = 1

# Calculate tile dimensions based on local constants
_SHARED_MEM_TILE_WIDTH = _CUDA_BLOCK_DIM_X + _WINDOW_SIZE - 1
_SHARED_MEM_TILE_HEIGHT = _CUDA_BLOCK_DIM_Y + _WINDOW_SIZE - 1
_COMPONENTS_IN_SHARED = 3 # Load fine_t0, spec_dist, temp_dist ONLY

# Pre-calculate shared memory size for check
_SHARED_MEM_BYTES = _COMPONENTS_IN_SHARED * _SHARED_MEM_TILE_HEIGHT * _SHARED_MEM_TILE_WIDTH * np.dtype(cfg.T_FLOAT).itemsize
print(f"STARFM Core: Calculated Shared Memory per Block: {_SHARED_MEM_BYTES / 1024:.2f} KB for block {_CUDA_BLOCK_DIM_X}x{_CUDA_BLOCK_DIM_Y}")
if _SHARED_MEM_BYTES > 49152: # Check against 48KB
     print("WARNING: Shared memory requirement exceeds 48KB per block. May fail at runtime on some GPUs/configurations.")
# Add check for 96KB if targeting higher limits explicitly later
# elif SHARED_MEM_BYTES > 98304: # Check against 96KB
#      print("WARNING: Shared memory requirement exceeds 96KB per block...")

# ---------------------------------------------------------------------------
# Optimized CUDA Kernel using Shared Memory (Revised)
# ---------------------------------------------------------------------------
@nb.cuda.jit(fastmath=False) # Consider fastmath=True later if needed
def starfm_prediction_kernel_shared_mem_revised(Ma,          # Input Matrix (C, 4, H_pad, W_pad) Global Memory
                                                SpatDist,    # Spatial distance weights (Win, Win) Global Memory
                                                d_preds,     # Output predictions (C, H, W) Global Memory
                                                sim,         # Similarity thresholds (C,) Global Memory
                                                nodata_val,  # Nodata value
                                                spec_uncertainty, # Pass uncertainty constants
                                                temp_uncertainty, # Pass uncertainty constants
                                                channels,    # Total number of channels
                                                img_h,       # Original image height
                                                img_w):      # Original image width
    # --- 1. Calculate Global Thread Indices ---
    col, row, c = nb.cuda.grid(3)

    # --- 2. Boundary Check ---
    if row >= img_h or col >= img_w or c >= channels:
        return

    # --- 3. Define Shared Memory ---
    # Use the compile-time constants defined above for the shape!
    shared_Ma_3comp = nb.cuda.shared.array(
        shape=(_COMPONENTS_IN_SHARED, _SHARED_MEM_TILE_HEIGHT, _SHARED_MEM_TILE_WIDTH),
        dtype=cfg.T_FLOAT # Use config type here
    )

    # --- 4. Calculate Thread Position within Block ---
    tx = nb.cuda.threadIdx.x
    ty = nb.cuda.threadIdx.y

    # Block index (start coordinates) in the padded global input space
    block_start_row_global = nb.cuda.blockIdx.y * _CUDA_BLOCK_DIM_Y # Use constant block dim
    block_start_col_global = nb.cuda.blockIdx.x * _CUDA_BLOCK_DIM_X # Use constant block dim

    # --- 5. Load Data from Global Memory to Shared Memory (3 Components) ---
    load_threads_x = _CUDA_BLOCK_DIM_X
    load_threads_y = _CUDA_BLOCK_DIM_Y
    num_load_threads = load_threads_x * load_threads_y
    thread_linear_idx = ty * load_threads_x + tx

    # Iterate to load the entire shared tile
    # Note: Loop upper bound is now _SHARED_MEM_TILE_HEIGHT * _SHARED_MEM_TILE_WIDTH
    for i in range(thread_linear_idx, _SHARED_MEM_TILE_HEIGHT * _SHARED_MEM_TILE_WIDTH, num_load_threads):
         s_row = i // _SHARED_MEM_TILE_WIDTH
         s_col = i % _SHARED_MEM_TILE_WIDTH

         g_row = block_start_row_global + s_row
         g_col = block_start_col_global + s_col

         H_pad = Ma.shape[2]
         W_pad = Ma.shape[3]

         # Check global bounds *before* reading from Ma
         if g_row < H_pad and g_col < W_pad:
             # Load only the first 3 components for this position and channel
             shared_Ma_3comp[0, s_row, s_col] = Ma[c, 0, g_row, g_col] # fine_t0_pad
             shared_Ma_3comp[1, s_row, s_col] = Ma[c, 1, g_row, g_col] # spec_dist
             shared_Ma_3comp[2, s_row, s_col] = Ma[c, 2, g_row, g_col] # temp_dist
             # Component 3 (temp_diff) is NOT loaded
         else:
             # Fill shared memory with appropriate values if loading outside global bounds
             shared_Ma_3comp[0, s_row, s_col] = nodata_val # Nodata for fine_t0
             shared_Ma_3comp[1, s_row, s_col] = 1.0 # Default distance
             shared_Ma_3comp[2, s_row, s_col] = 1.0 # Default distance

    # --- 6. Synchronize ---
    nb.cuda.syncthreads()

    # --- 7. Core STARFM Computation ---
    sim_c = sim[c]

    # Center pixel indices *within the shared memory tile*
    center_s_row = ty + _MID_IDX # Use constant _MID_IDX
    center_s_col = tx + _MID_IDX # Use constant _MID_IDX

    # Get center pixel values from shared memory
    center_fine_t0 = shared_Ma_3comp[0, center_s_row, center_s_col]
    center_spec_dist = shared_Ma_3comp[1, center_s_row, center_s_col]
    center_temp_dist = shared_Ma_3comp[2, center_s_row, center_s_col]
    # center_temp_diff is NOT in shared memory

    # Check if center pixel is nodata
    center_is_nodata = (center_fine_t0 == nodata_val)

    if center_is_nodata:
         d_preds[c, row, col] = 0.0 # Or nodata_val? Consistent with original.
    else:
        # Calculate max distance thresholds using passed constants
        max_spec_dist = center_spec_dist + spec_uncertainty
        max_temp_dist = center_temp_dist + temp_uncertainty

        sum_reverse_weights = cfg.T_FLOAT(0.0)
        weighted_pred_sum = cfg.T_FLOAT(0.0)

        # Iterate through the window using shared memory for 3 components
        for i in range(_WINDOW_SIZE): # Use constant _WINDOW_SIZE
            for j in range(_WINDOW_SIZE): # Use constant _WINDOW_SIZE
                s_row = ty + i
                s_col = tx + j

                # Get neighbor values from shared memory
                neighbor_fine_t0 = shared_Ma_3comp[0, s_row, s_col]

                if neighbor_fine_t0 == nodata_val:
                    continue

                neighbor_spec_dist = shared_Ma_3comp[1, s_row, s_col]
                neighbor_temp_dist = shared_Ma_3comp[2, s_row, s_col]

                # Check similarity conditions (using shared memory values)
                is_similar_dist = (
                    (neighbor_spec_dist < max_spec_dist) and
                    (neighbor_temp_dist < max_temp_dist)
                )

                is_similar_spectral = (abs(neighbor_fine_t0 - center_fine_t0) <= sim_c)

                if not (is_similar_dist and is_similar_spectral):
                    continue

                # *** Read neighbor_temp_diff from GLOBAL memory ***
                # Calculate global coords for the neighbor
                g_row_neighbor = row + i # Center output row + window offset i -> Input row
                g_col_neighbor = col + j # Center output col + window offset j -> Input col
                # Ensure indices are within the *original* padded Ma bounds
                # Need padded dims again (could be passed as args?)
                # H_pad = Ma.shape[2]; W_pad = Ma.shape[3] # Re-getting shape inside loop is bad perf
                # Better: Calculate padded coords relative to block start + shared offset
                g_row_neighbor_pad = block_start_row_global + s_row
                g_col_neighbor_pad = block_start_col_global + s_col
                # No need for bounds check here if shared mem loading handled it correctly

                # Read the 4th component (temp_diff) from global Ma
                neighbor_temp_diff = Ma[c, 3, g_row_neighbor_pad, g_col_neighbor_pad]

                neighbor_pred = neighbor_fine_t0 + neighbor_temp_diff
                if neighbor_pred <= 0:
                    continue

                # Calculate weight (using shared distances and global SpatDist)
                spat_dist_weight = SpatDist[i, j]
                # Add epsilon to prevent potential division by zero, although +1 offset should handle it
                denom = neighbor_spec_dist * neighbor_temp_dist * spat_dist_weight
                if denom <= 0: # Safety check
                     continue
                reverse_weight = cfg.T_FLOAT(1.0) / denom

                # Accumulate
                sum_reverse_weights += reverse_weight
                weighted_pred_sum += neighbor_pred * reverse_weight

        # Final prediction
        if sum_reverse_weights == 0:
            d_preds[c, row, col] = cfg.T_FLOAT(0.0)
        else:
            final_pred = weighted_pred_sum / sum_reverse_weights
            d_preds[c, row, col] = final_pred # Keep positive check? Original had implicit check on neighbor_pred


# ---------------------------------------------------------------------------
# Launcher Function for the Revised Kernel
# ---------------------------------------------------------------------------
def starfm_prediction_cuda_optimized_revised(Ma, sim_threshold, spat_dist_weights, original_shape, num_channels):
    """Launches the revised STARFM CUDA kernel."""
    H, W = original_shape

    # --- 1. Transfer Data to GPU ---
    with Timer("CUDA Data Transfer (to device)"):
        Ma_cuda = nb.cuda.to_device(Ma)
        Sim_cuda = nb.cuda.to_device(np.ascontiguousarray(sim_threshold))
        SpatDist_cuda = nb.cuda.to_device(spat_dist_weights)
        preds_cuda = nb.cuda.device_array((num_channels, H, W), dtype=cfg.T_FLOAT)

    # --- 2. Configure Grid and Block Dimensions ---
    # Use the constants defined in this file for block dims!
    threads_per_block = (_CUDA_BLOCK_DIM_X, _CUDA_BLOCK_DIM_Y, _CUDA_BLOCK_DIM_Z)

    blocks_per_grid_x = (W + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_per_grid_y = (H + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid_z = num_channels
    blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y, blocks_per_grid_z)

    print(f"\tCUDA Launch Config (Revised):")
    print(f"\t\tGrid Dimensions: {blocks_per_grid}")
    print(f"\t\tBlock Dimensions: {threads_per_block}")
    print(f"\t\tShared Memory per Block: {_SHARED_MEM_BYTES / 1024:.2f} KB")


    # --- 3. Launch Kernel ---
    with Timer("CUDA Kernel Execution (Shared Mem Revised)"):
        starfm_prediction_kernel_shared_mem_revised[blocks_per_grid, threads_per_block](
            Ma_cuda,
            SpatDist_cuda,
            preds_cuda,
            Sim_cuda,
            cfg.IMG_NODATA,
            cfg.SPEC_UNCERTAINTY, # Pass uncertainty from config
            cfg.TEMP_UNCERTAINTY, # Pass uncertainty from config
            num_channels,
            H,
            W
        )
        nb.cuda.synchronize()

    # --- 4. Transfer Results Back ---
    with Timer("CUDA Data Transfer (to host)"):
        preds = preds_cuda.copy_to_host()

    return preds