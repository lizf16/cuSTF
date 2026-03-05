# spatiotemporal_fusion/algorithms/starfm/starfm_cuda_v1.py
import numba as nb
import numba.cuda
import numpy as np
import math
# Use relative imports within the package
from ...models.base_model import BaseModelImplementation
from ...core.common_kernels import clip_gpu
from ...preprocessing import scaling, padding, similarity
from ...utils.timer import Timer
from ... import config_global as cfg # Use global config

# --- Define constants for Numba ---
# These are still needed for window iteration, mid_idx calculation etc.
_STARFM_WINDOW_SIZE = cfg.STARFM_WINDOW_SIZE
_STARFM_MID_IDX = cfg.STARFM_MID_IDX
# Block dimensions are now only used for grid calculation, not shared mem size
_CUDA_BLOCK_DIM_X = cfg.CUDA_BLOCK_DIM_X # Keep for grid calculation
_CUDA_BLOCK_DIM_Y = cfg.CUDA_BLOCK_DIM_Y
_CUDA_BLOCK_DIM_Z = cfg.CUDA_BLOCK_DIM_Z

# --- CUDA Kernel (Global Memory Version) ---
@nb.cuda.jit(fastmath=False) # Keep precision
def starfm_prediction_kernel_global_mem(
    Ma,                 # Input Matrix (C, 4, H_pad, W_pad) Global Memory
    SpatDist,           # Spatial distance weights (Win, Win) Global Memory
    d_preds,            # Output predictions (C, H, W) Global Memory
    sim,                # Similarity thresholds (C,) Global Memory
    spec_uncertainty,   # Scalar uncertainty value
    temp_uncertainty,   # Scalar uncertainty value
    nodata_val,         # Nodata value (float)
    C, H, W,            # Output dimensions (Channels, Height, Width)
    window_size,        # Pass window size explicitly
    mid_idx             # Pass mid_idx explicitly
    ):
    """
    CUDA kernel for STARFM prediction using ONLY global memory access.
    使用全局显存访问的 STARFM 预测 CUDA 内核。
    Processes a 3D grid mapped to (Channels, Height, Width).
    处理映射到 (通道, 高度, 宽度) 的三维网格。
    """
    # --- 1. Calculate Global Thread Indices (Output Pixel Coordinates) ---
    col = nb.cuda.blockIdx.x * nb.cuda.blockDim.x + nb.cuda.threadIdx.x
    row = nb.cuda.blockIdx.y * nb.cuda.blockDim.y + nb.cuda.threadIdx.y
    chan = nb.cuda.blockIdx.z

    # --- 2. Boundary Check ---
    if row >= H or col >= W or chan >= C:
        return

    # --- 3. Get Center Pixel Info (from Global Memory) ---
    # Coordinates in the padded Ma array
    center_row_pad = row + mid_idx
    center_col_pad = col + mid_idx

    # Read center values directly from global Ma
    # Ma shape is (C, 4, H_pad, W_pad)
    center_fine_t0 = Ma[chan, 0, center_row_pad, center_col_pad]
    center_spec_dist = Ma[chan, 1, center_row_pad, center_col_pad]
    center_temp_dist = Ma[chan, 2, center_row_pad, center_col_pad]
    # center_temp_diff = Ma[chan, 3, center_row_pad, center_col_pad]

    # Check if center pixel is nodata
    center_is_nodata = (center_fine_t0 == nodata_val)
    if center_is_nodata:
         d_preds[chan, row, col] = cfg.INTERNAL_MIN_VAL # Output 0
         return

    # --- 4. Core STARFM Computation using Global Memory ---
    sim_c = sim[chan]
    max_spec_dist = center_spec_dist + spec_uncertainty
    max_temp_dist = center_temp_dist + temp_uncertainty

    sum_reverse_weights = cfg.T_FLOAT(0.0)
    weighted_pred_sum = cfg.T_FLOAT(0.0)

    # Iterate through the window
    for i in range(window_size):
        for j in range(window_size):
            # Calculate neighbor's coordinates in the padded Ma array
            neighbor_row_pad = row + i
            neighbor_col_pad = col + j

            # Read neighbor pixel values directly from global Ma
            neighbor_fine_t0 = Ma[chan, 0, neighbor_row_pad, neighbor_col_pad]

            # Skip if neighbor is nodata
            if neighbor_fine_t0 == nodata_val:
                continue

            neighbor_spec_dist = Ma[chan, 1, neighbor_row_pad, neighbor_col_pad]
            neighbor_temp_dist = Ma[chan, 2, neighbor_row_pad, neighbor_col_pad]
            neighbor_temp_diff = Ma[chan, 3, neighbor_row_pad, neighbor_col_pad]

            # Check similarity conditions
            is_similar_spectral = (abs(neighbor_fine_t0 - center_fine_t0) <= sim_c)
            is_similar_dist = (neighbor_spec_dist < max_spec_dist) and \
                              (neighbor_temp_dist < max_temp_dist)

            if not (is_similar_spectral and is_similar_dist):
                continue

            # Calculate neighbor's potential prediction value
            neighbor_pred = neighbor_fine_t0 + neighbor_temp_diff

            # Calculate weight
            spat_dist_weight = SpatDist[i, j] # Read from global SpatDist
            denom = neighbor_spec_dist * neighbor_temp_dist * spat_dist_weight
            if denom < 1e-9: continue

            reverse_weight = cfg.T_FLOAT(1.0) / denom

            # Accumulate
            sum_reverse_weights += reverse_weight
            weighted_pred_sum += neighbor_pred * reverse_weight

    # --- 5. Final Prediction Calculation ---
    final_pred = cfg.INTERNAL_MIN_VAL
    if sum_reverse_weights > 1e-9:
        final_pred = weighted_pred_sum / sum_reverse_weights

    final_pred_clipped = clip_gpu(final_pred, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)
    d_preds[chan, row, col] = final_pred_clipped


# --- (Optional) Keep the Shared Memory Kernel for reference or future use ---
# You can rename it or comment it out if you only want the global version for now.
# @nb.cuda.jit(fastmath=False)
# def starfm_prediction_kernel_shared_mem(...):
#    # ... original shared memory code ...
#    pass


# --- Implementation Class ---
class STARFM_CUDA_V1(BaseModelImplementation):
    def __init__(self, params, verbose=True):
        super().__init__(params, verbose)
        # ... (Parameter extraction remains the same) ...
        self.window_size = params.get('window_size', cfg.STARFM_WINDOW_SIZE)
        self.uncertainty_fine = params.get('uncertainty_fine', cfg.STARFM_UNCERTAINTY_FINE_RES)
        self.uncertainty_coarse = params.get('uncertainty_coarse', cfg.STARFM_UNCERTAINTY_COARSE_RES)
        self.num_classes = params.get('num_classes', cfg.STARFM_NUM_CLASSES)
        if self.window_size % 2 == 0: raise ValueError("window_size must be odd.")
        self.mid_idx = self.window_size // 2
        self.spec_uncertainty = np.float32(np.sqrt(self.uncertainty_fine**2 + self.uncertainty_coarse**2))
        self.temp_uncertainty = np.float32(np.sqrt(2 * self.uncertainty_coarse**2))
        self._log("Precomputing spatial distance weights...", indent=1)
        self.spat_dist_weights = similarity.spatial_distance_weights(self.window_size)

    def preprocess(self):
        """Prepare STARFM specific inputs using pre-scaled data."""
        """使用预缩放数据准备 STARFM 特定输入。"""
        # ... (Preprocessing logic remains the same as previous version) ...
        self._log("Applying STARFM specific preprocessing...", indent=1)
        F_t0 = self.input_data.get('F_t0'); C_t0 = self.input_data.get('C_t0')
        C_t1 = self.input_data.get('C_t1'); mask = self.input_data.get('mask')
        if F_t0 is None or C_t0 is None or C_t1 is None or mask is None:
            raise ValueError("Missing required inputs/mask for STARFM: F_t0, C_t0, C_t1, mask")
        self.num_channels, self.original_shape_h, self.original_shape_w = F_t0.shape
        self.original_shape = (self.original_shape_h, self.original_shape_w)
        with Timer("Similarity Threshold Calculation", indent=2, verbose=self.verbose):
            self.sim_threshold = similarity.calculate_similarity_threshold(F_t0, self.num_classes)
        with Timer("Padding for Ma Matrix", indent=2, verbose=self.verbose):
            F_t0_pad = padding.pad_image(F_t0, self.mid_idx, mode='reflect')
            C_t0_pad = padding.pad_image(C_t0, self.mid_idx, mode='reflect')
            C_t1_pad = padding.pad_image(C_t1, self.mid_idx, mode='reflect')
        with Timer("Distance Calculations for Ma", indent=2, verbose=self.verbose):
            temp_diff, temp_dist = similarity.spectral_distance(C_t1_pad, C_t0_pad)
            spec_diff, spec_dist = similarity.spectral_distance(F_t0_pad, C_t0_pad)
        with Timer("Combine Ma Matrix", indent=2, verbose=self.verbose):
            self.Ma = np.ascontiguousarray(np.stack(
                [F_t0_pad, spec_dist, temp_dist, temp_diff], axis=1
            ), dtype=cfg.T_FLOAT)
        self.preprocessed_data = {
            'Ma': self.Ma, 'sim_threshold': self.sim_threshold,
            'spat_dist_weights': self.spat_dist_weights
        }


    def run(self):
        """Run the STARFM CUDA core function (Global Memory Version)."""
        """运行 STARFM CUDA 核心函数（全局内存版本）。"""
        self._log("Running STARFM CUDA Core (Global Memory Version)...", indent=1)
        d_Ma = None; d_sim_threshold = None; d_spat_dist_weights = None; d_result = None
        try:
            Ma_host = self.preprocessed_data['Ma']
            sim_thresh_host = self.preprocessed_data['sim_threshold']
            spat_dist_host = self.preprocessed_data['spat_dist_weights']
            C, H, W = self.num_channels, self.original_shape[0], self.original_shape[1]

            with Timer("STARFM Data Transfer to GPU", indent=2, verbose=self.verbose):
                d_Ma = nb.cuda.to_device(Ma_host)
                d_sim_threshold = nb.cuda.to_device(sim_thresh_host)
                d_spat_dist_weights = nb.cuda.to_device(spat_dist_host)
                d_result = nb.cuda.device_array((C, H, W), dtype=cfg.T_FLOAT)

            # --- Use block dimensions from config for grid calculation ---
            threads_per_block = (cfg.CUDA_BLOCK_DIM_XY_32, cfg.CUDA_BLOCK_DIM_XY_32, cfg.CUDA_BLOCK_DIM_Z)
            blocks_per_grid_x = (W + threads_per_block[0] - 1) // threads_per_block[0]
            blocks_per_grid_y = (H + threads_per_block[1] - 1) // threads_per_block[1]
            blocks_per_grid_z = C
            blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y, blocks_per_grid_z)

            self._log(f"\t\tSTARFM CUDA Launch Config (Global Mem):", indent=2)
            self._log(f"\t\t\tGrid Dimensions: {blocks_per_grid}", indent=2)
            self._log(f"\t\t\tBlock Dimensions: {threads_per_block}", indent=2)

            # --- Call the GLOBAL memory kernel ---
            with Timer("STARFM CUDA Kernel Execution (Global Mem)", indent=2, verbose=self.verbose):
                starfm_prediction_kernel_global_mem[blocks_per_grid, threads_per_block](
                    d_Ma,
                    d_spat_dist_weights,
                    d_result, # Output array
                    d_sim_threshold,
                    np.float32(self.spec_uncertainty),
                    np.float32(self.temp_uncertainty),
                    np.float32(cfg.IMG_NODATA),
                    C, H, W,
                    self.window_size, # Pass window params explicitly
                    self.mid_idx
                )
                nb.cuda.synchronize()

            with Timer("STARFM Data Transfer to CPU", indent=2, verbose=self.verbose):
                self.result = d_result.copy_to_host()

        finally:
            del d_Ma, d_sim_threshold, d_spat_dist_weights, d_result
            # cfg.clear_cuda_cache()

    def postprocess(self):
        """Postprocessing for STARFM CUDA (Clipping + Output Hook)."""
        """STARFM CUDA 的后处理（裁剪 + 输出钩子）。"""
        self._log("Applying STARFM postprocessing...", indent=1)
        # Kernel already clips to [0, 1]
        self._log(f"  Result already clipped in kernel to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)
        # Apply common hooks/clipping from base class
        self._apply_postprocessing_hooks()