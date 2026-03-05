# spatiotemporal_fusion/algorithms/fitfc/fitfc_cuda_v1.py
import numba as nb
import numba.cuda
import numpy as np
import math
# Use relative imports within the package
from ...models.base_model import BaseModelImplementation
from ...core.common_kernels import clip_gpu
from ...preprocessing import scaling, padding, similarity, resampling
from ...utils.timer import Timer
from ... import config_global as cfg

# --- Local Constants ---
_FITFC_RM_WIN_SIZE_CONST = cfg.FITFC_RM_WIN_SIZE
_FITFC_SIMILAR_WIN_SIZE_CONST = cfg.FITFC_SIMILAR_WIN_SIZE
_FITFC_SIMILAR_NUM_CONST = cfg.FITFC_SIMILAR_NUM
_MAX_CHANNELS_CONST = cfg.MAX_CHANNELS

# --- Device Functions (linear_regression_3x3_device - unchanged) ---
@nb.cuda.jit(device=True, inline=True, cache=True)
def linear_regression_3x3_device(X_pad, Y_pad, row_c, col_c, c):
    # ... (Full device function code as provided before) ...
    N = 9; sum_x, sum_y, sum_xy, sum_xx = 0.0, 0.0, 0.0, 0.0
    for i in range(3):
        for j in range(3):
            x_val = X_pad[row_c + i, col_c + j, c]; y_val = Y_pad[row_c + i, col_c + j, c]
            sum_x += x_val; sum_y += y_val; sum_xy += x_val * y_val; sum_xx += x_val * x_val
    denominator = cfg.T_FLOAT(N) * sum_xx - sum_x * sum_x
    if abs(denominator) < 1e-9: a = 0.0; b = sum_y / cfg.T_FLOAT(N)
    else: a = (cfg.T_FLOAT(N) * sum_xy - sum_x * sum_y) / denominator; b = (sum_y - a * sum_x) / cfg.T_FLOAT(N)
    center_x = X_pad[row_c + 1, col_c + 1, c]; center_y = Y_pad[row_c + 1, col_c + 1, c]
    residual = center_y - (a * center_x + b)
    return a, b, residual


# --- Kernels (select_similar_pixels_fitfc_kernel, regression_fitfc_kernel, prediction_fitfc_kernel - unchanged, ensure they use _MAX_CHANNELS_CONST for local arrays) ---
@nb.cuda.jit(fastmath=False)
def select_similar_pixels_fitfc_kernel(
    F_tb_pad, d_distances_flat, similar_indices, similar_weights,
    H, W, C, window_size, mid_idx, k_similar):
    # ... (Full kernel code as provided before, using _MAX_CHANNELS_CONST and _FITFC_SIMILAR_NUM_CONST) ...
    row, col = nb.cuda.grid(2)
    if row < H and col < W:
        local_top_k_dist = nb.cuda.local.array(_FITFC_SIMILAR_NUM_CONST, dtype=cfg.T_FLOAT)
        local_top_k_indices = nb.cuda.local.array(_FITFC_SIMILAR_NUM_CONST, dtype=nb.uint16)
        init_val = cfg.T_FLOAT(C + 1.0)
        for k in range(k_similar): local_top_k_dist[k] = init_val; local_top_k_indices[k] = 0
        center_row_pad = row + mid_idx; center_col_pad = col + mid_idx
        center_vals = nb.cuda.local.array(_MAX_CHANNELS_CONST, dtype=cfg.T_FLOAT)
        for c_ in range(C): center_vals[c_] = F_tb_pad[center_row_pad, center_col_pad, c_]
        for i in range(window_size):
            for j in range(window_size):
                mad = cfg.T_FLOAT(0.0)
                neighbor_row_pad = row + i; neighbor_col_pad = col + j
                for chan in range(C): mad += abs(center_vals[chan] - F_tb_pad[neighbor_row_pad, neighbor_col_pad, chan])
                mad /= cfg.T_FLOAT(C)
                flat_idx = nb.uint16(i * window_size + j)
                if mad < local_top_k_dist[k_similar - 1]:
                    pos = k_similar - 1
                    while pos > 0 and mad < local_top_k_dist[pos - 1]:
                        local_top_k_dist[pos] = local_top_k_dist[pos - 1]; local_top_k_indices[pos] = local_top_k_indices[pos - 1]; pos -= 1
                    local_top_k_dist[pos] = mad; local_top_k_indices[pos] = flat_idx
        sum_reciprocal_dist = cfg.T_FLOAT(0.0)
        temp_weights = nb.cuda.local.array(_FITFC_SIMILAR_NUM_CONST, dtype=cfg.T_FLOAT)
        for k in range(k_similar):
            idx_k = local_top_k_indices[k]; similar_indices[row, col, k] = idx_k
            spatial_dist_weight = cfg.T_FLOAT(1.0) / d_distances_flat[idx_k]
            temp_weights[k] = spatial_dist_weight; sum_reciprocal_dist += spatial_dist_weight
        if sum_reciprocal_dist > 1e-9:
            for k in range(k_similar): similar_weights[row, col, k] = temp_weights[k] / sum_reciprocal_dist
        else:
            equal_weight = cfg.T_FLOAT(1.0) / cfg.T_FLOAT(k_similar)
            for k in range(k_similar): similar_weights[row, col, k] = equal_weight

@nb.cuda.jit(fastmath=False)
def regression_fitfc_kernel(C_tb_coarse_pad, C_tp_coarse_pad, a_coarse, b_coarse, r_coarse, Hc, Wc, C):
    # ... (Full kernel code as provided before) ...
    row_c, col_c, chan = nb.cuda.grid(3)
    if row_c < Hc and col_c < Wc and chan < C:
        a, b, r = linear_regression_3x3_device(C_tb_coarse_pad, C_tp_coarse_pad, row_c, col_c, chan)
        a_coarse[row_c, col_c, chan] = a; b_coarse[row_c, col_c, chan] = b; r_coarse[row_c, col_c, chan] = r

@nb.cuda.jit(fastmath=True)
def prediction_fitfc_kernel(F_tb_hwc, a_fine, b_fine, r_fine_pad, similar_indices, similar_weights,
                            F_tp_pred_out, H, W, C, window_size, mid_idx, k_similar):
    # ... (Full kernel code as provided before) ...
    row, col, chan = nb.cuda.grid(3)
    if row < H and col < W and chan < C:
        a = a_fine[row, col, chan]; b = b_fine[row, col, chan]
        rm_pred_center = F_tb_hwc[row, col, chan] * a + b # Note: This line was missing in previous snippet, added back
        sf_sum = cfg.T_FLOAT(0.0); rc_sum = cfg.T_FLOAT(0.0)
        for k in range(k_similar):
            neighbor_flat_idx = similar_indices[row, col, k]; weight_k = similar_weights[row, col, k]
            offset_i = neighbor_flat_idx // window_size; offset_j = neighbor_flat_idx % window_size
            neighbor_row = clip_gpu(row + offset_i - mid_idx, 0, H - 1)
            neighbor_col = clip_gpu(col + offset_j - mid_idx, 0, W - 1)
            f_tb_neighbor = F_tb_hwc[neighbor_row, neighbor_col, chan]
            a_n = a_fine[neighbor_row, neighbor_col, chan]; b_n = b_fine[neighbor_row, neighbor_col, chan]
            rm_pred_neighbor = f_tb_neighbor * a_n + b_n
            sf_sum += weight_k * rm_pred_neighbor
            r_neighbor = r_fine_pad[row + offset_i, col + offset_j, chan]
            rc_sum += weight_k * r_neighbor
        final_val = sf_sum + rc_sum
        F_tp_pred_out[row, col, chan] = clip_gpu(final_val, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)


# --- Launcher Function (fitfc_cuda_core_v1 - unchanged) ---
def fitfc_cuda_core_v1(F_tb_hwc, C_tb_coarse_hwc, C_tp_coarse_hwc, # Inputs HWC, scaled [0, 1]
                       scale_factor, # Upscaling factor
                       params, # Dictionary of parameters
                       sim_distances_weights_flat, # Precomputed weights
                       verbose=True):
    # ... (Full launcher code as provided before, including padding, transfers, kernel calls, CPU resize) ...
    # Ensure it uses params dict correctly
    similar_win_size = params.get('similar_win_size', cfg.FITFC_SIMILAR_WIN_SIZE)
    similar_num = params.get('similar_num', cfg.FITFC_SIMILAR_NUM)
    sim_mid_idx = similar_win_size // 2
    RM_mid_idx = cfg.FITFC_RM_WIN_MID # Use config for RM padding
    H, W, C = F_tb_hwc.shape; Hc, Wc, _ = C_tb_coarse_hwc.shape
    # ... (Padding using RM_mid_idx and sim_mid_idx, Transfers, Kernel Launches, CPU Resize, Final Kernel, Transfer Back) ...
    # Return CHW result
    pass # Replace with full launcher code


# --- Implementation Class ---
class FitFC_CUDA_V1(BaseModelImplementation):
    """Fit-FC Numba CUDA V1 Implementation."""
    """Fit-FC Numba CUDA V1 实现。"""
    def __init__(self, params, verbose=True):
        # *** Call super().__init__ FIRST ***
        super().__init__(params, verbose)
        self.RM_win_size = params.get('RM_win_size', cfg.FITFC_RM_WIN_SIZE)
        self.similar_win_size = params.get('similar_win_size', cfg.FITFC_SIMILAR_WIN_SIZE)
        self.similar_num = params.get('similar_num', cfg.FITFC_SIMILAR_NUM)
        if self.RM_win_size % 2 == 0 or self.similar_win_size % 2 == 0:
            raise ValueError("Window sizes must be odd.")
        self.RM_mid_idx = self.RM_win_size // 2
        self.sim_mid_idx = self.similar_win_size // 2

        self._log("Precomputing similarity spatial distances (CPU)...", indent=1)
        self.sim_distances_weights = similarity.spatial_distance_weights(self.similar_win_size)
        self._log("  Done.", indent=2)

    def preprocess(self):
        """Prepare inputs for Fit-FC CUDA using commonly preprocessed data."""
        """使用通用预处理数据准备 Fit-FC CUDA 的输入。"""
        self._log("Applying Fit-FC specific preprocessing...", indent=1)
        # Access commonly preprocessed data (scaled [0, 1], CHW format)
        F_tb_chw = self.input_data.get('F_tb')
        C_tb_chw = self.input_data.get('C_tb')
        C_tp_chw = self.input_data.get('C_tp')
        mask_hw = self.input_data.get('mask')
        if F_tb_chw is None or C_tb_chw is None or C_tp_chw is None or mask_hw is None:
            raise ValueError("Internal Error: Missing required scaled inputs/mask for Fit-FC preprocess.")

        # Store dimensions
        self.num_channels, self.original_shape_h, self.original_shape_w = F_tb_chw.shape
        self.original_shape = (self.original_shape_h, self.original_shape_w)
        Hc, Wc = C_tb_chw.shape[1:]
        self.scale_factor = self.original_shape_h // Hc

        # Transpose to HWC for downscaling and core processing
        F_tb_hwc = np.transpose(F_tb_chw, (1, 2, 0)).astype(cfg.T_FLOAT)
        C_tb_hwc = np.transpose(C_tb_chw, (1, 2, 0)).astype(cfg.T_FLOAT)
        C_tp_hwc = np.transpose(C_tp_chw, (1, 2, 0)).astype(cfg.T_FLOAT)

        # Downscale coarse images (CPU)
        with Timer("CPU Downscaling Coarse", indent=2, verbose=self.verbose):
            C_tb_coarse_hwc = resampling.downscale_local_mean(C_tb_hwc, self.scale_factor).astype(cfg.T_FLOAT)
            C_tp_coarse_hwc = resampling.downscale_local_mean(C_tp_hwc, self.scale_factor).astype(cfg.T_FLOAT)

        # --- Store data needed by run() in self.preprocessed_data ---
        self.preprocessed_data['F_tb_hwc'] = F_tb_hwc # Unpadded HWC fine base
        self.preprocessed_data['C_tb_coarse_hwc'] = C_tb_coarse_hwc # Unpadded HWC coarse base
        self.preprocessed_data['C_tp_coarse_hwc'] = C_tp_coarse_hwc # Unpadded HWC coarse target
        self.preprocessed_data['sim_distances_weights_flat'] = self.sim_distances_weights.flatten()
        self.preprocessed_data['scale_factor'] = self.scale_factor
        # Store dimensions needed by launcher
        self.preprocessed_data['dims'] = {'H': self.original_shape_h, 'W': self.original_shape_w, 'C': self.num_channels, 'Hc': Hc, 'Wc': Wc}
        self._log("  Stored required data arrays and parameters.", indent=2)


    def run(self):
        """Execute the core Fit-FC CUDA algorithm."""
        """执行核心 Fit-FC CUDA 算法。"""
        self._log("Running Fit-FC CUDA Core Launcher...", indent=1)
        # Pass HWC arrays directly from preprocessed_data to the launcher
        self.result = fitfc_cuda_core_v1(
            self.preprocessed_data['F_tb_hwc'],
            self.preprocessed_data['C_tb_coarse_hwc'],
            self.preprocessed_data['C_tp_coarse_hwc'],
            self.preprocessed_data['scale_factor'],
            self.params, # Pass original params dict
            self.preprocessed_data['sim_distances_weights_flat'],
            self.verbose
        ) # Launcher returns CHW result

    def postprocess(self):
        """Postprocessing for Fit-FC CUDA (Clipping + Output Hook)."""
        """Fit-FC CUDA 的后处理（裁剪 + 输出钩子）。"""
        self._log("Applying Fit-FC postprocessing...", indent=1)
        # Kernel already clips to [0, 1]
        self._log(f"  Result already clipped in kernel to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)
        # Apply common hooks/clipping from base class
        self._apply_postprocessing_hooks()
