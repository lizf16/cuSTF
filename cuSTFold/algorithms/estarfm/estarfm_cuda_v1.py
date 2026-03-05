# cuSTFold/algorithms/estarfm/estarfm_cuda_v1.py
# Description: Numba CUDA implementation (Version 1) of ESTARFM.
# 说明: ESTARFM 的 Numba CUDA 实现 (版本 1)。
import warnings

import numba as nb
import numba.cuda
import numpy as np
import math
import os
# Use relative imports within the package
from ...models.base_model import BaseModelImplementation
from ...core.common_kernels import clip_gpu # Assuming clip_gpu is defined here or imported
from ...preprocessing import scaling, padding, similarity # Use similarity functions
from ...utils.timer import Timer
from ... import config_global as cfg # Use global config

# --- Constants based on Config (for Numba compilation if needed) ---
# Define constants based on config values for array sizes if needed by Numba
# ESTARFM uses the STARFM window size for its core operations
_ESTARFM_WINDOW_SIZE_CONST = cfg.STARFM_WINDOW_SIZE
_ESTARFM_MID_IDX_CONST = cfg.STARFM_MID_IDX
_CHANNELS_CONST = cfg.MAX_CHANNELS
_MAX_CHANNELS_CONST = cfg.MAX_CHANNELS # Max channels for local arrays

# --- Device Functions (Replicated from user script for completeness) ---

@nb.cuda.jit(device=True, inline=True, cache=True)
def regress_cu2_device(ma_win, mask_win, num_similar_pixels, chan, f_table, window_size):
    """
    Performs regression and F-test based on original ESTARFM script logic.
    根据原始 ESTARFM 脚本逻辑执行回归和 F 检验。

    Args:
        ma_win: Windowed data slice (5, C, Win, Win) from the input matrix. 输入矩阵的窗口数据切片。
        mask_win: Boolean mask for similar pixels in the window (Win, Win). 窗口中相似像素的布尔掩码。
        num_similar_pixels (int): Number of similar pixels found (num). 找到的相似像素数量。
        chan (int): Current channel index (c). 当前通道索引。
        f_table (array): Precomputed F-table on GPU. GPU 上的预计算 F 表。
        window_size (int): Full window dimension (e.g., 51). 完整窗口维度。
        num_channels_x2 (int): 2 * number of channels (cx2). 2 * 通道数。

    Returns:
        float: Regression coefficient (Beta_1) if test passes, otherwise 1.0. 如果检验通过则返回回归系数 (Beta_1)，否则返回 1.0。
    """
    n2 = 2 * num_similar_pixels # Total number of points (pairs)

    # Calculate sums using only *similar* pixels
    sum_X = cfg.T_FLOAT(0)
    sum_Y = cfg.T_FLOAT(0)
    sum_XY = cfg.T_FLOAT(0)
    sum_X2 = cfg.T_FLOAT(0)
    sum_Y2 = cfg.T_FLOAT(0)

    for i in range(window_size):
        for j in range(window_size):
            if mask_win[i, j]: # Only use pixels marked as similar
                # Indices based on original matrix layout:
                # 0: C_t2 (coarse @ pred time t3 in original script) -> Not used in regression
                # 1: C_t0 (coarse @ ref time t1 in original script) -> X1
                # 2: C_t1 (coarse @ ref time t2 in original script) -> X2
                # 3: F_t0 (fine @ ref time t1 in original script)   -> Y1
                # 4: F_t1 (fine @ ref time t2 in original script)   -> Y2
                x1 = ma_win[1, chan, i, j] # C_t0
                x2 = ma_win[2, chan, i, j] # C_t1
                y1 = ma_win[3, chan, i, j] # F_t0
                y2 = ma_win[4, chan, i, j] # F_t1

                sum_X += (x1 + x2)
                sum_Y += (y1 + y2)
                sum_XY += (x1 * y1 + x2 * y2)
                sum_X2 += (x1 * x1 + x2 * x2)
                sum_Y2 += (y1 * y1 + y2 * y2)

    # Calculate means
    X_mean = sum_X / n2
    Y_mean = sum_Y / n2

    # Calculate regression coefficient (Beta_1)
    numerator = sum_XY - n2 * X_mean * Y_mean
    denominator = sum_X2 - n2 * X_mean * X_mean
    if denominator == 0.0:
        Beta_1 = cfg.T_FLOAT(0)
    else:
        Beta_1 = numerator / denominator

    # Check Beta_1 range condition
    if not (cfg.T_FLOAT(0) < Beta_1 <= cfg.T_FLOAT(5)):
        return cfg.T_FLOAT(1)

    # Calculate Beta_0
    Beta_0 = Y_mean - Beta_1 * X_mean

    # Calculate SSE and SSR using sums
    sigma_Y_hat_pow2 = Beta_1 * Beta_1 * sum_X2 + 2 * Beta_0 * Beta_1 * sum_X + n2 * Beta_0 * Beta_0
    SSE = sum_Y2 - 2 * Beta_1 * sum_XY - 2 * Beta_0 * sum_Y + sigma_Y_hat_pow2
    SSE = max(cfg.T_FLOAT(0.0), SSE) # Ensure non-negative
    if SSE == cfg.T_FLOAT(0):
        return cfg.T_FLOAT(1) # No variation in data, return default

    # F-test calculation
    df_model = 1
    df_resid = n2 - 2

    SSR = sigma_Y_hat_pow2 - 2 * Beta_0 * sum_Y - 2 * Beta_1 * Y_mean * sum_X + n2 * Y_mean * Y_mean
    F_value = (SSR * df_resid) / (SSE * df_model)
    if F_value >= f_table[n2]:
        return Beta_1
    else:
        return cfg.T_FLOAT(1) # Return default


# --- Main ESTARFM Kernel (Based on user's estarfm_prediction_cu_kernel) ---
@nb.cuda.jit(fastmath=False)
def estarfm_prediction_kernel_v1(
    matrix, mask_pad_valid, sim_thresh, spat_dist, dF_Table, d_preds,
    H, W, C, window_size, mid_idx, num_channels_x2, min_pixel_threshold
):
    row, col = nb.cuda.grid(2)
    if row < H and col < W:
        if not mask_pad_valid[row + mid_idx, col + mid_idx]:
            return

        # part 1
        m_win = matrix[:, :, row : row + window_size, col : col + window_size]
        d1 = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
        d1.fill(0)
        d2 = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
        d2.fill(0)
        T1 = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
        T2 = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
        f1_pixel = m_win[3, :, mid_idx, mid_idx]
        f2_pixel = m_win[4, :, mid_idx, mid_idx]

        num_similar_pixels = 0
        n_valid_neighbors = 0
        mask_win_similar = nb.cuda.local.array((_ESTARFM_WINDOW_SIZE_CONST, _ESTARFM_WINDOW_SIZE_CONST), dtype=nb.bool_)

        for i in range(window_size):
            for j in range(window_size):
                is_valid = mask_pad_valid[row + i, col + j]
                is_similar = True
                if is_valid:
                    n_valid_neighbors += 1
                    for c_ in range(C):
                        d1[c_] += m_win[0, c_, i, j] - m_win[1, c_, i, j]
                        d2[c_] += m_win[0, c_, i, j] - m_win[2, c_, i, j]
                    for c_ in range(C):
                        # f1_neighbor = m_win[3, c_, i, j]; f2_neighbor = m_win[4, c_, i, j]
                        sim_ok_t0 = abs(m_win[3, c_, i, j] - f1_pixel[c_]) <= sim_thresh[0, c_]
                        sim_ok_t2 = abs(m_win[4, c_, i, j] - f2_pixel[c_]) <= sim_thresh[1, c_]
                        if not (sim_ok_t0 and sim_ok_t2):
                            is_similar = False
                            break
                is_valid_and_similar = is_valid and is_similar
                mask_win_similar[i, j] = is_valid_and_similar
                if is_valid_and_similar:
                    num_similar_pixels += 1

        for c_ in range(C):
            d1_abs = abs(d1[c_])
            d2_abs = abs(d2[c_])
            d_abs_sum = d1_abs + d2_abs
            if d_abs_sum != 0:
                T1[c_] = d2_abs / d_abs_sum
                T2[c_] = d1_abs / d_abs_sum
            else:
                T1[c_] = 0.5
                T2[c_] = 0.5
        # part 1 end

        if num_similar_pixels >= min_pixel_threshold:
            # part 2
            sum_weight = cfg.T_FLOAT(0.0)
            coarse_change = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
            f_planA = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
            f_planB = nb.cuda.local.array(_CHANNELS_CONST, dtype=cfg.T_FLOAT)
            coarse_change.fill(0)
            f_planA.fill(0)
            f_planB.fill(0)

            for i in range(window_size):
                for j in range(window_size):
                    if mask_win_similar[i, j]:
                        x_sum = cfg.T_FLOAT(0)
                        y_sum = cfg.T_FLOAT(0)
                        tmp_sum = cfg.T_FLOAT(0)
                        for c_ in range(C):
                            x_sum += m_win[1, c_, i, j] + m_win[2, c_, i, j]
                            y_sum += m_win[3, c_, i, j] + m_win[4, c_, i, j]
                            tmp_sum += m_win[1, c_, i, j] * m_win[3, c_, i, j]
                            tmp_sum += m_win[2, c_, i, j] * m_win[4, c_, i, j]
                            coarse_change[c_] += (m_win[1, c_, i, j] - m_win[2, c_, i, j])
                        x_mean = x_sum / num_channels_x2
                        y_mean = y_sum / num_channels_x2
                        tmp_sum = tmp_sum - num_channels_x2 * x_mean * y_mean

                        x_sum = cfg.T_FLOAT(0)
                        y_sum = cfg.T_FLOAT(0)
                        for c_ in range(C):
                            x_sum += (m_win[1, c_, i, j] - x_mean) ** 2
                            x_sum += (m_win[2, c_, i, j] - x_mean) ** 2
                            y_sum += (m_win[3, c_, i, j] - y_mean) ** 2
                            y_sum += (m_win[4, c_, i, j] - y_mean) ** 2
                        tmp = 1 - tmp_sum / cfg.T_FLOAT(math.sqrt(x_sum * y_sum))
                        tmp_w = 1 / (tmp * spat_dist[i, j])
                        sum_weight += tmp_w

                        for c_ in range(C):
                            f_planA[c_] += (T1[c_] * (m_win[0, c_, i, j] - m_win[1, c_, i, j]) +
                                           T2[c_] * (m_win[0, c_, i, j] - m_win[2, c_, i, j])) * tmp_w
                            f_planB[c_] += (T1[c_] * m_win[3, c_, i, j] + T2[c_] * m_win[4, c_, i, j]) * tmp_w
            # part 2 end

            for c_ in range(C):
                # part 3: Compute V
                if abs(coarse_change[c_]) < 0.02 * num_similar_pixels:
                    V_cand = cfg.T_FLOAT(1)
                else:
                    # Use mask_win_valid (all valid pixels) for regression
                    V_cand = regress_cu2_device(m_win, mask_win_similar, n_valid_neighbors, c_, dF_Table, window_size)
                # part 3 end
                # part 4: compute the temporal weight
                tmp = f_planA[c_] * V_cand / sum_weight + f1_pixel[c_] * T1[c_] + f2_pixel[c_] * T2[c_]
                # revise the abnormal prediction
                if tmp < 0 or tmp > 1:
                    d_preds[c_, row, col] = f_planB[c_] / sum_weight
                else:
                    d_preds[c_, row, col] = tmp

        else:
            # part 5: for the case of no enough similar pixel selected
            for c_ in range(C):
                tmp = T1[c_] * (f1_pixel[c_] + d1[c_] / n_valid_neighbors) + T2[c_] * (f2_pixel[c_] + d2[c_] / n_valid_neighbors)
                if tmp < 0 or tmp > 1:
                    d_preds[c_, row, col] = T1[c_] * f1_pixel[c_] + T2[c_] * f2_pixel[c_]
                else:
                    d_preds[c_, row, col] = tmp
            # part 5 end


# --- Launcher Function (estarfm_cuda_core_v1 - Revised Padding/Mask Inversion) ---
def estarfm_cuda_core_v1(F_t0_chw, C_t0_chw, F_t2_chw, C_t2_chw, C_t1_chw, # Inputs (C, H, W), scaled [0, 1]
                         mask_hw, # Combined mask (H, W), True is VALID
                         F_Table_host, # Precomputed F-table (1D numpy array)
                         params, # Dictionary of parameters
                         verbose=True):
    # ... (Parameter extraction, shape checks - unchanged) ...
    window_size = params.get('window_size', cfg.ESTARFM_WINDOW_SIZE)
    num_classes = params.get('num_classes', cfg.ESTARFM_NUM_CLASSES)
    min_pixel_threshold = params.get('min_pixel', cfg.ESTARFM_MIN_PIXEL)
    mid_idx = window_size // 2
    C, H, W = F_t0_chw.shape
    global _CHANNELS_CONST
    _CHANNELS_CONST = C # Set global constant for Numba compilation

    with Timer("Padding Input Arrays (Constant)", indent=1, verbose=verbose):
        pad_config = ((0, 0), (0, 0), (mid_idx, mid_idx), (mid_idx, mid_idx))
        matrix_host = np.ascontiguousarray(np.stack(
            [C_t1_chw, C_t0_chw, C_t2_chw, F_t0_chw, F_t2_chw], axis=0))
        matrix_host[:, :, ~mask_hw] = cfg.IMG_NODATA # Set invalid pixels to nodata
        matrix_host = np.pad(matrix_host, pad_config, mode='constant', constant_values=cfg.IMG_NODATA).astype(cfg.T_FLOAT)
        # *** Pad INVERTED mask: True where VALID ***
        mask_pad_valid_host = padding.pad_image(mask_hw, mid_idx, mode='constant', constant_values=False)

    with Timer("Precompute Spatial Distances & Similarity", indent=1, verbose=verbose):
        spat_dist_weights = similarity.spatial_distance_weights(window_size)
        sim_thresh_t0 = similarity.calculate_similarity_threshold(matrix_host[3], num_classes)
        sim_thresh_t1 = similarity.calculate_similarity_threshold(matrix_host[4], num_classes)
        sim_thresh_combined = np.stack([sim_thresh_t0, sim_thresh_t1], axis=0).astype(cfg.T_FLOAT)

    # --- Data Transfer, Kernel Launch, Transfer Back (as before) ---
    # d_matrix, d_mask_pad_invalid, d_sim_thresh, d_spat_dist, d_F_Table, d_preds = (None,) * 6
    try:
        with Timer("Data Transfer to GPU", indent=1, verbose=verbose):
            d_matrix = nb.cuda.to_device(matrix_host)
            d_mask_pad_valid = nb.cuda.to_device(mask_pad_valid_host) # Pass INVALID mask
            d_sim_thresh = nb.cuda.to_device(sim_thresh_combined)
            d_spat_dist = nb.cuda.to_device(spat_dist_weights)
            d_F_Table = nb.cuda.to_device(F_Table_host)
            d_preds = nb.cuda.device_array((C, H, W), dtype=cfg.T_FLOAT) # Allocate device array for predictions

        threads_per_block = (cfg.CUDA_BLOCK_DIM_XY_16, cfg.CUDA_BLOCK_DIM_XY_16)
        blocks_per_grid_x = (H + threads_per_block[0] - 1) // threads_per_block[0]
        blocks_per_grid_y = (W + threads_per_block[1] - 1) // threads_per_block[1]
        blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)
        num_channels_x2 = 2 * C

        print(f"\t\tESTARFM CUDA Launch Config (Single Kernel):")
        print(f"\t\t\tGrid Dimensions: {blocks_per_grid}")
        print(f"\t\t\tBlock Dimensions: {threads_per_block}")

        with Timer("ESTARFM CUDA Kernel Execution", indent=1, verbose=verbose):
            estarfm_prediction_kernel_v1[blocks_per_grid, threads_per_block](
                d_matrix, d_mask_pad_valid, d_sim_thresh, d_spat_dist, d_F_Table,
                d_preds,
                H, W, C, window_size, mid_idx, num_channels_x2,
                min_pixel_threshold)
            nb.cuda.synchronize()

        with Timer("Data Transfer back to CPU", indent=1, verbose=verbose):
            Final_pred_host_chw = d_preds.copy_to_host()
            Final_pred_host_chw[:, ~mask_hw] = cfg.INTERNAL_MIN_VAL

        return Final_pred_host_chw
    finally:
        del d_matrix, d_mask_pad_valid, d_sim_thresh, d_spat_dist, d_F_Table, d_preds


# --- Implementation Class ---
class ESTARFM_CUDA_V1(BaseModelImplementation):
    """ESTARFM Numba CUDA V1 Implementation based on original script."""
    """基于原始脚本的 ESTARFM Numba CUDA V1 实现。"""
    def __init__(self, params, verbose=True):
        super().__init__(params, verbose)
        self.window_size = params.get('window_size', cfg.STARFM_WINDOW_SIZE)
        self.num_classes = params.get('num_classes', cfg.STARFM_NUM_CLASSES)
        self.min_pixel = params.get('min_pixel', cfg.ESTARFM_MIN_PIXEL)
        if self.window_size % 2 == 0: raise ValueError("window_size must be odd.")

        self._log("Precomputing F-table...", indent=1)
        # ftable_path = "F_table_estarfm.npy"
        self.F_table = self.getTable()

    def preprocess(self):
        """Prepare ESTARFM inputs. Only stores data needed by run."""
        """准备 ESTARFM 输入。仅存储 run 所需的数据。"""
        self._log("Applying ESTARFM preprocessing (storing inputs)...", indent=1)
        # Data is already loaded/scaled/masked in self.input_data
        self.F_t0 = self.input_data.get('F_t0')
        self.C_t0 = self.input_data.get('C_t0')
        self.F_t2 = self.input_data.get('F_t2') # Note: ESTARFM uses F_t2 as F_t1 in its matrix
        self.C_t2 = self.input_data.get('C_t2') # Note: ESTARFM uses C_t2 as C_t1 in its matrix
        self.C_t1 = self.input_data.get('C_t1') # Note: ESTARFM uses C_t1 as C_t0 (prediction time) in its matrix
        self.mask = self.input_data.get('mask') # Combined mask (H, W)

        if self.F_t0 is None or self.C_t0 is None or self.F_t2 is None or \
           self.C_t2 is None or self.C_t1 is None or self.mask is None:
            raise ValueError("Internal Error: Missing required scaled inputs/mask for ESTARFM preprocess.")

        # Store necessary data in preprocessed_data for the run method
        self.preprocessed_data['F_t0'] = self.F_t0
        self.preprocessed_data['C_t0'] = self.C_t0
        self.preprocessed_data['F_t2'] = self.F_t2
        self.preprocessed_data['C_t2'] = self.C_t2
        self.preprocessed_data['C_t1'] = self.C_t1
        self.preprocessed_data['mask'] = self.mask
        self.preprocessed_data['F_table'] = self.F_table
        self._log("  Stored required data arrays and F-table.", indent=2)

    def run(self):
        """Run the ESTARFM CUDA core launcher function."""
        """运行 ESTARFM CUDA 核心启动器函数。"""
        self._log("Running ESTARFM CUDA Core Launcher (Single Kernel Version)...", indent=1)
        # Pass CHW arrays directly from preprocessed_data to the launcher
        self.result = estarfm_cuda_core_v1(
             self.preprocessed_data['F_t0'], self.preprocessed_data['C_t0'],
             self.preprocessed_data['F_t2'], self.preprocessed_data['C_t2'],
             self.preprocessed_data['C_t1'],
             self.preprocessed_data['mask'],
             self.preprocessed_data['F_table'],
             self.params, # Pass the original params dict
             self.verbose
        )

    def postprocess(self):
        """Postprocessing for ESTARFM CUDA (Clipping + Output Hook)."""
        """ESTARFM CUDA 的后处理（裁剪 + 输出钩子）。"""
        self._log("Applying ESTARFM postprocessing...", indent=1)
        # Kernel already clips to [0, 1]
        self._log(f"  Result already clipped in kernel to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)
        # Apply common hooks/clipping from base class
        self._apply_postprocessing_hooks()

    # Helper function to generate F-table (can be kept here or moved to utils)
    def getTable(self, window_size=cfg.ESTARFM_WINDOW_SIZE, force_recalculate=False):
        """Generates F-table using Scipy or fallback."""
        dirName = os.path.dirname(os.path.abspath(__file__))
        ftable_path = os.path.join(dirName, f"f_table/F_table_estarfm_{window_size}.npy")
        if not force_recalculate and os.path.isfile(ftable_path):
            self._log(f"Loading F-table from {ftable_path}...", indent=2)
            return np.load(ftable_path).astype(cfg.T_FLOAT)
        else:
            """使用 Scipy 或备用方法生成 F 表。"""
            # Use window size from config for table size calculation
            max_n2 = window_size * window_size * 2 + 2
            table = np.full(max_n2, 10.2, dtype=cfg.T_FLOAT)  # Fallback value
            try:
                from scipy.stats import f as F_scipy
                alpha = 0.05  # 95% confidence
                min_n2 = 3  # df_resid = n2 - 2 > 0
                self._log("Generating F-table using scipy...", indent=2)
                for n2 in range(min_n2, len(table)):
                    dfn = 1
                    dfd = n2 - 2
                    if dfd > 0:
                        table[n2] = F_scipy.ppf(1 - alpha, dfn, dfd)
                    else:
                        table[n2] = np.inf  # Or a very large number
                self._log(f"F-table generated. Saving to {ftable_path}...", indent=2)
                # Save the table to file
                np.save(ftable_path, table)
            except ImportError:
                warnings.warn("WARNING: scipy.stats not found. Using constant F-value threshold (10.2).", category=ImportWarning)
            return table.astype(cfg.T_FLOAT)
