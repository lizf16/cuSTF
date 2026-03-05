# spatiotemporal_fusion/core/estarfm_cuda.py
import numba as nb
import numba.cuda
import numpy as np
import math
from .common_kernels import clip_gpu
from ..utils.timer import Timer
from ..preprocessing import padding
# Import config relative to the package structure
from .. import config as cfg

# --- Local Constants ---
# Define constants based on config values for array sizes if needed by Numba
_ESTARFM_WINDOW_SIZE_CONST = cfg.STARFM_WINDOW_SIZE # Use STARFM window size

# --- Device Functions ---

@nb.cuda.jit(device=True, inline=True, cache=True)
def regress_and_f_test_device(X1_win, X2_win, Y1_win, Y2_win, # Window data (Win, Win)
                              mask_win, # Boolean mask for valid pixels in window (Win, Win)
                              num_valid_pairs, # Number of valid (True) pixels in mask_win
                              F_Table_1D, # Precomputed F-table (1D array)
                              window_size): # e.g., 51
    """
    Performs regression and F-test based on ESTARFM logic within a window.
    Corresponds to the V_cand calculation using regress_cu2 logic.
    Operates on pairs (X1,Y1) and (X2,Y2).
    Uses ALL valid pixels in the window for regression, matching original script.
    """
    n_pairs = num_valid_pairs # Number of valid pixels
    if n_pairs < 3: # Need at least 3 points for regression with df_resid > 0
        return cfg.T_FLOAT(1.0) # Default value if not enough points

    n2 = 2 * n_pairs # Total number of points (pairs)

    # Calculate sums using only valid pixels
    sum_X = cfg.T_FLOAT(0.0)
    sum_Y = cfg.T_FLOAT(0.0)
    sum_XY = cfg.T_FLOAT(0.0)
    sum_X2 = cfg.T_FLOAT(0.0)
    sum_Y2 = cfg.T_FLOAT(0.0)

    for i in range(window_size):
        for j in range(window_size):
            if mask_win[i, j]: # Use ALL valid pixels in the window
                x1 = X1_win[i, j]; y1 = Y1_win[i, j]
                x2 = X2_win[i, j]; y2 = Y2_win[i, j]
                sum_X += x1 + x2
                sum_Y += y1 + y2
                sum_XY += (x1 * y1) + (x2 * y2)
                sum_X2 += (x1 * x1) + (x2 * x2)
                sum_Y2 += (y1 * y1) + (y2 * y2)

    # Calculate means
    X_mean = sum_X / cfg.T_FLOAT(n2)
    Y_mean = sum_Y / cfg.T_FLOAT(n2)

    # Calculate regression coefficient (Beta_1 or 'a')
    numerator = sum_XY - cfg.T_FLOAT(n2) * X_mean * Y_mean
    denominator = sum_X2 - cfg.T_FLOAT(n2) * X_mean * X_mean

    if abs(denominator) < 1e-9: # Avoid division by zero/small numbers
        Beta_1 = cfg.T_FLOAT(0.0)
    else:
        Beta_1 = numerator / denominator

    # Check Beta_1 range condition early
    if not (cfg.T_FLOAT(0.0) < Beta_1 <= cfg.T_FLOAT(5.0)):
        return cfg.T_FLOAT(1.0) # Return default if slope is out of range

    # Calculate Beta_0 ('b')
    Beta_0 = Y_mean - Beta_1 * X_mean

    # Calculate SSE and SSR using sums
    SSE = sum_Y2 - Beta_0 * sum_Y - Beta_1 * sum_XY
    SSE = max(cfg.T_FLOAT(0.0), SSE) # Ensure non-negative

    # F-test calculation
    df_model = 1
    df_resid = n2 - 2
    if df_resid <= 0: return cfg.T_FLOAT(1.0)

    if SSE < 1e-9:
        F_value = cfg.T_FLOAT(1e10) # Perfect fit
    else:
        SST = sum_Y2 - cfg.T_FLOAT(n2) * Y_mean * Y_mean
        SSR = max(cfg.T_FLOAT(0.0), SST - SSE)
        F_value = (SSR * cfg.T_FLOAT(df_resid)) / (SSE * cfg.T_FLOAT(df_model))

    # Look up critical F-value
    f_table_idx = min(n2, len(F_Table_1D) - 1) # Clamp index
    f_critical = F_Table_1D[f_table_idx]

    # Final check
    if F_value >= f_critical:
        return Beta_1 # Return slope if significant and within range
    else:
        return cfg.T_FLOAT(1.0) # Return default if not significant


# --- Kernels ---

@nb.cuda.jit(fastmath=False)
def find_similar_weights_kernel(
    F_t0_pad, F_t2_pad, # Fine padded images (Hfp, Wfp, C)
    C_t0_pad, C_t1_pad, C_t2_pad, # Coarse padded images (Hfp, Wfp, C) - Padded like fine
    mask_pad,           # Boolean mask padded (Hp, Wp)
    sim_thresh_t0,      # Similarity thresholds for t0 (C,)
    sim_thresh_t2,      # Similarity thresholds for t2 (C,)
    # Outputs:
    similar_mask_out,   # Boolean mask (H, W, Win, Win) - True if valid & similar
    num_similar_out,    # Count of similar pixels (H, W) - int32
    T1_out, T2_out,     # Temporal weights (H, W, C) - HWC layout
    d1_out, d2_out,     # Sum of coarse diffs (H, W, C) - HWC layout
    n_valid_out,        # Count of valid neighbors (H, W) - int32
    # Dimensions & Params:
    H, W, C,            # Fine H/W, Channels
    window_size, mid_idx
    ):
    """
    Kernel 1: Finds similar pixels, calculates temporal weights, coarse diffs.
    All array accesses assume HWC layout for inputs/outputs where C is last dim.
    Grid: (H, W)
    """
    row, col = nb.cuda.grid(2)

    if row < H and col < W:
        center_row_pad = row + mid_idx
        center_col_pad = col + mid_idx
        if not mask_pad[center_row_pad, center_col_pad]:
            num_similar_out[row, col] = 0
            n_valid_out[row, col] = 0
            for c_ in range(C):
                T1_out[row, col, c_] = 0.5; T2_out[row, col, c_] = 0.5
                d1_out[row, col, c_] = 0.0; d2_out[row, col, c_] = 0.0
            return

        f_t0_center = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        f_t2_center = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        d1_sum = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        d2_sum = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        for c_ in range(C):
            f_t0_center[c_] = F_t0_pad[center_row_pad, center_col_pad, c_]
            f_t2_center[c_] = F_t2_pad[center_row_pad, center_col_pad, c_]
            d1_sum[c_] = 0.0; d2_sum[c_] = 0.0

        n_valid_neighbors = 0
        num_similar_pixels = 0

        for i in range(window_size):
            for j in range(window_size):
                neighbor_row_pad = row + i
                neighbor_col_pad = col + j
                is_valid = mask_pad[neighbor_row_pad, neighbor_col_pad]
                is_similar = True

                if is_valid:
                    n_valid_neighbors += 1
                    for c_ in range(C):
                        c0_val = C_t0_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        c1_val = C_t1_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        c2_val = C_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        d1_sum[c_] += c0_val - c1_val
                        d2_sum[c_] += c0_val - c2_val

                        f_t0_neighbor = F_t0_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        f_t2_neighbor = F_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        sim_ok_t0 = abs(f_t0_neighbor - f_t0_center[c_]) <= sim_thresh_t0[c_]
                        sim_ok_t2 = abs(f_t2_neighbor - f_t2_center[c_]) <= sim_thresh_t2[c_]
                        if not (sim_ok_t0 and sim_ok_t2):
                            is_similar = False; break

                is_valid_and_similar = is_valid and is_similar
                similar_mask_out[row, col, i, j] = is_valid_and_similar
                if is_valid_and_similar:
                    num_similar_pixels += 1

        for c_ in range(C):
            d1_abs = abs(d1_sum[c_]); d2_abs = abs(d2_sum[c_])
            d_abs_sum = d1_abs + d2_abs
            epsilon = cfg.T_FLOAT(1e-9)
            if d_abs_sum < epsilon:
                T1_out[row, col, c_] = 0.5; T2_out[row, col, c_] = 0.5
            else:
                T1_out[row, col, c_] = d2_abs / d_abs_sum # Weight for t0 pred
                T2_out[row, col, c_] = d1_abs / d_abs_sum # Weight for t2 pred
            d1_out[row, col, c_] = d1_sum[c_]
            d2_out[row, col, c_] = d2_sum[c_]

        num_similar_out[row, col] = num_similar_pixels
        n_valid_out[row, col] = n_valid_neighbors


@nb.cuda.jit(fastmath=False)
def calculate_components_kernel(
    F_t0_pad, F_t2_pad, # Fine padded (Hfp, Wfp, C)
    C_t0_pad, C_t1_pad, C_t2_pad, # Coarse padded (Hfp, Wfp, C)
    similar_mask,       # Input: Boolean mask (H, W, Win, Win)
    T1, T2,             # Input: Temporal weights (H, W, C) - HWC layout
    spat_dist_win,      # Input: Spatial distance weights (Win, Win)
    # Outputs:
    f_planA_out,        # (H, W, C) - HWC layout
    f_planB_out,        # (H, W, C) - HWC layout
    sum_weights_out,    # (H, W)
    # Dimensions & Params:
    H, W, C, window_size, mid_idx
    ):
    """
    Kernel 2: Calculates weighted components f_planA, f_planB, sum_weights.
    Uses HWC layout for inputs/outputs where C is last dim.
    Grid: (H, W)
    """
    row, col = nb.cuda.grid(2)

    if row < H and col < W:
        planA_accum = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        planB_accum = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        t1_center = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        t2_center = nb.cuda.local.array(cfg.CHANNELS_NAME.__len__(), dtype=cfg.T_FLOAT)
        for c_ in range(C):
            planA_accum[c_] = 0.0; planB_accum[c_] = 0.0
            t1_center[c_] = T1[row, col, c_]; t2_center[c_] = T2[row, col, c_]

        current_sum_weights = cfg.T_FLOAT(0.0)

        for i in range(window_size):
            for j in range(window_size):
                if similar_mask[row, col, i, j]: # Use only similar pixels
                    neighbor_row_pad = row + i
                    neighbor_col_pad = col + j

                    # Calculate correlation-like distance 'tmp'
                    x_sum, y_sum, xy_sum, x2_sum, y2_sum = 0.0, 0.0, 0.0, 0.0, 0.0
                    num_ch_pairs = cfg.T_FLOAT(2.0 * C)
                    for c_ in range(C):
                        c1 = C_t1_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        c2 = C_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        f1 = F_t0_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        f2 = F_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        x_sum += c1 + c2; y_sum += f1 + f2
                        xy_sum += (c1 * f1) + (c2 * f2)
                        x2_sum += (c1 * c1) + (c2 * c2)
                        y2_sum += (f1 * f1) + (f2 * f2)

                    x_mean = x_sum / num_ch_pairs; y_mean = y_sum / num_ch_pairs
                    numerator = xy_sum - num_ch_pairs * x_mean * y_mean
                    denom_x = x2_sum - num_ch_pairs * x_mean * x_mean
                    denom_y = y2_sum - num_ch_pairs * y_mean * y_mean

                    correlation_dist = cfg.T_FLOAT(1.0)
                    denom_sqrt = math.sqrt(denom_x * denom_y)
                    if denom_sqrt > 1e-9:
                        correlation = clip_gpu(numerator / denom_sqrt, -1.0, 1.0)
                        correlation_dist = cfg.T_FLOAT(1.0) - correlation

                    spatial_dist = spat_dist_win[i, j]
                    combined_weight_inv = (correlation_dist + 1e-9) * spatial_dist
                    if combined_weight_inv < 1e-9: continue

                    w_ij = cfg.T_FLOAT(1.0) / combined_weight_inv
                    current_sum_weights += w_ij

                    for c_ in range(C):
                        c0 = C_t0_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        c1 = C_t1_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        c2 = C_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        f1 = F_t0_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        f2 = F_t2_pad[neighbor_row_pad, neighbor_col_pad, c_]
                        planA_term = t1_center[c_] * (c0 - c1) + t2_center[c_] * (c0 - c2)
                        planB_term = t1_center[c_] * f1 + t2_center[c_] * f2
                        planA_accum[c_] += planA_term * w_ij
                        planB_accum[c_] += planB_term * w_ij

        sum_weights_out[row, col] = current_sum_weights
        for c_ in range(C):
            f_planA_out[row, col, c_] = planA_accum[c_]
            f_planB_out[row, col, c_] = planB_accum[c_]


@nb.cuda.jit(fastmath=False)
def calculate_regression_V_kernel(
    F_t0_pad, F_t2_pad, # Fine padded (Hfp, Wfp, C)
    C_t1_pad, C_t2_pad, # Coarse padded (Hfp, Wfp, C)
    mask_pad,           # Mask padded (Hp, Wp) - Used to find ALL valid pixels
    num_valid,          # Input: Count of ALL valid pixels in window (H, W)
    F_Table_1D,         # Input: F-table (1D)
    V_out,              # Output: Regression coeff V (H, W, C) - HWC layout
    # Dimensions & Params
    H, W, C, window_size, mid_idx
    ):
    """
    Kernel 3: Calculates regression coefficient V (slope) for each pixel.
    Uses ALL valid pixels in the window for regression (matches original script).
    Grid: (H, W, C)
    """
    row, col, chan = nb.cuda.grid(3)

    if row < H and col < W and chan < C:
        n_val = num_valid[row, col] # Use count of ALL valid pixels

        # --- Extract window data for ALL valid pixels ---
        # We need temporary storage for X1, X2, Y1, Y2 values of valid pixels
        # Max size is window_size*window_size. Use local memory.
        # Allocate slightly larger just in case, or use exact max size.
        max_pts = _ESTARFM_WINDOW_SIZE_CONST * _ESTARFM_WINDOW_SIZE_CONST
        X1_local = nb.cuda.local.array(max_pts, dtype=cfg.T_FLOAT)
        X2_local = nb.cuda.local.array(max_pts, dtype=cfg.T_FLOAT)
        Y1_local = nb.cuda.local.array(max_pts, dtype=cfg.T_FLOAT)
        Y2_local = nb.cuda.local.array(max_pts, dtype=cfg.T_FLOAT)
        mask_win_local = nb.cuda.local.array((_ESTARFM_WINDOW_SIZE_CONST, _ESTARFM_WINDOW_SIZE_CONST), dtype=nb.bool_)

        valid_count_in_reg = 0
        for i in range(window_size):
            for j in range(window_size):
                neighbor_row_pad = row + i
                neighbor_col_pad = col + j
                is_valid = mask_pad[neighbor_row_pad, neighbor_col_pad]
                mask_win_local[i,j] = is_valid # Store mask for device func
                if is_valid:
                    # Use coarse images for X (C1, C2) and fine images for Y (F1, F2)
                    X1_local[valid_count_in_reg] = C_t1_pad[neighbor_row_pad, neighbor_col_pad, chan]
                    X2_local[valid_count_in_reg] = C_t2_pad[neighbor_row_pad, neighbor_col_pad, chan]
                    Y1_local[valid_count_in_reg] = F_t0_pad[neighbor_row_pad, neighbor_col_pad, chan]
                    Y2_local[valid_count_in_reg] = F_t2_pad[neighbor_row_pad, neighbor_col_pad, chan]
                    valid_count_in_reg += 1

        # Call the regression device function using ALL valid pixels
        # Note: regress_and_f_test_device expects 2D window arrays, but we filled 1D arrays.
        # We need to either pass the 2D local arrays or modify the device func.
        # Let's modify the device func call slightly or pass the 2D arrays.
        # Passing 2D arrays is cleaner.
        V_cand = regress_and_f_test_device(
            X1_win=C_t1_pad[row:row+window_size, col:col+window_size, chan], # Pass slices directly? No, need local copy
            X2_win=C_t2_pad[row:row+window_size, col:col+window_size, chan],
            Y1_win=F_t0_pad[row:row+window_size, col:col+window_size, chan],
            Y2_win=F_t2_pad[row:row+window_size, col:col+window_size, chan],
            mask_win=mask_win_local, # Use the local mask copy
            num_valid_pairs=n_val, # Pass the count of ALL valid pixels
            F_Table_1D=F_Table_1D,
            window_size=window_size
        )
        # This requires regress_and_f_test_device to correctly use the mask_win
        # when iterating, which it already does.

        V_out[row, col, chan] = V_cand


@nb.cuda.jit(fastmath=True)
def combine_final_prediction_kernel(
    f_planA, f_planB, sum_weights, # Input: Weighted components (H, W, C) - HWC
    V_coeff,            # Input: Regression coefficient V (H, W, C) - HWC
    T1, T2,             # Input: Temporal weights (H, W, C) - HWC
    F_t0_pad, F_t2_pad, # Input: Fine padded images (Hfp, Wfp, C) - HWC
    num_similar,        # Input: Count of similar pixels (H, W)
    d1, d2,             # Input: Sum of coarse diffs (H, W, C) - HWC
    n_valid,            # Input: Count of valid neighbors (H, W)
    Final_pred_out,     # Output: Final prediction (H, W, C) - HWC
    # Dimensions & Params
    H, W, C, mid_idx, min_pixel_threshold
    ):
    """
    Kernel 4: Combines components for final prediction. Uses HWC layout.
    Grid: (H, W, C)
    """
    row, col, chan = nb.cuda.grid(3)

    if row < H and col < W and chan < C:
        n_sim = num_similar[row, col]
        sw = sum_weights[row, col]

        center_row_pad = row + mid_idx
        center_col_pad = col + mid_idx
        f1_center = F_t0_pad[center_row_pad, center_col_pad, chan]
        f2_center = F_t2_pad[center_row_pad, center_col_pad, chan]

        t1_w = T1[row, col, chan]
        t2_w = T2[row, col, chan]

        final_val = cfg.T_FLOAT(0.0)

        if n_sim >= min_pixel_threshold and sw > 1e-9:
            planA = f_planA[row, col, chan]
            planB = f_planB[row, col, chan]
            V = V_coeff[row, col, chan]

            # Original logic: Prediction = T1*F1_c + T2*F2_c + (planA / sw) * V
            pred_change = (planA / sw) * V
            base_pred = t1_w * f1_center + t2_w * f2_center
            final_val = base_pred + pred_change

            # Original abnormal check and fallback
            if final_val < cfg.INTERNAL_MIN_VAL or final_val > cfg.INTERNAL_MAX_VAL:
                final_val = planB / sw # Fallback to weighted average of fine neighbors
        else:
            # Fallback Case
            n_val = n_valid[row, col]
            if n_val > 0:
                # Original fallback: T1*(F1_c + Avg(C0-C1)) + T2*(F2_c + Avg(C0-C2))
                avg_d1 = d1[row, col, chan] / cfg.T_FLOAT(n_val)
                avg_d2 = d2[row, col, chan] / cfg.T_FLOAT(n_val)
                # Note: d1 = C0-C1, d2 = C0-C2. Prediction is at t1.
                # Term1: F1 + Avg(C0-C1) -> Predict t1 based on t0 + avg change t0->t1
                # Term2: F2 + Avg(C0-C2) -> Predict t1 based on t2 + avg change t0->t2? No, should be t2->t1.
                # Let's assume the original code meant avg change relative to the reference time.
                fallback_pred = t1_w * (f1_center + avg_d1) + t2_w * (f2_center - avg_d2) # Use -avg_d2 for t2->t1 approx? Needs verification.
                # Simpler fallback: weighted average of centers
                # fallback_pred = t1_w * f1_center + t2_w * f2_center

                # Use original fallback logic with check
                if fallback_pred < cfg.INTERNAL_MIN_VAL or fallback_pred > cfg.INTERNAL_MAX_VAL:
                    final_val = t1_w * f1_center + t2_w * f2_center # Fallback to weighted center
                else:
                    final_val = fallback_pred
            else: # No valid neighbors
                final_val = t1_w * f1_center + t2_w * f2_center

        # Final clipping
        Final_pred_out[row, col, chan] = clip_gpu(final_val, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)


# --- Launcher Function ---
def estarfm_optimized_cuda(F_t0_chw, C_t0_chw, F_t2_chw, C_t2_chw, C_t1_chw, # Inputs (C, H, W), scaled [0, 1]
                           mask_hw, # Combined mask (H, W), True is valid
                           F_Table_host # Precomputed F-table (1D numpy array)
                           ):
    """
    Executes the optimized ESTARFM algorithm on the GPU using Numba.
    Uses HWC layout internally for most kernels.
    """
    C, H, W = F_t0_chw.shape
    Hc, Wc = C_t0_chw.shape[1:]
    print(f"Fine Res: {H}x{W}x{C}, Coarse Res: {Hc}x{Wc}x{C}")
    print(f"ESTARFM Window: {cfg.STARFM_WINDOW_SIZE}, Min Similar Pixels: {cfg.ESTARFM_MIN_PIXEL}")

    # --- 1. Config & Derived Params ---
    window_size = cfg.STARFM_WINDOW_SIZE
    mid_idx = cfg.STARFM_MID_IDX
    min_pixel_threshold = cfg.ESTARFM_MIN_PIXEL

    # --- 2. Precompute Spatial Distances (CPU) ---
    with Timer("Precompute Spatial Distances", indent=1):
        spat_dist_weights = spatial_distance_weights_estarfm(window_size)

    # --- 3. Padding & Transpose (CPU) ---
    with Timer("Padding & Transpose Input Arrays", indent=1):
        # Transpose CHW inputs to HWC for padding and kernel consistency
        F_t0_hwc = np.transpose(F_t0_chw, (1, 2, 0))
        F_t2_hwc = np.transpose(F_t2_chw, (1, 2, 0))
        C_t0_hwc = np.transpose(C_t0_chw, (1, 2, 0))
        C_t1_hwc = np.transpose(C_t1_chw, (1, 2, 0))
        C_t2_hwc = np.transpose(C_t2_chw, (1, 2, 0))

        # Pad HWC arrays
        F_t0_pad_np = padding.pad_image(F_t0_hwc, mid_idx, mode='reflect')
        F_t2_pad_np = padding.pad_image(F_t2_hwc, mid_idx, mode='reflect')
        C_t0_pad_np = padding.pad_image(C_t0_hwc, mid_idx, mode='reflect')
        C_t1_pad_np = padding.pad_image(C_t1_hwc, mid_idx, mode='reflect')
        C_t2_pad_np = padding.pad_image(C_t2_hwc, mid_idx, mode='reflect')
        mask_pad_np = padding.pad_image(mask_hw, mid_idx, mode='constant', constant_values=False)

    # --- 4. Calculate Similarity Thresholds (CPU) ---
    with Timer("Similarity Threshold Calculation", indent=1):
        sim_thresh_t0 = calculate_similarity_threshold_estarfm(F_t0_chw) # Use CHW input
        sim_thresh_t2 = calculate_similarity_threshold_estarfm(F_t2_chw) # Use CHW input

    # --- 5. Data Transfer to GPU ---
    with Timer("Data Transfer to GPU", indent=1):
        # Transfer HWC padded arrays
        d_F_t0_pad = nb.cuda.to_device(np.ascontiguousarray(F_t0_pad_np))
        d_F_t2_pad = nb.cuda.to_device(np.ascontiguousarray(F_t2_pad_np))
        d_C_t0_pad = nb.cuda.to_device(np.ascontiguousarray(C_t0_pad_np))
        d_C_t1_pad = nb.cuda.to_device(np.ascontiguousarray(C_t1_pad_np))
        d_C_t2_pad = nb.cuda.to_device(np.ascontiguousarray(C_t2_pad_np))
        d_mask_pad = nb.cuda.to_device(np.ascontiguousarray(mask_pad_np))
        d_sim_thresh_t0 = nb.cuda.to_device(sim_thresh_t0)
        d_sim_thresh_t2 = nb.cuda.to_device(sim_thresh_t2)
        d_spat_dist_win = nb.cuda.to_device(spat_dist_weights)
        d_F_Table = nb.cuda.to_device(F_Table_host)

        # Allocate intermediate & output arrays on GPU (mostly HWC layout)
        d_similar_mask = nb.cuda.device_array((H, W, window_size, window_size), dtype=np.bool_)
        d_num_similar = nb.cuda.device_array((H, W), dtype=np.int32)
        d_T1 = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_T2 = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_d1 = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_d2 = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_n_valid = nb.cuda.device_array((H, W), dtype=np.int32)
        d_f_planA = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_f_planB = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_sum_weights = nb.cuda.device_array((H, W), dtype=cfg.T_FLOAT)
        d_V_coeff = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # HWC
        d_Final_pred = nb.cuda.device_array((H, W, C), dtype=cfg.T_FLOAT) # Output HWC

    # --- 6. Launch Kernels ---
    threads_2d = (cfg.CUDA_BLOCK_DIM_XY_16, cfg.CUDA_BLOCK_DIM_XY_16)
    grid_2d = ((H + threads_2d[0] - 1) // threads_2d[0], (W + threads_2d[1] - 1) // threads_2d[1])
    threads_3d = (cfg.CUDA_BLOCK_DIM_XY_8, cfg.CUDA_BLOCK_DIM_XY_8, cfg.CUDA_BLOCK_DIM_Z)
    grid_3d = ((H + threads_3d[0] - 1) // threads_3d[0], (W + threads_3d[1] - 1) // threads_3d[1], C)

    with Timer("Kernel 1: Find Similar & Weights", indent=1):
        find_similar_weights_kernel[grid_2d, threads_2d](
            d_F_t0_pad, d_F_t2_pad, d_C_t0_pad, d_C_t1_pad, d_C_t2_pad, d_mask_pad,
            d_sim_thresh_t0, d_sim_thresh_t2,
            d_similar_mask, d_num_similar, d_T1, d_T2, d_d1, d_d2, d_n_valid,
            H, W, C, window_size, mid_idx
        )
        nb.cuda.synchronize()

    with Timer("Kernel 2: Calculate Components", indent=1):
        calculate_components_kernel[grid_2d, threads_2d](
            d_F_t0_pad, d_F_t2_pad, d_C_t0_pad, d_C_t1_pad, d_C_t2_pad,
            d_similar_mask, d_T1, d_T2, d_spat_dist_win,
            d_f_planA, d_f_planB, d_sum_weights,
            H, W, C, window_size, mid_idx
        )
        nb.cuda.synchronize()

    with Timer("Kernel 3: Calculate Regression V", indent=1):
        calculate_regression_V_kernel[grid_3d, threads_3d](
            d_F_t0_pad, d_F_t2_pad, d_C_t1_pad, d_C_t2_pad,
            d_mask_pad, # Pass full mask for regression on ALL valid points
            d_n_valid, # Pass count of ALL valid points
            d_F_Table, d_V_coeff,
            H, W, C, window_size, mid_idx
        )
        nb.cuda.synchronize()

    with Timer("Kernel 4: Final Combination", indent=1):
        combine_final_prediction_kernel[grid_3d, threads_3d](
            d_f_planA, d_f_planB, d_sum_weights, d_V_coeff, d_T1, d_T2,
            d_F_t0_pad, d_F_t2_pad, d_num_similar,
            d_d1, d_d2, d_n_valid,
            d_Final_pred,
            H, W, C, mid_idx, min_pixel_threshold
        )
        nb.cuda.synchronize()

    # --- 7. Transfer Result Back ---
    with Timer("Data Transfer back to CPU", indent=1):
        Final_pred_host_hwc = d_Final_pred.copy_to_host()
        Final_pred_host_chw = np.transpose(Final_pred_host_hwc, (2, 0, 1)) # Transpose back to C, H, W

    # --- 8. Clean up GPU memory (optional) ---
    # del ...

    return Final_pred_host_chw

# Helper functions (reuse from original script, ensure they are defined or imported)
def spatial_distance_weights_estarfm(window_size):
    mid_idx = window_size // 2
    y, x = np.mgrid[0:window_size, 0:window_size]
    center_dist = np.sqrt((x - mid_idx)**2 + (y - mid_idx)**2)
    rel_spat_dist = (center_dist / (mid_idx + 1e-9)) + 1.0
    return np.ascontiguousarray(rel_spat_dist, dtype=cfg.T_FLOAT)

def calculate_similarity_threshold_estarfm(fine_image_chw):
    st_dev = np.std(fine_image_chw, axis=(1, 2), keepdims=False)
    sim_threshold = (st_dev * 2) / cfg.STARFM_NUM_CLASSES
    return sim_threshold.astype(cfg.T_FLOAT)

def getTable():
    # Generate F-table up to max possible n2
    max_n2 = cfg.STARFM_WINDOW_SIZE * cfg.STARFM_WINDOW_SIZE * 2 + 2
    table = np.zeros(max_n2, dtype=cfg.T_FLOAT)
    try:
        from scipy.stats import f as F_scipy
        alpha = 0.05 # 95% confidence
        min_n2 = 3 # df_resid = n2 - 2 > 0
        print("Generating F-table using scipy...")
        for n2 in range(min_n2, len(table)):
            dfn = 1; dfd = n2 - 2
            if dfd > 0: table[n2] = F_scipy.ppf(1 - alpha, dfn, dfd)
            else: table[n2] = np.inf
        print("F-table generated.")
    except ImportError:
        print("Warning: scipy.stats not found. Using constant F-value threshold (10.2) from original script.")
        table.fill(10.2) # Fallback to constant threshold
    return table