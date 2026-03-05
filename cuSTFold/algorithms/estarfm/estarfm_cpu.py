# cuSTFold/algorithms/estarfm/estarfm_cpu.py
# Description: Conceptual CPU implementation of ESTARFM.
# 说明: ESTARFM 的概念性 CPU 实现。

import numpy as np
import math
from tqdm import tqdm
try:
    from scipy.stats import f as F_scipy # For F-test
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
# Use relative imports within the package
from ...models.base_model import BaseModelImplementation
from ...preprocessing import scaling, padding, similarity
from ...utils.timer import Timer
from ... import config_global as cfg

class ESTARFM_CPU(BaseModelImplementation):
    """Conceptual CPU implementation of ESTARFM."""
    """ESTARFM 的概念性 CPU 实现。"""
    def __init__(self, params, verbose=True):
        super().__init__(params, verbose)
        self.window_size = params.get('window_size', cfg.STARFM_WINDOW_SIZE)
        self.num_classes = params.get('num_classes', cfg.STARFM_NUM_CLASSES)
        self.min_pixel = params.get('min_pixel', cfg.ESTARFM_MIN_PIXEL)
        if self.window_size % 2 == 0: raise ValueError("window_size must be odd.")
        self.mid_idx = self.window_size // 2

        self._log("Precomputing spatial distance weights (CPU)...", indent=1)
        self.spat_dist_weights = similarity.spatial_distance_weights(self.window_size)
        self._log("  Done.", indent=2)

        self._log("Generating F-table (CPU)...", indent=1)
        self.F_table = self._generate_f_table()
        self._log("  Done.", indent=2)

    def _generate_f_table(self):
        """Generates F-table using Scipy or fallback."""
        max_n2 = self.window_size * self.window_size * 2 + 2
        table = np.full(max_n2, 10.2, dtype=cfg.T_FLOAT) # Fallback value
        if SCIPY_AVAILABLE:
            alpha = 0.05; min_n2 = 3
            for n2 in range(min_n2, len(table)):
                dfn = 1; dfd = n2 - 2
                if dfd > 0: table[n2] = F_scipy.ppf(1 - alpha, dfn, dfd)
                else: table[n2] = np.inf
        else:
            self._log("WARNING: scipy.stats not found. Using constant F-value threshold (10.2).", indent=2)
        return table

    def _regress_and_f_test_cpu(self, X1_vals, X2_vals, Y1_vals, Y2_vals, n_pairs):
        """CPU version of regression and F-test for V coefficient."""
        if n_pairs < 3: return 1.0
        n2 = 2 * n_pairs
        X = np.concatenate((X1_vals, X2_vals))
        Y = np.concatenate((Y1_vals, Y2_vals))

        sum_X = np.sum(X); sum_Y = np.sum(Y)
        sum_XY = np.sum(X * Y); sum_X2 = np.sum(X**2); sum_Y2 = np.sum(Y**2)
        X_mean = sum_X / n2; Y_mean = sum_Y / n2

        denominator = sum_X2 - n2 * X_mean**2
        if abs(denominator) < 1e-9: Beta_1 = 0.0
        else: Beta_1 = (sum_XY - n2 * X_mean * Y_mean) / denominator

        if not (0.0 < Beta_1 <= 5.0): return 1.0

        Beta_0 = Y_mean - Beta_1 * X_mean
        SSE = sum_Y2 - Beta_0 * sum_Y - Beta_1 * sum_XY
        SSE = max(0.0, SSE)

        df_model = 1; df_resid = n2 - 2
        if df_resid <= 0: return 1.0

        if SSE < 1e-9: F_value = 1e10
        else:
            SST = sum_Y2 - n2 * Y_mean**2
            SSR = max(0.0, SST - SSE)
            F_value = (SSR * df_resid) / (SSE * df_model)

        f_critical = self.F_table[min(n2, len(self.F_table) - 1)]
        return Beta_1 if F_value >= f_critical else 1.0

    def preprocess(self):
        """Prepare inputs for CPU ESTARFM."""
        self._log("Applying ESTARFM CPU preprocessing...", indent=1)
        # Data loaded and scaled [0, 1], CHW format
        self.F_t0 = self.input_data.get('F_t0')
        self.C_t0 = self.input_data.get('C_t0')
        self.F_t2 = self.input_data.get('F_t2')
        self.C_t2 = self.input_data.get('C_t2')
        self.C_t1 = self.input_data.get('C_t1')
        self.mask = self.input_data.get('mask')
        if self.F_t0 is None or self.C_t0 is None or self.F_t2 is None or \
           self.C_t2 is None or self.C_t1 is None or self.mask is None:
            raise ValueError("Missing required inputs/mask for ESTARFM.")

        C, H, W = self.F_t0.shape
        self.original_shape = (H, W); self.num_channels = C

        with Timer("CPU Similarity Thresholds", indent=2, verbose=self.verbose):
            self.sim_thresh_t0 = similarity.calculate_similarity_threshold(self.F_t0, self.num_classes)
            self.sim_thresh_t2 = similarity.calculate_similarity_threshold(self.F_t2, self.num_classes)

        with Timer("CPU Padding", indent=2, verbose=self.verbose):
            # Pad all inputs with the same large window for simplicity
            self.F_t0_pad = padding.pad_image(self.F_t0, self.mid_idx, mode='reflect')
            self.C_t0_pad = padding.pad_image(self.C_t0, self.mid_idx, mode='reflect')
            self.F_t2_pad = padding.pad_image(self.F_t2, self.mid_idx, mode='reflect')
            self.C_t2_pad = padding.pad_image(self.C_t2, self.mid_idx, mode='reflect')
            self.C_t1_pad = padding.pad_image(self.C_t1, self.mid_idx, mode='reflect')
            self.mask_pad = padding.pad_image(self.mask, self.mid_idx, mode='constant', constant_values=False)

        # Store necessary items
        self.preprocessed_data['F_t0_pad'] = self.F_t0_pad
        self.preprocessed_data['C_t0_pad'] = self.C_t0_pad
        self.preprocessed_data['F_t2_pad'] = self.F_t2_pad
        self.preprocessed_data['C_t2_pad'] = self.C_t2_pad
        self.preprocessed_data['C_t1_pad'] = self.C_t1_pad
        self.preprocessed_data['mask_pad'] = self.mask_pad
        self.preprocessed_data['sim_thresh_t0'] = self.sim_thresh_t0
        self.preprocessed_data['sim_thresh_t2'] = self.sim_thresh_t2
        self.preprocessed_data['spat_dist_weights'] = self.spat_dist_weights

    def run(self):
        """Execute the core CPU ESTARFM algorithm."""
        self._log("Running ESTARFM CPU Core (This will be slow!)...", indent=1)
        F_t0_pad = self.preprocessed_data['F_t0_pad']
        C_t0_pad = self.preprocessed_data['C_t0_pad']
        F_t2_pad = self.preprocessed_data['F_t2_pad']
        C_t2_pad = self.preprocessed_data['C_t2_pad']
        C_t1_pad = self.preprocessed_data['C_t1_pad']
        mask_pad = self.preprocessed_data['mask_pad']
        sim_t0 = self.preprocessed_data['sim_thresh_t0']
        sim_t2 = self.preprocessed_data['sim_thresh_t2']
        spat_dist = self.preprocessed_data['spat_dist_weights']
        C, H, W = self.num_channels, self.original_shape[0], self.original_shape[1]
        nodata_val = cfg.IMG_NODATA
        window_size = self.window_size
        mid_idx = self.mid_idx

        prediction = np.full((C, H, W), cfg.INTERNAL_MIN_VAL, dtype=cfg.T_FLOAT)

        for r in tqdm(range(H), desc="ESTARFM CPU Rows", disable=not self.verbose):
            for c_idx in range(W):
                center_r_pad = r + mid_idx
                center_c_pad = c_idx + mid_idx

                if not mask_pad[center_r_pad, center_c_pad]: continue

                f_t0_center = F_t0_pad[:, center_r_pad, center_c_pad]
                f_t2_center = F_t2_pad[:, center_r_pad, center_c_pad]

                # --- Pass 1: Find similar, calc weights/diffs ---
                similar_mask_win = np.zeros((window_size, window_size), dtype=bool)
                d1_sum = np.zeros(C, dtype=cfg.T_FLOAT)
                d2_sum = np.zeros(C, dtype=cfg.T_FLOAT)
                n_valid_neighbors = 0
                num_similar_pixels = 0

                # Temp storage for regression
                valid_X1, valid_X2, valid_Y1, valid_Y2 = [], [], [], []

                for i in range(window_size):
                    for j in range(window_size):
                        nrp, ncp = r + i, c_idx + j
                        is_valid = mask_pad[nrp, ncp]
                        is_similar = True
                        if is_valid:
                            n_valid_neighbors += 1
                            c0_vals = C_t0_pad[:, nrp, ncp]
                            c1_vals = C_t1_pad[:, nrp, ncp]
                            c2_vals = C_t2_pad[:, nrp, ncp]
                            f1_vals = F_t0_pad[:, nrp, ncp]
                            f2_vals = F_t2_pad[:, nrp, ncp]

                            d1_sum += c0_vals - c1_vals
                            d2_sum += c0_vals - c2_vals

                            # Check similarity across all channels
                            sim_ok = np.all((np.abs(f1_vals - f_t0_center) <= sim_t0) & \
                                            (np.abs(f2_vals - f_t2_center) <= sim_t2))
                            if not sim_ok: is_similar = False

                            # Store values for regression (all valid points)
                            valid_X1.extend(c1_vals)
                            valid_X2.extend(c2_vals)
                            valid_Y1.extend(f1_vals)
                            valid_Y2.extend(f2_vals)

                        is_valid_and_similar = is_valid and is_similar
                        similar_mask_win[i, j] = is_valid_and_similar
                        if is_valid_and_similar: num_similar_pixels += 1

                # Temporal weights
                T1 = np.full(C, 0.5, dtype=cfg.T_FLOAT)
                T2 = np.full(C, 0.5, dtype=cfg.T_FLOAT)
                d1_abs, d2_abs = np.abs(d1_sum), np.abs(d2_sum)
                d_abs_sum = d1_abs + d2_abs
                mask_nz = d_abs_sum > 1e-9
                T1[mask_nz] = d2_abs[mask_nz] / d_abs_sum[mask_nz]
                T2[mask_nz] = d1_abs[mask_nz] / d_abs_sum[mask_nz]

                # --- Check if enough similar pixels ---
                if num_similar_pixels >= self.min_pixel:
                    # --- Pass 2: Calculate components A, B, sum_weights ---
                    planA_accum = np.zeros(C, dtype=cfg.T_FLOAT)
                    planB_accum = np.zeros(C, dtype=cfg.T_FLOAT)
                    current_sum_weights = 0.0

                    for i in range(window_size):
                        for j in range(window_size):
                            if similar_mask_win[i, j]:
                                nrp, ncp = r + i, c_idx + j
                                # Correlation distance calculation (CPU version)
                                c1 = C_t1_pad[:, nrp, ncp]; c2 = C_t2_pad[:, nrp, ncp]
                                f1 = F_t0_pad[:, nrp, ncp]; f2 = F_t2_pad[:, nrp, ncp]
                                x_vals = np.concatenate((c1, c2)); y_vals = np.concatenate((f1, f2))
                                corr_matrix = np.corrcoef(x_vals, y_vals)
                                correlation = corr_matrix[0, 1]
                                if np.isnan(correlation): correlation = 0.0 # Handle NaN correlation
                                correlation_dist = 1.0 - correlation

                                spatial_dist_ij = spat_dist[i, j]
                                combined_weight_inv = (correlation_dist + 1e-9) * spatial_dist_ij
                                if combined_weight_inv < 1e-9: continue
                                w_ij = 1.0 / combined_weight_inv
                                current_sum_weights += w_ij

                                c0 = C_t0_pad[:, nrp, ncp]
                                planA_term = T1 * (c0 - c1) + T2 * (c0 - c2)
                                planB_term = T1 * f1 + T2 * f2
                                planA_accum += planA_term * w_ij
                                planB_accum += planB_term * w_ij

                    # --- Pass 3: Calculate V for each channel ---
                    V_coeff = np.ones(C, dtype=cfg.T_FLOAT)
                    # Use ALL valid pixels for regression
                    if n_valid_neighbors > 0:
                         V_coeff_cand = self._regress_and_f_test_cpu(
                             np.array(valid_X1), np.array(valid_X2),
                             np.array(valid_Y1), np.array(valid_Y2),
                             n_valid_neighbors # Pass count of ALL valid pixels
                         )
                         # In original code, V seems channel-independent? Re-check logic.
                         # Assuming V is calculated once using all channels' pairs.
                         V_coeff.fill(V_coeff_cand)


                    # --- Pass 4: Final prediction ---
                    if current_sum_weights > 1e-9:
                        pred_change = (planA_accum / current_sum_weights) * V_coeff
                        base_pred = T1 * f_t0_center + T2 * f_t2_center
                        final_val = base_pred + pred_change

                        # Fallback check
                        mask_abnormal = (final_val < cfg.INTERNAL_MIN_VAL) | (final_val > cfg.INTERNAL_MAX_VAL)
                        final_val[mask_abnormal] = (planB_accum / current_sum_weights)[mask_abnormal]

                        prediction[:, r, c_idx] = final_val
                    else: # Should not happen if num_similar >= min_pixel
                        prediction[:, r, c_idx] = T1 * f_t0_center + T2 * f_t2_center

                else:
                    # --- Fallback Case ---
                    if n_valid_neighbors > 0:
                        avg_d1 = d1_sum / n_valid_neighbors
                        avg_d2 = d2_sum / n_valid_neighbors
                        # Check original fallback logic carefully
                        fallback_pred = T1 * (f_t0_center + avg_d1) + T2 * (f_t2_center - avg_d2) # Check sign
                        mask_abnormal = (fallback_pred < cfg.INTERNAL_MIN_VAL) | (fallback_pred > cfg.INTERNAL_MAX_VAL)
                        fallback_pred[mask_abnormal] = (T1 * f_t0_center + T2 * f_t2_center)[mask_abnormal]
                        prediction[:, r, c_idx] = fallback_pred
                    else: # No valid neighbors at all
                        prediction[:, r, c_idx] = T1 * f_t0_center + T2 * f_t2_center

        self.result = prediction

    def postprocess(self):
        """Postprocessing for ESTARFM CPU (Clipping)."""
        self._log("Applying ESTARFM CPU postprocessing (Clipping)...", indent=1)
        if self.result is not None:
            self.result = np.clip(self.result, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)
            self._log(f"  Result clipped to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)