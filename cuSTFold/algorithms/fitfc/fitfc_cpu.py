# cuSTFold/algorithms/fitfc/fitfc_cpu.py
# Description: Conceptual CPU implementation of Fit-FC.
# 说明: Fit-FC 的概念性 CPU 实现。

import numpy as np
from tqdm import tqdm
try:
    from sklearn.linear_model import LinearRegression as SklearnLinearRegression
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Dummy class if sklearn not available
    class SklearnLinearRegression:
        def fit(self, X, y): self.coef_ = np.array([[0.0]]); self.intercept_ = np.array([np.mean(y)]); return self
# Use relative imports
from ...models.base_model import BaseModelImplementation
from ...preprocessing import scaling, padding, similarity, resampling
from ...utils.timer import Timer
from ... import config_global as cfg

class FitFC_CPU(BaseModelImplementation):
    """Conceptual CPU implementation of Fit-FC."""
    """Fit-FC 的概念性 CPU 实现。"""
    def __init__(self, params, verbose=True):
        super().__init__(params, verbose)
        self.RM_win_size = params.get('RM_win_size', cfg.FITFC_RM_WIN_SIZE)
        self.similar_win_size = params.get('similar_win_size', cfg.FITFC_SIMILAR_WIN_SIZE)
        self.similar_num = params.get('similar_num', cfg.FITFC_SIMILAR_NUM)
        if self.RM_win_size % 2 == 0 or self.similar_win_size % 2 == 0:
            raise ValueError("Window sizes must be odd.")
        self.RM_mid_idx = self.RM_win_size // 2
        self.sim_mid_idx = self.similar_win_size // 2
        if not SKLEARN_AVAILABLE:
             self._log("WARNING: scikit-learn not found. CPU Regression will use dummy values (0 slope).", indent=1)

        self._log("Precomputing similarity distances (CPU)...", indent=1)
        self.sim_distances = similarity.spatial_distance_weights(self.similar_win_size) # Actually 1 + d/mid
        # We need just d for the argsort step, recalculate or extract
        y, x = np.mgrid[0:self.similar_win_size, 0:self.similar_win_size]
        self.sim_distances_abs = np.sqrt((x - self.sim_mid_idx)**2 + (y - self.sim_mid_idx)**2).flatten()
        self._log("  Done.", indent=2)


    def preprocess(self):
        """Prepare inputs for CPU Fit-FC."""
        self._log("Applying Fit-FC CPU preprocessing...", indent=1)
        # Data loaded and scaled [0, 1], CHW format
        self.F_tb = self.input_data.get('F_tb') # Fine Base (t1)
        self.C_tb = self.input_data.get('C_tb') # Coarse Base (t1)
        self.C_tp = self.input_data.get('C_tp') # Coarse Pred (t2)
        self.mask = self.input_data.get('mask') # Combined mask (H, W)
        if self.F_tb is None or self.C_tb is None or self.C_tp is None or self.mask is None:
            raise ValueError("Missing required inputs/mask for Fit-FC.")

        C, H, W = self.F_tb.shape
        Hc, Wc = self.C_tb.shape[1:]
        self.original_shape = (H, W); self.num_channels = C
        self.scale_factor = H // Hc # Assume integer scale factor

        # Transpose to HWC for processing convenience
        self.F_tb_hwc = np.transpose(self.F_tb, (1, 2, 0))
        self.C_tb_hwc = np.transpose(self.C_tb, (1, 2, 0))
        self.C_tp_hwc = np.transpose(self.C_tp, (1, 2, 0))

        # Downscale coarse images (as done in original Fit-FC)
        with Timer("CPU Downscaling Coarse", indent=2, verbose=self.verbose):
            self.C_tb_coarse_hwc = resampling.downscale_local_mean(self.C_tb_hwc, self.scale_factor).astype(cfg.T_FLOAT)
            self.C_tp_coarse_hwc = resampling.downscale_local_mean(self.C_tp_hwc, self.scale_factor).astype(cfg.T_FLOAT)

        # Padding
        with Timer("CPU Padding", indent=2, verbose=self.verbose):
            self.F_tb_pad = padding.pad_image(self.F_tb_hwc, self.sim_mid_idx, mode='reflect')
            self.C_tb_coarse_pad = padding.pad_image(self.C_tb_coarse_hwc, self.RM_mid_idx, mode='reflect')
            self.C_tp_coarse_pad = padding.pad_image(self.C_tp_coarse_hwc, self.RM_mid_idx, mode='reflect')

        # Store preprocessed data
        self.preprocessed_data['F_tb_pad'] = self.F_tb_pad
        self.preprocessed_data['C_tb_coarse_pad'] = self.C_tb_coarse_pad
        self.preprocessed_data['C_tp_coarse_pad'] = self.C_tp_coarse_pad
        self.preprocessed_data['F_tb_hwc'] = self.F_tb_hwc # Needed for RM prediction step
        self.preprocessed_data['C_tb_coarse_hwc'] = self.C_tb_coarse_hwc # Needed for residual calc
        self.preprocessed_data['C_tp_coarse_hwc'] = self.C_tp_coarse_hwc # Needed for residual calc


    def _select_similar_pixels_cpu(self):
        """CPU implementation of selecting similar pixels."""
        H, W, C = self.F_tb_hwc.shape
        F_tb_pad = self.preprocessed_data['F_tb_pad']
        indices = np.empty((H, W, self.similar_num), dtype=np.uint32)
        weights = np.empty((H, W, self.similar_num), dtype=cfg.T_FLOAT)
        win_size = self.similar_win_size
        mid = self.sim_mid_idx
        k = self.similar_num
        distances_flat = self.sim_distances_abs # Use absolute distances for sorting

        for r in tqdm(range(H), desc="Fit-FC CPU Similar Pixels", disable=not self.verbose):
            for c_idx in range(W):
                center_vals = self.F_tb_hwc[r, c_idx, :]
                window = F_tb_pad[r:r + win_size, c_idx:c_idx + win_size, :]
                # Calculate mean absolute difference (MAD)
                diff = np.abs(window - center_vals) # Broadcasting
                mad_flat = np.mean(diff, axis=2).flatten()

                # Find k smallest MAD indices
                sim_indices_flat = np.argsort(mad_flat)[:k]

                # Calculate weights based on spatial distance
                # Use precomputed 1 + d/mid weights
                sim_dist_weights = 1.0 / self.sim_distances.flatten()[sim_indices_flat] # Reciprocal
                sum_w = np.sum(sim_dist_weights)
                if sum_w < 1e-9: sim_norm_weights = np.full(k, 1.0/k, dtype=cfg.T_FLOAT)
                else: sim_norm_weights = sim_dist_weights / sum_w

                indices[r, c_idx, :] = sim_indices_flat
                weights[r, c_idx, :] = sim_norm_weights

        return indices, weights

    def run(self):
        """Execute the core CPU Fit-FC algorithm."""
        self._log("Running Fit-FC CPU Core (This will be slow!)...", indent=1)
        F_tb_hwc = self.preprocessed_data['F_tb_hwc']
        C_tb_coarse_pad = self.preprocessed_data['C_tb_coarse_pad']
        C_tp_coarse_pad = self.preprocessed_data['C_tp_coarse_pad']
        C_tb_coarse = self.preprocessed_data['C_tb_coarse_hwc']
        C_tp_coarse = self.preprocessed_data['C_tp_coarse_hwc']

        C, H, W = self.num_channels, self.original_shape[0], self.original_shape[1]
        Hc, Wc = C_tb_coarse.shape[:2]
        RM_win = self.RM_win_size
        sim_win = self.similar_win_size
        sim_mid = self.sim_mid_idx

        # 1. Select Similar Pixels
        with Timer("CPU Select Similar Pixels", indent=2, verbose=self.verbose):
            similar_indices, similar_weights = self._select_similar_pixels_cpu()

        # Initialize output array
        Fit_FC_pred_hwc = np.zeros_like(F_tb_hwc)

        # 2. Loop through bands
        for band_idx in tqdm(range(C), desc="Fit-FC CPU Bands", disable=not self.verbose):
            # a. Regression Model Fitting
            with Timer(f"CPU Regression Band {band_idx}", indent=3, verbose=self.verbose):
                a = np.empty((Hc, Wc), dtype=cfg.T_FLOAT)
                b = np.empty((Hc, Wc), dtype=cfg.T_FLOAT)
                reg = SklearnLinearRegression()
                for r in range(Hc):
                    for c_idx in range(Wc):
                        C_tb_win = C_tb_coarse_pad[r:r+RM_win, c_idx:c_idx+RM_win, band_idx].flatten().reshape(-1, 1)
                        C_tp_win = C_tp_coarse_pad[r:r+RM_win, c_idx:c_idx+RM_win, band_idx].flatten().reshape(-1, 1)
                        if SKLEARN_AVAILABLE:
                            try:
                                reg.fit(C_tb_win, C_tp_win)
                                a[r, c_idx] = reg.coef_[0, 0] if reg.coef_.size > 0 else 0.0
                                b[r, c_idx] = reg.intercept_[0] if reg.intercept_.size > 0 else np.mean(C_tp_win)
                            except ValueError: # Handle cases with constant input
                                a[r, c_idx] = 0.0
                                b[r, c_idx] = np.mean(C_tp_win)
                        else: # Dummy regression
                             a[r, c_idx] = 0.0
                             b[r, c_idx] = np.mean(C_tp_win)

                # Calculate coarse residual
                r_coarse = C_tp_coarse[:, :, band_idx] - (C_tb_coarse[:, :, band_idx] * a + b)

            # b. Upsample a, b, r (using CPU resize)
            with Timer(f"CPU Resize Band {band_idx}", indent=3, verbose=self.verbose):
                a_fine = resampling.resize_image_cpu(a, (H, W), order=0).astype(cfg.T_FLOAT) # Nearest neighbor
                b_fine = resampling.resize_image_cpu(b, (H, W), order=0).astype(cfg.T_FLOAT) # Nearest neighbor
                r_fine = resampling.resize_image_cpu(r_coarse, (H, W), order=3).astype(cfg.T_FLOAT) # Cubic

            # c. Calculate RM prediction at fine scale
            band_RM_pred = F_tb_hwc[:, :, band_idx] * a_fine + b_fine

            # d. Spatial Filtering & Residual Compensation (Loop)
            with Timer(f"CPU Filtering/Compensation Band {band_idx}", indent=3, verbose=self.verbose):
                band_RM_pred_pad = padding.pad_image(band_RM_pred, sim_mid, mode='reflect')
                r_fine_pad = padding.pad_image(r_fine, sim_mid, mode='reflect')
                band_Fit_FC_pred = np.empty((H, W), dtype=cfg.T_FLOAT)

                for r in range(H):
                    for c_idx in range(W):
                        sim_idx_flat = similar_indices[r, c_idx, :]
                        sim_w = similar_weights[r, c_idx, :]

                        # Get neighbor values using flat indices
                        neighbor_rm_pred_win = band_RM_pred_pad[r:r+sim_win, c_idx:c_idx+sim_win]
                        neighbor_r_fine_win = r_fine_pad[r:r+sim_win, c_idx:c_idx+sim_win]

                        similar_rm_pred = neighbor_rm_pred_win.flatten()[sim_idx_flat]
                        similar_r_fine = neighbor_r_fine_win.flatten()[sim_idx_flat]

                        # Spatial filtering + Residual compensation
                        sf_pred = np.sum(sim_w * similar_rm_pred)
                        rc_pred = np.sum(sim_w * similar_r_fine)
                        band_Fit_FC_pred[r, c_idx] = sf_pred + rc_pred

                Fit_FC_pred_hwc[:, :, band_idx] = band_Fit_FC_pred

        # Transpose back to CHW
        self.result = np.transpose(Fit_FC_pred_hwc, (2, 0, 1))

    def postprocess(self):
        """Postprocessing for Fit-FC CPU (Clipping)."""
        self._log("Applying Fit-FC CPU postprocessing (Clipping)...", indent=1)
        if self.result is not None:
            # Original code clips 0-10000 then divides by 10000. We work in [0,1].
            self.result = np.clip(self.result, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)
            self._log(f"  Result clipped to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)