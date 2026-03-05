# cuSTFold/algorithms/starfm/starfm_cpu.py
# Description: Conceptual CPU implementation of STARFM.
# 说明: STARFM 的概念性 CPU 实现。

import numpy as np
import math
from tqdm import tqdm # For progress bar
# Use relative imports within the package
from ...models.base_model import BaseModelImplementation
from ...preprocessing import scaling, padding, similarity
from ...utils.timer import Timer
from ... import config_global as cfg

class STARFM_CPU(BaseModelImplementation):
    """Conceptual CPU implementation of STARFM for comparison/fallback."""
    """STARFM 的概念性 CPU 实现，用于比较/备用。"""
    def __init__(self, params, verbose=True):
        super().__init__(params, verbose)
        self.window_size = params.get('window_size', cfg.STARFM_WINDOW_SIZE)
        self.uncertainty_fine = params.get('uncertainty_fine', cfg.STARFM_UNCERTAINTY_FINE_RES)
        self.uncertainty_coarse = params.get('uncertainty_coarse', cfg.STARFM_UNCERTAINTY_COARSE_RES)
        self.num_classes = params.get('num_classes', cfg.STARFM_NUM_CLASSES)
        if self.window_size % 2 == 0: raise ValueError("window_size must be odd.")
        self.mid_idx = self.window_size // 2
        self.spec_uncertainty = np.float32(np.sqrt(self.uncertainty_fine**2 + self.uncertainty_coarse**2))
        self.temp_uncertainty = np.float32(np.sqrt(2 * self.uncertainty_coarse**2))
        self._log("Precomputing spatial distance weights (CPU)...", indent=1)
        self.spat_dist_weights = similarity.spatial_distance_weights(self.window_size)
        self._log("  Done.", indent=2)

    def preprocess(self):
        """Prepare inputs for CPU STARFM."""
        self._log("Applying STARFM CPU preprocessing...", indent=1)
        # Data is already loaded and scaled [0, 1] in self.input_data
        F_t0 = self.input_data.get('F_t0')
        C_t0 = self.input_data.get('C_t0')
        C_t1 = self.input_data.get('C_t1')
        mask = self.input_data.get('mask')
        if F_t0 is None or C_t0 is None or C_t1 is None or mask is None:
            raise ValueError("Missing required inputs/mask for STARFM.")

        C, H, W = F_t0.shape
        self.original_shape = (H, W)
        self.num_channels = C

        with Timer("CPU Similarity Threshold", indent=2, verbose=self.verbose):
            self.sim_threshold = similarity.calculate_similarity_threshold(F_t0, self.num_classes)

        with Timer("CPU Padding", indent=2, verbose=self.verbose):
            self.F_t0_pad = padding.pad_image(F_t0, self.mid_idx, mode='reflect')
            self.C_t0_pad = padding.pad_image(C_t0, self.mid_idx, mode='reflect')
            self.C_t1_pad = padding.pad_image(C_t1, self.mid_idx, mode='reflect')
            self.mask_pad = padding.pad_image(mask, self.mid_idx, mode='constant', constant_values=False) # Pad HW mask

        # Store necessary items in preprocessed_data
        self.preprocessed_data['F_t0_pad'] = self.F_t0_pad
        self.preprocessed_data['C_t0_pad'] = self.C_t0_pad
        self.preprocessed_data['C_t1_pad'] = self.C_t1_pad
        self.preprocessed_data['mask_pad'] = self.mask_pad
        self.preprocessed_data['sim_threshold'] = self.sim_threshold
        self.preprocessed_data['spat_dist_weights'] = self.spat_dist_weights

    def run(self):
        """Execute the core CPU STARFM algorithm."""
        self._log("Running STARFM CPU Core...", indent=1)
        F_t0_pad = self.preprocessed_data['F_t0_pad']
        C_t0_pad = self.preprocessed_data['C_t0_pad']
        C_t1_pad = self.preprocessed_data['C_t1_pad']
        mask_pad = self.preprocessed_data['mask_pad']
        sim_thresh = self.preprocessed_data['sim_threshold']
        spat_dist = self.preprocessed_data['spat_dist_weights']
        C, H, W = self.num_channels, self.original_shape[0], self.original_shape[1]
        nodata_val = cfg.IMG_NODATA

        # Pre-calculate differences
        temp_diff_pad = C_t1_pad - C_t0_pad
        spec_dist_pad = np.abs(F_t0_pad - C_t0_pad) + 1.0
        temp_dist_pad = np.abs(temp_diff_pad) + 1.0

        # Output array
        prediction = np.full((C, H, W), cfg.INTERNAL_MIN_VAL, dtype=cfg.T_FLOAT)

        # Main loop (slow!)
        for c in tqdm(range(C), desc="STARFM CPU Channels", disable=not self.verbose):
            sim_c = sim_thresh[c]
            for r in range(H):
                for c_idx in range(W): # Use c_idx to avoid conflict with channel index c
                    center_r_pad = r + self.mid_idx
                    center_c_pad = c_idx + self.mid_idx

                    # Skip if center pixel is masked
                    if not mask_pad[center_r_pad, center_c_pad]:
                        continue

                    center_fine_t0 = F_t0_pad[c, center_r_pad, center_c_pad]
                    center_spec_dist = spec_dist_pad[c, center_r_pad, center_c_pad]
                    center_temp_dist = temp_dist_pad[c, center_r_pad, center_c_pad]
                    center_temp_diff = temp_diff_pad[c, center_r_pad, center_c_pad]

                    # Check for nodata at center (using fine value)
                    if center_fine_t0 == nodata_val:
                        continue # Output remains 0

                    max_spec_dist = center_spec_dist + self.spec_uncertainty
                    max_temp_dist = center_temp_dist + self.temp_uncertainty

                    sum_weights = 0.0
                    weighted_pred = 0.0
                    num_similar = 0

                    # Sliding window
                    for i in range(self.window_size):
                        for j in range(self.window_size):
                            nrp = r + i # Neighbor row in padded space
                            ncp = c_idx + j # Neighbor col in padded space

                            # Check if neighbor is valid
                            if not mask_pad[nrp, ncp]:
                                continue

                            neighbor_fine_t0 = F_t0_pad[c, nrp, ncp]
                            if neighbor_fine_t0 == nodata_val:
                                continue

                            neighbor_spec_dist = spec_dist_pad[c, nrp, ncp]
                            neighbor_temp_dist = temp_dist_pad[c, nrp, ncp]
                            neighbor_temp_diff = temp_diff_pad[c, nrp, ncp]

                            # Check similarity
                            is_similar_spectral = (abs(neighbor_fine_t0 - center_fine_t0) <= sim_c)
                            is_similar_dist = (neighbor_spec_dist < max_spec_dist) and \
                                              (neighbor_temp_dist < max_temp_dist)

                            if not (is_similar_spectral and is_similar_dist):
                                continue

                            num_similar += 1
                            spat_w = spat_dist[i, j]
                            denom = neighbor_spec_dist * neighbor_temp_dist * spat_w
                            if denom < 1e-9: continue

                            weight = 1.0 / denom
                            sum_weights += weight
                            neighbor_pred = neighbor_fine_t0 + neighbor_temp_diff
                            weighted_pred += neighbor_pred * weight

                    # Calculate final prediction for pixel (r, c_idx)
                    if sum_weights > 1e-9:
                        prediction[c, r, c_idx] = weighted_pred / sum_weights
                    # else: prediction remains 0 (default)

        self.result = prediction

    def postprocess(self):
        """Postprocessing for STARFM CPU (Clipping)."""
        self._log("Applying STARFM CPU postprocessing (Clipping)...", indent=1)
        if self.result is not None:
            self.result = np.clip(self.result, cfg.INTERNAL_MIN_VAL, cfg.INTERNAL_MAX_VAL)
            self._log(f"  Result clipped to [{cfg.INTERNAL_MIN_VAL}, {cfg.INTERNAL_MAX_VAL}].", indent=2)