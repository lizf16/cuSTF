# spatiotemporal_fusion/models/fitfc.py
import numpy as np
import os
from .base_model import BaseModel
from ..core import fitfc_cuda as core
from ..preprocessing import scaling, padding, resampling
from ..utils.timer import Timer
from .. import config as cfg

class FitFC(BaseModel):
    """Fit-FC Spatiotemporal Fusion Model (CUDA Accelerated)."""
    def __init__(self,
                 RM_win_size=cfg.FITFC_RM_WIN_SIZE,
                 similar_win_size=cfg.FITFC_SIMILAR_WIN_SIZE,
                 similar_num=cfg.FITFC_SIMILAR_NUM,
                 verbose=True):
        super().__init__(algorithm_name=cfg.ALGORITHM_NAME_FITFC, verbose=verbose)
        if RM_win_size % 2 == 0 or similar_win_size % 2 == 0:
            raise ValueError("Window sizes must be odd.")
        self.RM_win_size = RM_win_size
        self.similar_win_size = similar_win_size
        self.similar_num = similar_num
        self.channel_names = cfg.CHANNELS_NAME

    def _preprocess_specific(self):
        self._log("Applying Fit-FC specific preprocessing...", indent=1)
        # Data scaled [0, 1], CHW format
        self.F_tb = self.preprocessed_data.get('F_tb') # Fine Base (t1)
        self.C_tb = self.preprocessed_data.get('C_tb') # Coarse Base (t1)
        self.C_tp = self.preprocessed_data.get('C_tp') # Coarse Pred (t2)
        self.mask = self.preprocessed_data.get('mask') # Combined mask (H, W)

        if self.F_tb is None or self.C_tb is None or self.C_tp is None or self.mask is None:
            raise ValueError("Missing required inputs/mask for Fit-FC.")

        # Determine scale factor (needs careful handling if not predefined)
        # Assuming scale factor is known or passed somehow, or calculated
        fine_h, fine_w = self.F_tb.shape[1:]
        coarse_h, coarse_w = self.C_tb.shape[1:]
        # Basic check, might need refinement
        if fine_h % coarse_h != 0 or fine_w % coarse_w != 0 or fine_h // coarse_h != fine_w // coarse_w:
             # Try to infer from common factors if possible, otherwise error
             # Example: Use predefined factors based on dataset name (done in runner)
             # For now, assume scale_factor is passed or calculated in runner
             pass
        self.scale_factor = fine_h // coarse_h # Assuming integer scale factor

        self._log(f"  Inferred/Used Scale Factor: {self.scale_factor}", indent=2)

        # Downscale C_tb and C_tp using CPU (as in original)
        # Transpose to HWC for downscaling
        C_tb_hwc = np.transpose(self.C_tb, (1, 2, 0))
        C_tp_hwc = np.transpose(self.C_tp, (1, 2, 0))
        with Timer("Downscaling Coarse Images (CPU)", indent=2, verbose=self.verbose):
            self.C_tb_coarse_hwc = resampling.downscale_local_mean(C_tb_hwc, self.scale_factor).astype(cfg.T_FLOAT)
            self.C_tp_coarse_hwc = resampling.downscale_local_mean(C_tp_hwc, self.scale_factor).astype(cfg.T_FLOAT)

        # Transpose F_tb to HWC for core function
        self.F_tb_hwc = np.transpose(self.F_tb, (1, 2, 0)).astype(cfg.T_FLOAT)

        self.fine_shape = (fine_h, fine_w)
        self.num_channels = self.F_tb.shape[0]

    def _run_gpu_core(self):
        self._log("Running Fit-FC CUDA Core...", indent=1)
        # Pass HWC arrays to the core function
        result_hwc = core.fit_fc_optimized_cuda(
            self.F_tb_hwc,
            self.C_tb_coarse_hwc,
            self.C_tp_coarse_hwc,
            self.scale_factor,
            self.similar_win_size, # Pass parameters needed by core
            self.similar_num
        )
        # Transpose result back to CHW
        self.result = np.transpose(result_hwc, (2, 0, 1))

    def predict(self, F_tb_path, C_tb_path, C_tp_path, output_path,
                mask_ref_path=None, mask_target_path=None, target_path=None,
                loader_type='numpy', save_type='numpy', validate=True):
        """Performs Fit-FC prediction."""
        self._log(f"Starting {self.algorithm_name} prediction...")
        overall_timer = Timer(f"{self.algorithm_name} Process", verbose=self.verbose)
        with overall_timer:
            # 1. Load Data (Map Fit-FC names to generic keys)
            paths = {'F_tb': F_tb_path, 'C_tb': C_tb_path, 'C_tp': C_tp_path}
            mask_paths = {}
            if mask_ref_path: mask_paths['mask_ref'] = mask_ref_path
            if mask_target_path: mask_paths['mask_target'] = mask_target_path
            paths.update(mask_paths)
            if target_path: paths['target'] = target_path
            self._load_data(paths, loader_type)

            # Combine masks
            mask_ref = self.input_data.get('mask_ref')
            mask_target = self.input_data.get('mask_target')
            if mask_ref is not None and mask_target is not None:
                 if mask_ref.ndim == 3: mask_ref = np.all(mask_ref, axis=0)
                 if mask_target.ndim == 3: mask_target = np.all(mask_target, axis=0)
                 self.input_data['mask'] = np.logical_and(mask_ref, mask_target)
            elif mask_ref is not None: self.input_data['mask'] = mask_ref if mask_ref.ndim==2 else np.all(mask_ref, axis=0)
            elif mask_target is not None: self.input_data['mask'] = mask_target if mask_target.ndim==2 else np.all(mask_target, axis=0)
            else: # No masks provided
                 any_input = self.input_data['F_tb']
                 self.input_data['mask'] = np.ones(any_input.shape[1:], dtype=bool)
            self.input_data.pop('mask_ref', None); self.input_data.pop('mask_target', None)

            # 2. Preprocess
            self._preprocess_common()
            self._preprocess_specific()

            # 3. Run GPU Core
            self._run_gpu_core()

            # 4. Postprocess
            self._postprocess()

            # 5. Save Result
            output_dir = os.path.join(cfg.BASE_PATH, cfg.get_predictions_dir(self.algorithm_name), os.path.basename(os.path.dirname(F_tb_path)))
            final_output_path = os.path.join(output_dir, os.path.basename(output_path))
            self._save_prediction(final_output_path, save_type)

            # 6. Validate
            if validate and target_path:
                self._validate(target_key='target', mask_key='mask')

        self._log(f"{self.algorithm_name} prediction finished.")
        return self.result