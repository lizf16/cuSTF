# spatiotemporal_fusion/models/estarfm.py
import numpy as np
import os
from .base_model import BaseModel
# Import core relative to package structure
from ..core import estarfm_cuda as core
from ..preprocessing import scaling, padding
from ..utils.timer import Timer
# Import config relative to package structure
from .. import config as cfg

class ESTARFM(BaseModel):
    """
    ESTARFM Spatiotemporal Fusion Model (CUDA Accelerated).

    Args:
        window_size (int): Size of the search window (must be odd). Default from config.
        num_classes (int): Number of classes for similarity threshold. Default from config.
        min_pixel (int): Minimum number of similar pixels required for main calculation. Default from config.
        verbose (bool): Whether to print progress messages.
    """
    def __init__(self,
                 window_size=cfg.STARFM_WINDOW_SIZE,
                 num_classes=cfg.STARFM_NUM_CLASSES,
                 min_pixel=cfg.ESTARFM_MIN_PIXEL,
                 verbose=True):
        # Use algorithm name from config
        super().__init__(algorithm_name=cfg.ALGORITHM_NAME_ESTARFM, verbose=verbose)
        if window_size % 2 == 0: raise ValueError("window_size must be odd.")
        self.window_size = window_size
        self.mid_idx = window_size // 2
        self.num_classes = num_classes
        self.min_pixel = min_pixel
        self.channel_names = cfg.CHANNELS_NAME

        # Precompute F-table (CPU)
        self._log("Precomputing F-table...", indent=1)
        ftable_path = "F_table_estarfm.npy"
        if os.path.isfile(ftable_path):
            self.F_table = np.load(ftable_path).astype(cfg.T_FLOAT)
            self._log(f"  Loaded F-table from {ftable_path}", indent=2)
        else:
            self.F_table = core.getTable() # Use helper from core
            np.save(ftable_path, self.F_table)
            self._log(f"  Generated and saved F-table to {ftable_path}", indent=2)

    def _preprocess_specific(self):
        """Prepare ESTARFM specific inputs."""
        self._log("Applying ESTARFM specific preprocessing...", indent=1)
        # Data should already be scaled [0, 1] and be (C, H, W)
        self.F_t0 = self.preprocessed_data.get('F_t0')
        self.C_t0 = self.preprocessed_data.get('C_t0')
        self.F_t2 = self.preprocessed_data.get('F_t2')
        self.C_t2 = self.preprocessed_data.get('C_t2')
        self.C_t1 = self.preprocessed_data.get('C_t1')
        self.mask = self.preprocessed_data.get('mask') # Combined mask (H, W)

        if self.F_t0 is None or self.C_t0 is None or \
           self.F_t2 is None or self.C_t2 is None or \
           self.C_t1 is None or self.mask is None:
            raise ValueError("Missing required inputs/mask for ESTARFM.")

        # Store shapes
        self.fine_shape = self.F_t0.shape[1:]
        self.coarse_shape = self.C_t0.shape[1:]
        self.num_channels = self.F_t0.shape[0]
        self._log("  Input shapes verified.", indent=2)

    def _run_gpu_core(self):
        """Run the ESTARFM CUDA core function."""
        self._log("Running ESTARFM CUDA Core...", indent=1)
        # Pass data in CHW format, scaled [0, 1]
        self.result = core.estarfm_optimized_cuda(
             self.F_t0, self.C_t0,
             self.F_t2, self.C_t2,
             self.C_t1,
             self.mask,
             self.F_table
        )
        # Result is (C, H, W), scaled [0, 1]

    def predict(self, F_t0_path, C_t0_path, F_t2_path, C_t2_path, C_t1_path, output_path,
                mask_t0_path=None, mask_t1_path=None, mask_t2_path=None, target_path=None,
                loader_type='numpy', save_type='numpy', validate=True, **kwargs):
        """
        Performs ESTARFM prediction.
        (Docstring same as previous version)
        """
        self._log(f"Starting {self.algorithm_name} prediction...")
        overall_timer = Timer(f"{self.algorithm_name} Process", verbose=self.verbose)
        with overall_timer:
            # 1. Load Data
            paths = {'F_t0': F_t0_path, 'C_t0': C_t0_path,
                     'F_t2': F_t2_path, 'C_t2': C_t2_path,
                     'C_t1': C_t1_path}
            mask_paths = {}
            if mask_t0_path: mask_paths['mask_t0'] = mask_t0_path
            if mask_t1_path: mask_paths['mask_t1'] = mask_t1_path
            if mask_t2_path: mask_paths['mask_t2'] = mask_t2_path
            paths.update(mask_paths)
            if target_path: paths['target'] = target_path
            self._load_data(paths, loader_type)

            # Combine masks
            masks_to_combine = []
            if 'mask_t0' in self.input_data and self.input_data['mask_t0'] is not None: masks_to_combine.append(self.input_data['mask_t0'])
            if 'mask_t1' in self.input_data and self.input_data['mask_t1'] is not None: masks_to_combine.append(self.input_data['mask_t1'])
            if 'mask_t2' in self.input_data and self.input_data['mask_t2'] is not None: masks_to_combine.append(self.input_data['mask_t2'])

            if not masks_to_combine:
                 self._log("Warning: No masks provided. Assuming all pixels are valid.", indent=1)
                 any_input = self.input_data['F_t0']
                 self.input_data['mask'] = np.ones(any_input.shape[1:], dtype=bool)
            else:
                 self._log(f"Combining {len(masks_to_combine)} masks...", indent=1)
                 processed_masks = []
                 for m in masks_to_combine:
                     if m.ndim == 3: m = np.all(m, axis=0)
                     processed_masks.append(m)
                 self.input_data['mask'] = np.logical_and.reduce(processed_masks)
                 # Clean up individual masks from input_data if they exist
                 self.input_data.pop('mask_t0', None); self.input_data.pop('mask_t1', None); self.input_data.pop('mask_t2', None)


            # 2. Preprocess
            self._preprocess_common(scale_add=cfg.SCALE_FACTOR_ADD, scale_mul=cfg.SCALE_FACTOR_MUL)
            self._preprocess_specific()

            # 3. Run GPU Core
            self._run_gpu_core()

            # 4. Postprocess
            self._postprocess() # Default just clips [0, 1]

            # 5. Save Result
            # Determine output directory based on config
            output_dir = os.path.join(cfg.BASE_PATH, cfg.get_predictions_dir(self.algorithm_name), os.path.basename(os.path.dirname(F_t0_path))) # Example: Use dataset name from path
            final_output_path = os.path.join(output_dir, os.path.basename(output_path))
            self._save_prediction(final_output_path, save_type)

            # 6. Validate
            if validate and target_path:
                self._validate(target_key='target', mask_key='mask')

        self._log(f"{self.algorithm_name} prediction finished.")
        return self.result