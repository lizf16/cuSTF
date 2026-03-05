# spatiotemporal_fusion/models/starfm.py
import warnings
import numpy as np
from .base_model import BaseModel
from ..core import starfm_cuda as core # Import the specific core
from ..preprocessing import scaling, padding
from ..utils.timer import Timer
# Import necessary config values if not passed explicitly
# from .. import config


class STARFM(BaseModel):
    """
    STARFM Spatiotemporal Fusion Model (CUDA Accelerated).

    Args:
        window_size (int): Size of the search window (must be odd).
        num_similar (int): Number of similar pixels (k) - Note: Original STARFM doesn't use k,
                           but implementations might. This param might be unused by core STARFM kernel.
        uncertainty_fine (float): Uncertainty parameter for fine image.
        uncertainty_coarse (float): Uncertainty parameter for coarse image.
        num_classes (int): Number of classes for similarity threshold calculation.
        verbose (bool): Whether to print progress messages.
    """
    def __init__(self,
                 window_size=51,
                 num_similar=20, # May be unused by STARFM core
                 uncertainty_fine=0.03,
                 uncertainty_coarse=0.03,
                 num_classes=5,
                 verbose=True):
        super().__init__(algorithm_name="STARFM", verbose=verbose)
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd.")
        self.window_size = window_size
        self.mid_idx = window_size // 2
        self.num_similar = num_similar # Store k, even if unused by kernel
        self.uncertainty_fine = uncertainty_fine
        self.uncertainty_coarse = uncertainty_coarse
        self.num_classes = num_classes
        self.channel_names = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"] # Example

        # Calculate derived uncertainties
        self.spec_uncertainty = np.float32(np.sqrt(uncertainty_fine**2 + uncertainty_coarse**2))
        self.temp_uncertainty = np.float32(np.sqrt(2 * uncertainty_coarse**2))

        # Precompute spatial distance weights (CPU)
        self._log("Precomputing spatial distance weights...", indent=1)
        y, x = np.mgrid[0:self.window_size, 0:self.window_size]
        center_dist = np.sqrt((x - self.mid_idx)**2 + (y - self.mid_idx)**2)
        # Add 1 as per original formula, ensure weight >= 1
        self.spat_dist_weights = np.ascontiguousarray(
            (center_dist / (self.mid_idx + 1e-9)) + 1.0, dtype=np.float32
        )
        self._log("  Done.", indent=2)


    def _preprocess_specific(self):
        """Prepare STARFM specific inputs: Ma matrix and similarity threshold."""
        self._log("Applying STARFM specific preprocessing...", indent=1)
        F_t0 = self.preprocessed_data.get('F_t0')
        C_t0 = self.preprocessed_data.get('C_t0')
        C_t1 = self.preprocessed_data.get('C_t1')

        if F_t0 is None or C_t0 is None or C_t1 is None:
            raise ValueError("Missing required inputs for STARFM: F_t0, C_t0, C_t1")

        # Ensure data is (C, H, W)
        if F_t0.shape[-1] == len(self.channel_names): F_t0 = np.transpose(F_t0, (2, 0, 1))
        if C_t0.shape[-1] == len(self.channel_names): C_t0 = np.transpose(C_t0, (2, 0, 1))
        if C_t1.shape[-1] == len(self.channel_names): C_t1 = np.transpose(C_t1, (2, 0, 1))

        C, H, W = F_t0.shape
        self.original_shape = (H, W)
        self.num_channels = C

        # --- Calculate Similarity Threshold ---
        with Timer("Similarity Threshold Calculation", indent=2, verbose=self.verbose):
            # Use nanstd to ignore potential nodata values if they exist before masking
            # Assuming IMG_NODATA is not present after scaling to [0,1], otherwise handle it
            st_dev = np.std(F_t0, axis=(1, 2), keepdims=False) # Axis (1, 2) for (C, H, W)
            self.sim_threshold = ((st_dev * 2) / self.num_classes).astype(np.float32)
            self._log(f"  Calculated Similarity Thresholds: {self.sim_threshold}", indent=3)

        # --- Padding ---
        with Timer("Padding for Ma Matrix", indent=2, verbose=self.verbose):
            # Pad fine and coarse images for the STARFM window
            F_t0_pad = padding.pad_image(F_t0, self.mid_idx, mode='reflect')
            C_t0_pad = padding.pad_image(C_t0, self.mid_idx, mode='reflect')
            C_t1_pad = padding.pad_image(C_t1, self.mid_idx, mode='reflect')

        # --- Calculate Distances ---
        with Timer("Distance Calculations for Ma", indent=2, verbose=self.verbose):
            spec_diff = F_t0_pad - C_t0_pad
            spec_dist = np.abs(spec_diff) + 1.0 # Add 1 to prevent division by zero
            temp_diff = C_t1_pad - C_t0_pad
            temp_dist = np.abs(temp_diff) + 1.0 # Add 1

        # --- Combine Ma Matrix ---
        with Timer("Combine Ma Matrix", indent=2, verbose=self.verbose):
            # Shape (C, 4, H_pad, W_pad)
            self.Ma = np.ascontiguousarray(np.stack(
                [F_t0_pad, spec_dist, temp_dist, temp_diff], axis=1
            ), dtype=np.float32)
            self._log(f"  Prepared Matrix Ma shape: {self.Ma.shape}", indent=3)

    def _run_gpu_core(self):
        """Run the STARFM CUDA core function."""
        self._log("Running STARFM CUDA Core...", indent=1)
        if not hasattr(self, 'Ma') or not hasattr(self, 'sim_threshold'):
             raise RuntimeError("Preprocessing step did not run or failed.")

        # Assuming starfm_cuda.py has a function like this:
        # result_gpu = core.starfm_predict_cuda(self.Ma, self.sim_threshold, self.spat_dist_weights, ...)
        # Need to adapt the call to the actual function signature in starfm_cuda.py
        # For example, using the revised shared memory version:
        self.result = core.starfm_prediction_cuda_optimized_revised(
             self.Ma,
             self.sim_threshold,
             self.spat_dist_weights,
             self.original_shape,
             self.num_channels,
             self.spec_uncertainty, # Pass derived uncertainties
             self.temp_uncertainty
        )
        # Ensure result is (C, H, W)
        if self.result.shape != (self.num_channels, self.original_shape[0], self.original_shape[1]):
             # Handle potential dimension mismatch if kernel returns different shape
             warnings.warn("Potential shape mismatch from STARFM kernel.")
             # Attempt to reshape or transpose if necessary and possible
             # self.result = self.result.reshape((self.num_channels, self.original_shape[0], self.original_shape[1]))


    def predict(self, F_t0_path, C_t0_path, C_t1_path, output_path,
                mask_t0_path=None, mask_t1_path=None, target_path=None, # Optional paths
                loader_type='numpy', save_type='numpy', validate=True):
        """
        Performs STARFM prediction.

        Args:
            F_t0_path (str): Path to Fine resolution image at time 0.
            C_t0_path (str): Path to Coarse resolution image at time 0.
            C_t1_path (str): Path to Coarse resolution image at time 1 (prediction time).
            output_path (str): Path to save the prediction result (Fine @ t1).
            mask_t0_path (str, optional): Path to mask for time 0.
            mask_t1_path (str, optional): Path to mask for time 1.
            target_path (str, optional): Path to Fine resolution truth image at time 1 for validation.
            loader_type (str): 'numpy' or 'gdal'.
            save_type (str): 'numpy' or 'gdal'.
            validate (bool): Whether to perform validation if target_path is provided.
        """
        self._log(f"Starting {self.algorithm_name} prediction...")
        overall_timer = Timer(f"{self.algorithm_name} Process", verbose=self.verbose)
        with overall_timer:
            # 1. Load Data
            paths = {'F_t0': F_t0_path, 'C_t0': C_t0_path, 'C_t1': C_t1_path}
            if mask_t0_path and mask_t1_path:
                # Combine masks later if both provided
                mask_paths = {'mask_t0': mask_t0_path, 'mask_t1': mask_t1_path}
                paths.update(mask_paths)
            elif mask_t0_path: # Use only t0 mask if t1 not given
                 paths['mask'] = mask_t0_path
            elif mask_t1_path: # Use only t1 mask if t0 not given
                 paths['mask'] = mask_t1_path

            if target_path: paths['target'] = target_path
            self._load_data(paths, loader_type)

            # Combine masks if both t0 and t1 masks were loaded
            if 'mask_t0' in self.input_data and 'mask_t1' in self.input_data:
                 mask0 = self.input_data['mask_t0']
                 mask1 = self.input_data['mask_t1']
                 if mask0.ndim == 3: mask0 = np.all(mask0, axis=0)
                 if mask1.ndim == 3: mask1 = np.all(mask1, axis=0)
                 self.input_data['mask'] = np.logical_and(mask0, mask1)
                 del self.input_data['mask_t0'] # Remove individual masks
                 del self.input_data['mask_t1']


            # 2. Preprocess
            self._preprocess_common() # Scaling
            self._preprocess_specific() # Padding, Ma matrix, threshold

            # 3. Run GPU Core
            self._run_gpu_core()

            # 4. Postprocess (Clipping is usually sufficient)
            self._postprocess()

            # 5. Save Result
            self._save_prediction(output_path, save_type)

            # 6. Validate (Optional)
            if validate and target_path:
                self._validate(target_key='target', mask_key='mask')

        self._log(f"{self.algorithm_name} prediction finished.")
        return self.result