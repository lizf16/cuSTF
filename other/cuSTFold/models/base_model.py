# spatiotemporal_fusion/models/base_model.py
import os
import warnings
from abc import ABC, abstractmethod
import numpy as np
from ..dataio import loader, saver
from ..preprocessing import scaling, resampling, padding
from ..validation import metrics
from ..utils.timer import Timer

class BaseModel(ABC):
    """Abstract Base Class for Spatiotemporal Fusion Models."""

    def __init__(self, algorithm_name="BaseModel", verbose=True):
        self.algorithm_name = algorithm_name
        self.verbose = verbose
        self.input_data = {}
        self.preprocessed_data = {}
        self.result = None
        self.profiles = {} # Store GDAL profiles if used

        # --- Add clipping attributes ---
        self.clip_output = False
        self.clip_min_val = 0.0
        self.clip_max_val = 1.0
        # --- Add hook attributes ---
        self.input_hook = None
        self.output_hook = None

    def _log(self, message, indent=0):
        if self.verbose:
            print(f"{' ' * indent}{self.algorithm_name}: {message}")
            # print(f"{'\t' * indent}{message}")

    def _load_data(self, paths_dict, loader_type='numpy'):
        """Loads input data using the specified loader."""
        with Timer(f"Data Loading ({loader_type})", indent=1, verbose=self.verbose):
            try:
                loaded = loader.load_fusion_inputs(paths_dict, loader_type)
                self.input_data = {k: v for k, v in loaded.items() if k != 'profiles'}
                self.profiles = loaded.get('profiles', {})
                self._log("Input data loaded successfully.", indent=2)
                for key, data in self.input_data.items():
                    if data is not None:
                        self._log(f"  - {key}: shape={data.shape}, dtype={data.dtype}", indent=2)
            except FileNotFoundError as e:
                self._log(f"ERROR: {e}", indent=2)
                raise
            except Exception as e:
                self._log(f"ERROR during data loading: {e}", indent=2)
                raise

    def _preprocess_common(self, scale_add=1.0, scale_mul=0.5):
        """Common preprocessing: scaling and input hook."""
        self._log("Applying common preprocessing...", indent=1)
        self.preprocessed_data = {}
        for key, data in self.input_data.items():
            if data is not None:
                processed_data = data.astype(np.float32) # Ensure float32 early
                # Apply input hook FIRST if provided
                if self.input_hook is not None and key != 'mask':
                    try:
                        self._log(f"  Applying input hook to {key}...", indent=2)
                        processed_data = self.input_hook(processed_data)
                        if not isinstance(processed_data, np.ndarray):
                             raise TypeError("Input hook must return a NumPy array.")
                        processed_data = processed_data.astype(np.float32) # Ensure type after hook
                        self._log(f"    New shape: {processed_data.shape}, dtype: {processed_data.dtype}", indent=2)
                    except Exception as e:
                        self._log(f"ERROR applying input hook to {key}: {e}", indent=2)
                        raise ValueError(f"Input hook failed for key '{key}'.") from e

                # Apply scaling AFTER hook (unless hook handles scaling)
                if key != 'mask':
                    # Check range *after* hook
                    min_val, max_val = np.min(processed_data), np.max(processed_data)
                    # Heuristic: scale if outside [-0.1, 1.1] OR if hook wasn't applied (original check)
                    needs_scaling = (min_val < -0.1 or max_val > 1.1) or (self.input_hook is None)
                    if needs_scaling:
                        self._log(f"  Scaling {key} to [0, 1]...", indent=2)
                        processed_data = scaling.scale_to_01(processed_data, add=scale_add, mul=scale_mul)
                    else:
                         self._log(f"  Skipping scaling for {key} (already in approx [0,1] range or handled by hook).", indent=2)

                self.preprocessed_data[key] = processed_data.astype(np.float32 if key != 'mask' else bool)
            else:
                 self.preprocessed_data[key] = None

    @abstractmethod
    def _preprocess_specific(self):
        """Algorithm-specific preprocessing (e.g., downscaling, transposing)."""
        pass

    @abstractmethod
    def _run_gpu_core(self):
        """Executes the core CUDA computation."""
        pass

    def _postprocess(self):
        """Postprocessing: Clipping and Output Hook."""
        self._log("Applying postprocessing...", indent=1)
        if self.result is not None:
            # 1. Apply Clipping if enabled
            if self.clip_output:
                self._log(f"  Clipping result to [{self.clip_min_val}, {self.clip_max_val}].", indent=2)
                # Ensure result is float before clipping if needed
                self.result = self.result.astype(np.float32)
                self.result = np.clip(self.result, self.clip_min_val, self.clip_max_val)

            # 2. Apply Output Hook if provided
            if self.output_hook is not None:
                try:
                    self._log("  Applying output hook...", indent=2)
                    hooked_result = self.output_hook(self.result)
                    if not isinstance(hooked_result, np.ndarray):
                        raise TypeError("Output hook must return a NumPy array.")
                    self.result = hooked_result # Assume hook returns desired final type
                    self._log(f"    Hooked result shape: {self.result.shape}, dtype: {self.result.dtype}", indent=2)
                except Exception as e:
                    self._log(f"ERROR applying output hook: {e}", indent=2)
                    # Decide whether to raise or just warn
                    warnings.warn(f"Output hook failed: {e}")

    def _save_prediction(self, output_path, save_type='numpy'):
        """Saves the prediction result."""
        if self.result is None:
            self._log("ERROR: No prediction result found to save.", indent=1)
            return

        # Determine profile for saving if GDAL
        output_profile = None
        if save_type.lower() == 'gdal':
            # Try to get profile from a fine-resolution input (e.g., target or F_t0)
            fine_keys = ['target', 'F_t0', 'F_t1', 'F_t2', 'F_tb', 'F_tp_initial'] # Add more as needed
            for key in fine_keys:
                if key in self.profiles and self.profiles[key] is not None:
                    output_profile = self.profiles[key].copy()
                    # Update count and dtype based on result
                    output_profile['count'] = self.result.shape[0] # C
                    # Map numpy dtype back to GDAL name string if needed by saver
                    # output_profile['dtype'] = np.dtype(self.result.dtype).name
                    break
            if output_profile is None:
                 warnings.warn("Could not find suitable GDAL profile from inputs. Saving without georeferencing.")
                 # Create a minimal profile
                 output_profile = {'driver': 'GTiff', 'height': self.result.shape[1], 'width': self.result.shape[2], 'count': self.result.shape[0], 'dtype': np.dtype(self.result.dtype).name, 'crs': None, 'transform': None, 'nodata': None}


        with Timer(f"Saving Prediction ({save_type})", indent=1, verbose=self.verbose):
            try:
                saver.save_prediction(output_path, self.result, save_type, output_profile)
            except Exception as e:
                self._log(f"ERROR during saving: {e}", indent=2)
                raise

    def _validate(self, target_key='target', mask_key='mask'):
        """Performs validation against the target data."""
        if self.result is None:
            self._log("Skipping validation: No prediction result.", indent=1)
            return None
        if self.preprocessed_data.get(target_key) is None:
            self._log("Skipping validation: No target data provided/loaded.", indent=1)
            return None
        if self.preprocessed_data.get(mask_key) is None:
            self._log("Skipping validation: No mask data provided/loaded.", indent=1)
            return None

        target = self.preprocessed_data[target_key]
        mask = self.preprocessed_data[mask_key]
        prediction = self.result

        # Ensure mask is 2D (H, W)
        if mask.ndim == 3:
            self._log("Mask has 3 dimensions, taking intersection (np.all) across channel axis.", indent=2)
            mask = np.all(mask, axis=0)

        with Timer("Validation Metrics Calculation", indent=1, verbose=self.verbose):
            try:
                metric_results = metrics.calculate_metrics(
                    target, prediction, mask,
                    channel_names=getattr(self, 'channel_names', None), # Use model's channel names if available
                    max_val=1.0 # Assuming data is [0, 1]
                )
                return metric_results
            except Exception as e:
                self._log(f"ERROR during validation: {e}", indent=2)
                return None

    @abstractmethod
    def predict(self, output_path, save_type='numpy', loader_type='numpy', **kwargs):
        """
        Main prediction method to be called by the user.

        Args:
            output_path (str): Path to save the prediction result.
            save_type (str): 'numpy' or 'gdal'.
            loader_type (str): 'numpy' or 'gdal' for loading inputs.
            **kwargs: Algorithm-specific paths or parameters.
                      Expected keys depend on the specific model
                      (e.g., F_t0_path, C_t0_path, target_path, mask_path).
        """
        pass