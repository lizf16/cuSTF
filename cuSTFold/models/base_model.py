# spatiotemporal_fusion/models/base_model.py
from abc import ABC, abstractmethod
import numpy as np
import warnings
# Use relative imports
from ..utils.timer import Timer
from ..dataio import loader
from ..preprocessing import scaling
from .. import config_global as cfg

class BaseModelImplementation(ABC):
    """
    Abstract Base Class for specific algorithm implementations.
    算法具体实现的抽象基类。
    """
    def __init__(self, params, verbose=True):
        self.params = params
        self.verbose = verbose
        self._raw_input_data = {}
        self._raw_profiles = {}
        self.input_data = {}
        self.preprocessed_data = {}
        self.result = None
        self.original_shapes = {}
        self.input_hook = None
        self.output_hook = None
        self.num_channels = None
        self.original_shape = None

    def _log(self, message, indent=0):
        if self.verbose:
            print('\t' * indent + message)

    def _load_raw_data(self, paths_dict, loader_type):
        with Timer(f"Data Loading ({loader_type})", indent=1, verbose=self.verbose):
            try:
                loaded = loader.load_fusion_inputs(paths_dict, loader_type)
                self._raw_input_data = {k: v for k, v in loaded.items() if k != 'profiles'}
                self._raw_profiles = loaded.get('profiles', {})
                self._log("Raw input data loaded successfully.", indent=2)
                for key, data in self._raw_input_data.items():
                    if data is not None:
                        self._log(f"  - {key}: shape={data.shape}, dtype={data.dtype}", indent=2)
                        self.original_shapes[key] = data.shape
            except Exception as e:
                self._log(f"ERROR during data loading: {e}", indent=2); raise

    def _apply_common_preprocessing(self):
        """Applies input hook, scaling, and mask generation/combination."""
        """应用输入钩子、缩放和掩膜生成/组合。"""
        self._log("Applying common preprocessing...", indent=1)
        processed_data = {}
        masks_found = {}

        for key, data in self._raw_input_data.items():
            if data is None:
                processed_data[key] = None
                continue

            current_data = data.astype(np.float32) # Ensure float32

            # Apply input hook (before scaling, except for masks)
            if self.input_hook is not None and 'mask' not in key.lower():
                try:
                    self._log(f"  Applying input hook to {key}...", indent=2)
                    current_data = self.input_hook(current_data)
                    if not isinstance(current_data, np.ndarray): raise TypeError("Input hook must return NumPy array.")
                    current_data = current_data.astype(np.float32)
                except Exception as e: raise ValueError(f"Input hook failed for key '{key}'.") from e

            # Apply scaling (except for masks)
            if 'mask' not in key.lower():
                min_val, max_val = np.min(current_data), np.max(current_data)
                needs_scaling = (min_val < -0.1 or max_val > 1.1) or (self.input_hook is None)
                if needs_scaling:
                    self._log(f"  Scaling {key} to [0, 1]...", indent=2)
                    current_data = scaling.scale_to_01(current_data, add=cfg.SCALE_FACTOR_ADD, mul=cfg.SCALE_FACTOR_MUL)

            # Store processed data or collect masks
            if 'mask' in key.lower():
                if current_data.ndim == 3:
                    if current_data.shape[0] > 1: current_data = np.all(current_data, axis=0)
                    else: current_data = current_data[0]
                masks_found[key] = current_data.astype(bool) # Ensure boolean HW mask
                self._log(f"  Processed mask '{key}' (shape: {masks_found[key].shape}).", indent=2)
            else:
                processed_data[key] = current_data.astype(cfg.T_FLOAT)

        # --- Generate/Combine Mask ---
        if masks_found:
            self._log(f"  Combining {len(masks_found)} loaded masks...", indent=2)
            first_mask_shape = next(iter(masks_found.values())).shape
            for mkey, mdata in masks_found.items():
                if mdata.shape != first_mask_shape:
                    raise ValueError(f"Mask shape mismatch: {mkey} has shape {mdata.shape}, expected {first_mask_shape}")
            # Combine using logical AND (pixel is valid only if valid in ALL provided masks)
            combined_mask = np.logical_and.reduce(list(masks_found.values()))
            processed_data['mask'] = combined_mask
            # *** ADDED: Calculate and log mask mean ***
            mask_mean = np.mean(combined_mask) * 100.0
            self._log(f"  Generated combined mask (shape: {combined_mask.shape}, valid pixels: {mask_mean:.2f}%).", indent=2)
            # *** END ADDED ***
        else:
            self._log("  No masks provided, creating a fully valid mask.", indent=2)
            ref_shape = None; ref_key = None
            for key, data in processed_data.items():
                if data is not None and data.ndim == 3: ref_shape = data.shape[1:]; ref_key = key; break
            if ref_shape:
                processed_data['mask'] = np.ones(ref_shape, dtype=bool)
                # *** ADDED: Log mask mean for generated mask ***
                self._log(f"  Created valid mask (shape: {ref_shape}, valid pixels: 100.00%) based on '{ref_key}'.", indent=2)
                # *** END ADDED ***
            else:
                raise ValueError("Cannot create default mask: No valid 3D input data found to determine shape.")

        # Assign preprocessed data to instance attribute
        self.input_data = processed_data

    # ... (prepare_inputs, preprocess, run, _apply_postprocessing_hooks, postprocess, get_result, get_profile_for_output remain the same) ...
    def prepare_inputs(self, paths_dict, loader_type):
        self._load_raw_data(paths_dict, loader_type)
        self._apply_common_preprocessing()
        self.preprocess()

    @abstractmethod
    def preprocess(self): pass

    @abstractmethod
    def run(self): pass

    def _apply_postprocessing_hooks(self):
        if self.result is not None:
            if getattr(self, 'clip_output', False):
                clip_min = getattr(self, 'clip_min_val', cfg.INTERNAL_MIN_VAL)
                clip_max = getattr(self, 'clip_max_val', cfg.INTERNAL_MAX_VAL)
                self._log(f"  Clipping result to [{clip_min}, {clip_max}].", indent=2)
                self.result = np.clip(self.result.astype(np.float32), clip_min, clip_max)
            if self.output_hook is not None:
                try:
                    self._log("  Applying output hook...", indent=2)
                    hooked_result = self.output_hook(self.result)
                    if not isinstance(hooked_result, np.ndarray): raise TypeError("Output hook must return NumPy array.")
                    self.result = hooked_result
                except Exception as e: warnings.warn(f"Output hook failed: {e}")

    @abstractmethod
    def postprocess(self): pass

    def get_result(self):
        return self.result

    def get_profile_for_output(self):
        fine_keys = ['target', 'F_t0', 'F_t1', 'F_t2', 'F_tb', 'F_tp_initial']
        for key in fine_keys:
            if key in self._raw_profiles and self._raw_profiles[key] is not None:
                profile = self._raw_profiles[key].copy()
                if self.result is not None: profile['count'] = self.result.shape[0]; profile['dtype'] = np.dtype(self.result.dtype).name
                return profile
        for key in self._raw_profiles:
            if self._raw_profiles[key] is not None:
                warnings.warn(f"Using potentially coarse profile from '{key}' for output.")
                profile = self._raw_profiles[key].copy()
                if self.result is not None: profile['count'] = self.result.shape[0]; profile['dtype'] = np.dtype(self.result.dtype).name
                return profile
        if self.result is not None:
            return {'driver': 'GTiff', 'height': self.result.shape[1], 'width': self.result.shape[2], 'count': self.result.shape[0], 'dtype': np.dtype(self.result.dtype).name, 'crs': None, 'transform': None, 'nodata': None}
        return None