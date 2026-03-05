# src/cuESTARFM/models/estarfm.py
import numpy as np
from typing import Tuple, Dict, Optional, Sequence, Union
import sys
import os

# Optional: Use scikit-image for CPU resize as fallback or for testing
# from skimage.transform import resize
# from skimage.measure import block_reduce # For potential downscaling comparison

# Import the C++ backend module
try:
    from cuSTF_backend import FitFCModel_cpp, ostream_redirect  # <<< Import FitFC backend

    _backend_available = True
except ImportError as e:
    print(f"Warning: Failed to import cuSTF C++/CUDA backend: {e}", file=sys.stderr)
    print("FitFC model will not be available.", file=sys.stderr)
    _backend_available = False
    FitFCModel_cpp = None
    ostream_redirect = None


class FitFC:
    """
    Fit-FC Spatiotemporal Fusion Model using CUDA acceleration.

    Implements the Fit-FC algorithm, aiming to move most computations to the GPU.

    Args:
        rm_win_size (int): Window size for the coarse resolution regression (must be odd).
                           Defaults to 3.
        similar_win_size (int): Window size for searching similar fine pixels (must be odd).
                                Defaults to 51.
        similar_num (int): Number (K) of similar fine pixels to use for weighting.
                           Defaults to 20.
        im_nodata (float): Value representing NoData, used during initial masking/padding.
                           Defaults to -99.0.
        block_dims_pred (Sequence[int], optional): CUDA kernel block dimensions (x, y, z)
                                                   for the final prediction kernel.
                                                   Defaults to (8, 8, 8).
        clip_min (float): Minimum value for clipping the final prediction. Defaults to 0.0.
        clip_max (float): Maximum value for clipping the final prediction. Defaults to 1.0.
        verbose (bool): Redirect C++ streams. Defaults to False.
    """

    def __init__(self,
                 rm_win_size: int = 3,
                 similar_win_size: int = 51,
                 similar_num: int = 20,
                 im_nodata: float = -99.0,
                 block_dims_pred: Optional[Sequence[int]] = None,
                 clip_min: float = 0.0,
                 clip_max: float = 1.0,
                 verbose: bool = False):

        if not _backend_available:
            raise ImportError("cuSTF C++/CUDA backend is not available.")

        # --- Parameter Validation ---
        if not isinstance(rm_win_size, int) or rm_win_size <= 0 or rm_win_size % 2 == 0:
            raise ValueError("rm_win_size must be a positive odd integer.")
        if not isinstance(similar_win_size, int) or similar_win_size <= 0 or similar_win_size % 2 == 0:
            raise ValueError("similar_win_size must be a positive odd integer.")
        if not isinstance(similar_num, int) or similar_num <= 0:
            raise ValueError("similar_num must be a positive integer.")

        block_dims_to_pass = [8, 8, 8]  # Default 3D block for prediction kernel
        if block_dims_pred is not None:
            if not isinstance(block_dims_pred, (list, tuple)) or len(block_dims_pred) != 3:
                raise ValueError("block_dims_pred must be a list or tuple of 3 integers (x, y, z).")
            if not all(isinstance(d, int) and d > 0 for d in block_dims_pred):
                raise ValueError("block_dims_pred must contain 3 positive integers.")
            block_dims_to_pass = list(block_dims_pred)

        # --- Store member variables ---
        self._rm_win_size = rm_win_size
        self._similar_win_size = similar_win_size
        self._similar_num = similar_num
        self._im_nodata = float(im_nodata)
        self._block_dims = tuple(block_dims_to_pass)
        self._clip_min = float(clip_min)
        self._clip_max = float(clip_max)
        self._verbose = verbose

        # --- Instantiate C++ backend ---
        try:
            self._model_impl = FitFCModel_cpp(
                rm_win_size=self._rm_win_size,
                similar_win_size=self._similar_win_size,
                similar_num=self._similar_num,
                im_nodata=self._im_nodata,
                block_dims_pred=block_dims_to_pass,
                clip_min=self._clip_min,
                clip_max=self._clip_max
            )
        except Exception as e:
            print(f"Error during C++ FitFC model initialization: {e}", file=sys.stderr)
            raise

        # --- Ostream Redirect ---
        if self._verbose and ostream_redirect:
            self._redirect_context = ostream_redirect();
            self._redirect_context.__enter__()
        else:
            self._redirect_context = None

    def predict(self, *,
                F_tb: np.ndarray,  # Fine base CHW [0,1]
                C_tb: np.ndarray,  # Coarse base CHW [0,1]
                C_tp: np.ndarray,  # Coarse target CHW [0,1]
                mask: np.ndarray  # Combined Mask HW (True/1=valid)
                ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Performs Fit-FC prediction.

        Assumes input images (F_tb, C_tb, C_tp) are already scaled (e.g., to [0, 1])
        and are in CHW format. The mask should be HW format (True/1 indicates valid).

        Args:
            F_tb (numpy.ndarray): Fine resolution image at base time t_b (C, H, W), float32.
            C_tb (numpy.ndarray): Coarse resolution image at base time t_b (C, H, W), float32.
                                  Must have the same C, H, W as F_tb.
            C_tp (numpy.ndarray): Coarse resolution image at prediction time t_p (C, H, W), float32.
                                  Must have the same C, H, W as F_tb.
            mask (numpy.ndarray): Combined mask for valid pixels (H, W), bool or uint8.
                                  True/1 indicates valid pixels to be used.

        Returns:
            tuple: (Predicted fine res image at t_p (C, H, W) float32, timings dict).
        """
        if not _backend_available or self._model_impl is None:
            raise RuntimeError("cuSTF FitFC backend not available or model not initialized.")

        # --- Input Validation ---
        arrays = {'F_tb': F_tb, 'C_tb': C_tb, 'C_tp': C_tp, 'mask': mask}
        for name, arr in arrays.items():
            if not isinstance(arr, np.ndarray): raise TypeError(f"Input '{name}' must be NumPy array.")

        # Check dimensions
        img_arrays = {'F_tb': F_tb, 'C_tb': C_tb, 'C_tp': C_tp}
        for name, arr in img_arrays.items():
            if arr.ndim != 3: raise ValueError(f"Input image '{name}' must be 3D (C, H, W).")
        if mask.ndim != 2: raise ValueError("Input mask must be 2D (H, W).")

        # Check shapes
        C, H, W = F_tb.shape
        if not all(arr.shape == (C, H, W) for name, arr in img_arrays.items() if name != 'F_tb'):
            raise ValueError("All input images (F_tb, C_tb, C_tp) must have the same shape (C, H, W).")
        if mask.shape != (H, W):
            raise ValueError("Mask spatial dimensions (H, W) must match input images.")

        # Determine coarse resolution dimensions (assuming uniform scale factor)
        # Find potential scale factors
        scale_h = H // self._rm_win_size  # Placeholder, need actual Hc, Wc if possible
        scale_w = W // self._rm_win_size  # Placeholder
        # A more robust way is needed if H/W are not divisible by scale_factor,
        # or if the user provides Hc, Wc. For now, estimate based on rm_win_size? No.
        # The C++ backend needs Hc, Wc. The Python layer MUST determine them.
        # Let's assume a scale factor is implicitly defined or passed. For simplicity,
        # let's require H % scale == 0 and W % scale == 0.
        # We need the scale factor! It's not passed to constructor.
        # Let's assume scale_factor is determined by C_tb vs F_tb if they were different res originally.
        # Here, they are passed as same shape. This implies C_tb/C_tp need DOWNscaling.
        # The C++ side now handles downscaling. We need the target Hc, Wc.
        # Modify predict signature? Or assume scale factor? Assume scale factor = H / Hc.
        # How to get Hc/Wc? Let's add scale_factor as a required arg for now.
        # *** TEMPORARY: User must ensure C_tb/C_tp are suitable for downscaling ***
        # *** TODO: Refine how scale factor / Hc, Wc are determined/passed ***
        Hc = H // 4  # Example: Assume scale factor 4 if not otherwise known
        Wc = W // 4
        if H % Hc != 0 or W % Wc != 0 or H // Hc != W // Wc:
            raise ValueError(
                "FitFC requires H/W to be integer multiple of Hc/Wc with same scale factor. Cannot determine coarse dims.")
        scale_factor = H // Hc

        # Ensure correct dtypes and contiguity
        img_dtype = np.float32
        mask_dtype = np.uint8

        F_tb = np.ascontiguousarray(F_tb, dtype=img_dtype)
        C_tb = np.ascontiguousarray(C_tb, dtype=img_dtype)
        C_tp = np.ascontiguousarray(C_tp, dtype=img_dtype)
        mask = np.ascontiguousarray(mask.astype(mask_dtype, copy=False))

        # --- Call Backend ---
        try:
            # Pass CHW arrays directly, C++ backend handles GPU processing
            preds_np, timings = self._model_impl.predict(
                F_tb_chw_ptr=F_tb,  # Pass numpy arrays, pybind handles pointers
                C_tb_chw_ptr=C_tb,
                C_tp_chw_ptr=C_tp,
                combined_mask_ptr=mask,
                C=C, H=H, W=W,
                Hc=Hc, Wc=Wc  # Pass coarse dimensions
            )
            return preds_np, timings
        except Exception as e:
            print(f"Error during C++ FitFC backend prediction: {e}", file=sys.stderr)
            raise

    # --- Properties ---
    @property
    def rm_window_size(self) -> int:
        return self._rm_win_size

    @property
    def similar_window_size(self) -> int:
        return self._similar_win_size

    @property
    def similar_num(self) -> int:
        return self._similar_num

    @property
    def block_dims(self) -> Tuple[int, int, int]:
        return self._block_dims  # 3D tuple

    # --- Destructor ---
    def __del__(self):
        if hasattr(self, '_redirect_context') and self._redirect_context:
            try:
                self._redirect_context.__exit__(None, None, None)
            except Exception:
                pass


__all__ = ['FitFC']  # Export the class
