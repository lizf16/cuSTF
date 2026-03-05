# src/cuSTF/models/starfm.py
import numpy as np
from typing import Tuple, Dict, Optional, Sequence  # Import Sequence
import sys

# Import the C++ backend module built by setup.py
try:
    from cuSTF_backend import StarFMModel_cpp, ostream_redirect

    _backend_available = True
except ImportError as e:
    print(f"Warning: Failed to import cuSTF C++/CUDA backend: {e}", file=sys.stderr)
    print("STARFM model will not be available.", file=sys.stderr)
    _backend_available = False
    StarFMModel_cpp = None
    ostream_redirect = None


class StarFM:
    """
    Spatiotemporal Adaptive Reflectance Fusion Model (STARFM) using CUDA acceleration.

    Args:
        window_size (int): Side length of the search window. Defaults to 51.
        im_nodata (float): NoData value. Defaults to -99.0.
        number_class (int): Number of classes for similarity threshold. Defaults to 5.
        uncertainty_fine (float): Fine image uncertainty. Defaults to 0.03.
        uncertainty_coarse (float): Coarse image uncertainty. Defaults to 0.03.
        block_dims (Sequence[int], optional): CUDA kernel block dimensions (x, y, z).
                                              Defaults to (16, 16, 1). Product must
                                              not exceed device limits (e.g., 1024).
        verbose (bool): Redirect C++ streams. Defaults to False.
    """

    # <<< Update constructor signature >>>
    def __init__(self,
                 window_size: int = 51,
                 im_nodata: float = -99.0,
                 number_class: int = 5,
                 uncertainty_fine: float = 0.03,
                 uncertainty_coarse: float = 0.03,
                 block_dims: Optional[Sequence[int]] = None,  # <<< ADDED
                 verbose: bool = False):

        if not _backend_available:
            raise ImportError("cuSTF C++/CUDA backend is not available.")

        # --- Parameter Validation ---
        if not isinstance(window_size, int) or window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")
        if not isinstance(number_class, int) or number_class <= 0:
            raise ValueError("number_class must be a positive integer.")
        # Validate block_dims
        block_dims_to_pass = [16, 16, 1]  # Default
        if block_dims is not None:
            if not isinstance(block_dims, (list, tuple)) or len(block_dims) != 3:
                raise ValueError("block_dims must be a list or tuple of 3 integers.")
            if not all(isinstance(d, int) and d > 0 for d in block_dims):
                raise ValueError("block_dims must contain 3 positive integers.")
            # Further validation (product <= 1024) happens in C++ constructor
            block_dims_to_pass = list(block_dims)

        self._window_size = window_size
        self._im_nodata = float(im_nodata)
        self._number_class = number_class
        self._uncertainty_fine = float(uncertainty_fine)
        self._uncertainty_coarse = float(uncertainty_coarse)
        self._block_dims = tuple(block_dims_to_pass)  # Store as tuple
        self._verbose = verbose

        # <<< Pass block_dims to C++ constructor >>>
        try:
            self._model_impl = StarFMModel_cpp(
                window_size=self._window_size,
                im_nodata=self._im_nodata,
                number_class=self._number_class,
                uncertainty_fine=self._uncertainty_fine,
                uncertainty_coarse=self._uncertainty_coarse,
                block_dims=block_dims_to_pass  # Pass the validated list/default
            )
        except Exception as e:
            print(f"Error during C++ model initialization: {e}", file=sys.stderr)
            # Catch potential errors from C++ constructor (e.g., invalid block_dims product)
            raise

        if self._verbose and ostream_redirect:
            self._redirect_context = ostream_redirect()
            self._redirect_context.__enter__()
        else:
            self._redirect_context = None

    # <<< Updated signature and validation >>>
    def __call__(self, *,
                 c0: np.ndarray,
                 f0: np.ndarray,
                 c1: np.ndarray,
                 mask: np.ndarray = None  # <<< Single combined mask
                 ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Performs STARFM prediction using a pre-combined mask.

        Args:
            c0 (numpy.ndarray): Coarse res image at t0 (C, H, W), float32.
            f0 (numpy.ndarray): Fine res image at t0 (C, H, W), float32.
            c1 (numpy.ndarray): Coarse res image at t1 (C, H, W), float32.
            mask (numpy.ndarray): Combined mask for valid pixels (H, W), bool or uint8.
                                  Pixels where mask is False or 0 are considered invalid.
                                  User is responsible for combining mask0 and mask1
                                  before passing (e.g., mask = mask0 & mask1).

        Returns:
            tuple: (Predicted fine res image at t1 (C, H, W) float32, timings dict).
        """
        if not _backend_available or self._model_impl is None:
            raise RuntimeError("cuSTF backend not available or model not initialized.")

        # --- Input Validation ---
        if not isinstance(c0, np.ndarray) or not isinstance(f0, np.ndarray) or \
                not isinstance(c1, np.ndarray) or not isinstance(mask, np.ndarray):  # Check single mask
            raise TypeError("Inputs c0, f0, c1, mask must be NumPy arrays.")

        if not (c0.ndim == 3 and f0.ndim == 3 and c1.ndim == 3):
            raise ValueError("Input arrays c0, f0, c1 must be 3-dimensional (C, H, W).")

        if mask is None:
            mask = np.ones_like(c0[0], dtype=np.uint8)  # Default to all valid

        if not (mask.ndim == 2):  # Check single mask dim
            raise ValueError("Input mask must be 2-dimensional (H, W).")

        # Check spatial dimensions match
        if not (c0.shape[1:] == f0.shape[1:] == c1.shape[1:] == mask.shape):  # Check against single mask
            raise ValueError("Spatial dimensions (H, W) of all inputs and the mask must match.")
        if not (c0.shape[0] == f0.shape[0] == c1.shape[0]):
            raise ValueError("Channel dimensions (C) of c0, f0, c1 must match.")

        img_dtype = np.float32
        mask_dtype = np.uint8  # Use uint8 (0 or 1) for C++ backend

        c0 = np.ascontiguousarray(c0, dtype=img_dtype)
        f0 = np.ascontiguousarray(f0, dtype=img_dtype)
        c1 = np.ascontiguousarray(c1, dtype=img_dtype)
        # Convert combined mask to uint8 and ensure contiguity
        mask = np.ascontiguousarray(mask.astype(mask_dtype, copy=False))

        # --- Call Backend ---
        try:
            # Pass single mask
            preds_np, timings = self._model_impl.predict(
                c0=c0, f0=f0, c1=c1, mask=mask)
            return preds_np, timings
        except Exception as e:
            print(f"Error during C++ backend prediction: {e}", file=sys.stderr)
            raise

    # ... properties (add block_dims) and __del__ ...
    @property
    def window_size(self) -> int:
        return self._window_size

    @property
    def im_nodata(self) -> float:
        return self._im_nodata

    @property
    def number_class(self) -> int:
        return self._number_class

    @property
    def block_dims(self) -> Tuple[int, int, int]:
        return self._block_dims

    def __del__(self):  # ... remains same ...
        if hasattr(self, '_redirect_context') and self._redirect_context:  # ...
            try:
                self._redirect_context.__exit__(None, None, None)
            except Exception:
                pass


__all__ = ['StarFM']
