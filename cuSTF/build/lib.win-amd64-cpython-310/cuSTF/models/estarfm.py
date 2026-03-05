# src/cuESTARFM/models/estarfm.py
import numpy as np
from typing import Tuple, Dict, Optional, Sequence, Union
import sys
import os  # Required for loading default F-table

# Import the C++ backend module built by setup.py
try:
    # Assuming backend module name is 'cuSTF_backend' as defined in setup.py
    from cuSTF_backend import ESTARFMModel_cpp, ostream_redirect

    _backend_available = True
except ImportError as e:
    print(f"Warning: Failed to import cuESTARFM C++/CUDA backend: {e}", file=sys.stderr)  # Print to stderr
    print("ESTARFM model will not be available.", file=sys.stderr)
    _backend_available = False
    ESTARFMModel_cpp = None
    ostream_redirect = None


class ESTARFM:
    """
    Enhanced Spatiotemporal Adaptive Reflectance Fusion Model (ESTARFM) using CUDA.

    Implements the ESTARFM algorithm for predicting a fine-resolution image at time t2
    using two pairs of fine and coarse resolution images from reference dates t0 and t1,
    and the coarse resolution image from the prediction date t2.

    Args:
        window_size (int): Side length of the square search window for similar pixels.
                           Must be a positive odd integer. Defaults to 51.
        im_nodata (float): Value representing NoData in the input/output images.
                           Defaults to -99.0.
        number_class (int): Number of classes to divide the standard deviation by
                            when calculating the similarity threshold. Defaults to 4.
        dn_min (float): Minimum valid reflectance value, used for thresholding and clamping.
                        Defaults to 0.0.
        dn_max (float): Maximum valid reflectance value, used for clamping.
                        Defaults to 1.0.
        min_pixel_threshold (int): Minimum number of similar neighboring pixels required
                                   to use the main prediction path involving regression.
                                   If fewer similar pixels are found, a fallback method is used.
                                   Defaults to 5.
        block_dims (Sequence[int], optional): CUDA kernel launch block dimensions (x, y).
                                              Should be a tuple/list of two positive integers.
                                              Defaults to (16, 16). The product (x*y) must
                                              not exceed the GPU's maximum threads per block (e.g., 1024).
        f_table (Union[str, np.ndarray]): Path to the F-table .npy file or a pre-loaded
                                          1D NumPy array containing F-distribution critical
                                          values indexed by the number of regression points (n2).
                                          This is mandatory for ESTARFM.
        verbose (bool): If True, redirects C++ standard output/error streams to
                        Python's streams. Defaults to False.

    Raises:
        ImportError: If the C++/CUDA backend module cannot be imported.
        ValueError: If input parameters are invalid (e.g., non-odd window size,
                    invalid block_dims, empty f_table).
        FileNotFoundError: If the provided f_table path does not exist.
        TypeError: If f_table is not a string path or NumPy array.
    """

    def __init__(self,
                 window_size: int = 51,
                 im_nodata: float = -99.0,
                 number_class: int = 4,
                 dn_min: float = 0.0,
                 dn_max: float = 1.0,
                 min_pixel_threshold: int = 5,
                 block_dims: Optional[Sequence[int]] = None,
                 f_table: Union[str, np.ndarray] = None,  # Mandatory
                 verbose: bool = False):

        if not _backend_available:
            raise ImportError("cuESTARFM C++/CUDA backend is not available. Cannot create ESTARFM model.")

        # --- Parameter Validation ---
        if not isinstance(window_size, int) or window_size <= 0 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")
        if not isinstance(number_class, int) or number_class <= 0:
            raise ValueError("number_class must be a positive integer.")
        if not isinstance(min_pixel_threshold, int) or min_pixel_threshold < 2:
            # Need at least 2 pairs (n2=4) for regression with df_resid=n2-2 > 0
            raise ValueError("min_pixel_threshold must be an integer >= 2.")

        block_dims_to_pass = [16, 16]  # Default 2D block for ESTARFM kernel
        if block_dims is not None:
            if not isinstance(block_dims, (list, tuple)) or len(block_dims) != 2:
                raise ValueError("block_dims must be a list or tuple of 2 integers for ESTARFM (x, y).")
            if not all(isinstance(d, int) and d > 0 for d in block_dims):
                raise ValueError("block_dims must contain 2 positive integers.")
            block_dims_to_pass = list(block_dims)  # Pass as list to pybind11

        # --- Load and Prepare F-Table ---
        if f_table is None:
            raise ValueError("f_table must be provided for ESTARFM.")

        if isinstance(f_table, str):
            if os.path.exists(f_table):
                f_table_data = np.load(f_table)
                print(f"Loaded F-table from: {f_table}")
            else:
                raise FileNotFoundError(f"Provided F-table path not found: {f_table}")
        elif isinstance(f_table, np.ndarray):
            f_table_data = f_table
        else:
            raise TypeError("f_table must be a file path (str) or a NumPy array.")

        if not isinstance(f_table_data, np.ndarray) or f_table_data.ndim != 1:
            raise ValueError("F-table must resolve to a 1D NumPy array.")
        if f_table_data.size == 0:
            raise ValueError("F-table data cannot be empty.")

        # Ensure float32 and C-contiguous for C++ backend
        f_table_data_cpp = np.ascontiguousarray(f_table_data, dtype=np.float32)
        f_table_vector_cpp = f_table_data_cpp.tolist()  # Convert to list for pybind11::vector

        # --- Store member variables ---
        self._window_size = window_size
        self._im_nodata = float(im_nodata)
        self._number_class = number_class
        self._dn_min = float(dn_min)
        self._dn_max = float(dn_max)
        self._min_pixel_threshold = min_pixel_threshold
        self._block_dims = tuple(block_dims_to_pass)
        self._verbose = verbose

        # --- Instantiate C++ backend ---
        try:
            # Pass f_table as std::vector<T> (pybind11 handles list->vector)
            self._model_impl = ESTARFMModel_cpp(
                window_size=self._window_size,
                im_nodata=self._im_nodata,
                number_class=self._number_class,
                dn_min=self._dn_min,
                dn_max=self._dn_max,
                min_pixel_threshold=self._min_pixel_threshold,
                block_dims=block_dims_to_pass,
                f_table_data=f_table_vector_cpp  # Pass list
            )
        except Exception as e:
            # Catch potential errors from C++ constructor (e.g., invalid block_dims product)
            print(f"Error during C++ ESTARFM model initialization: {e}", file=sys.stderr)
            raise

        # --- Ostream Redirect ---
        if self._verbose and ostream_redirect:
            self._redirect_context = ostream_redirect()
            self._redirect_context.__enter__()
        else:
            self._redirect_context = None

    def __call__(self, *,
                 c0: np.ndarray, f0: np.ndarray,  # t0 pair
                 c1: np.ndarray, f1: np.ndarray,  # t1 pair
                 c2: np.ndarray,  # t2 coarse
                 mask: np.ndarray  # Combined mask
                 ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Performs ESTARFM prediction using two reference pairs and a combined mask.

        The user is responsible for creating the combined mask (e.g., from mask files
        for t0, t1, and t2) before calling this function.

        Args:
            c0 (numpy.ndarray): Coarse resolution image at reference time t0 (C, H, W), float32.
            f0 (numpy.ndarray): Fine resolution image at reference time t0 (C, H, W), float32.
            c1 (numpy.ndarray): Coarse resolution image at reference time t1 (C, H, W), float32.
            f1 (numpy.ndarray): Fine resolution image at reference time t1 (C, H, W), float32.
            c2 (numpy.ndarray): Coarse resolution image at prediction time t2 (C, H, W), float32.
            mask (numpy.ndarray): Combined mask for valid pixels (H, W), bool or uint8.
                                  Pixels where mask is False or 0 are considered invalid.

        Returns:
            tuple: A tuple containing:
                - numpy.ndarray: Predicted fine resolution image at t2 (C, H, W), float32.
                - dict: Dictionary containing timing information (in milliseconds)
                        for different stages of the prediction.
        """
        if not _backend_available or self._model_impl is None:
            raise RuntimeError("cuESTARFM backend not available or model not initialized.")

        # --- Input Validation ---
        arrays = {'c0': c0, 'f0': f0, 'c1': c1, 'f1': f1, 'c2': c2, 'mask': mask}
        for name, arr in arrays.items():
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"Input '{name}' must be a NumPy array.")

        # Dimensions
        img_arrays = {'c0': c0, 'f0': f0, 'c1': c1, 'f1': f1, 'c2': c2}
        for name, arr in img_arrays.items():
            if arr.ndim != 3: raise ValueError(f"Input image '{name}' must be 3D (C, H, W).")
        if mask.ndim != 2: raise ValueError("Input mask must be 2D (H, W).")

        # Shapes
        C = c0.shape[0];
        H, W = c0.shape[1:]
        if not all(arr.shape[0] == C for name, arr in img_arrays.items() if name != 'c0'): raise ValueError(
            "Channel count (C) must match for all images.")
        if not all(arr.shape[1:] == (H, W) for name, arr in img_arrays.items() if name != 'c0'): raise ValueError(
            "Spatial dimensions (H, W) must match for all images.")
        if mask.shape != (H, W): raise ValueError("Mask spatial dimensions (H, W) must match images.")

        # Dtypes and Contiguity
        img_dtype = np.float32
        mask_dtype = np.uint8  # For C++ backend efficiency

        c0 = np.ascontiguousarray(c0, dtype=img_dtype)
        f0 = np.ascontiguousarray(f0, dtype=img_dtype)
        c1 = np.ascontiguousarray(c1, dtype=img_dtype)
        f1 = np.ascontiguousarray(f1, dtype=img_dtype)
        c2 = np.ascontiguousarray(c2, dtype=img_dtype)
        mask = np.ascontiguousarray(mask.astype(mask_dtype, copy=False))

        # --- Call Backend ---
        try:
            # Pass arguments using keywords matching py::arg in the binding
            preds_np, timings = self._model_impl.predict(
                c0=c0, f0=f0, c1=c1, f1=f1, c2=c2, mask=mask)
            return preds_np, timings
        except Exception as e:
            print(f"Error during C++ ESTARFM backend prediction: {e}", file=sys.stderr)
            raise

    # --- Properties ---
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
    def dn_min(self) -> float:
        return self._dn_min

    @property
    def dn_max(self) -> float:
        return self._dn_max

    @property
    def min_pixel_threshold(self) -> int:
        return self._min_pixel_threshold

    @property
    def block_dims(self) -> Tuple[int, int]:
        return self._block_dims  # 2D tuple

    # --- Destructor ---
    def __del__(self):
        if hasattr(self, '_redirect_context') and self._redirect_context:
            try:
                self._redirect_context.__exit__(None, None, None)
            except Exception:
                pass


__all__ = ['ESTARFM']  # Export the class
