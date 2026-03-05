Okay, this is an ambitious and excellent goal! Creating a well-structured, high-performance, user-friendly library with a GUI requires careful design.

Let's break down the structure and provide the code for the modules, including conceptual implementations for STNLFFM and SFSDAF (as their exact CUDA implementations can be complex and vary).

**I. Project Structure**

```
spatiotemporal-fusion/
├── spatiotemporal_fusion/
│   ├── core/                     # Core CUDA kernels and launchers
│   │   ├── __init__.py
│   │   ├── common_kernels.py     # Shared device functions (e.g., clip_gpu)
│   │   ├── starfm_cuda.py
│   │   ├── estarfm_cuda.py
│   │   ├── fitfc_cuda.py
│   │   ├── fsdaf_cuda.py
│   │   ├── stnlffm_cuda.py       # (Conceptual Implementation)
│   │   └── sfsdaf_cuda.py        # (Conceptual Implementation)
│   ├── dataio/                   # Data loading and saving
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── saver.py
│   ├── models/                   # High-level model API
│   │   ├── __init__.py
│   │   ├── base_model.py         # Abstract base class
│   │   ├── starfm.py
│   │   ├── estarfm.py
│   │   ├── fitfc.py
│   │   ├── fsdaf.py
│   │   ├── stnlffm.py
│   │   └── sfsdaf.py
│   ├── preprocessing/            # Preprocessing steps
│   │   ├── __init__.py
│   │   ├── padding.py
│   │   ├── resampling.py
│   │   └── scaling.py
│   ├── validation/               # Validation metrics
│   │   ├── __init__.py
│   │   └── metrics.py
│   ├── utils/                    # Utility functions
│   │   ├── __init__.py
│   │   └── timer.py
│   ├── gui/                      # Graphical User Interface (PyQt)
│   │   ├── __init__.py
│   │   ├── main_window.py        # Main GUI application window
│   │   └── icons/                # (Optional: Folder for icons)
│   │       └── file_open.png
│   └── __init__.py               # Make spatiotemporal_fusion a package
│
├── examples/                     # Example usage scripts
│   └── run_fusion_cli.py         # Command-line runner example
│   └── run_fusion_gui.py         # Script to launch the GUI
│
├── README.md
├── requirements.txt
└── setup.py                      # Optional: for packaging and installation
```

**II. Module Code**

**1. `spatiotemporal_fusion/utils/timer.py`** (Reuse from previous examples)

```python
# spatiotemporal_fusion/utils/timer.py
import time

class Timer:
    """Simple timer class using 'with' statement."""
    def __init__(self, name="Operation", indent=0, verbose=True):
        self.name = name
        self.indent = "\t" * indent
        self.verbose = verbose
        self.start_time = None

    def __enter__(self):
        if self.verbose:
            print(f"{self.indent}Starting {self.name}...")
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_time = time.perf_counter() - self.start_time
        if self.verbose:
            print(f"{self.indent}{self.name} finished in {elapsed_time:.4f} seconds.")
        # Return False to propagate exceptions if they occur
        return False
```

**2. `spatiotemporal_fusion/dataio/loader.py`**

```python
# spatiotemporal_fusion/dataio/loader.py
import os
import numpy as np
import warnings

try:
    from osgeo import gdal, osr
    GDAL_AVAILABLE = True
    gdal.UseExceptions()
except ImportError:
    GDAL_AVAILABLE = False
    gdal = None
    osr = None
    warnings.warn("GDAL not found. GDAL I/O operations will be disabled.")

def load_numpy(filepath):
    """Loads data from a .npy file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"NumPy file not found: {filepath}")
    return np.load(filepath)

def load_gdal(filepath):
    """Loads data from a GDAL-compatible raster file."""
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available, cannot load GDAL file.")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"GDAL file not found: {filepath}")

    dataset = gdal.Open(filepath, gdal.GA_ReadOnly)
    if dataset is None:
        raise IOError(f"Could not open GDAL file: {filepath}")

    data = dataset.ReadAsArray() # Reads as (bands, rows, cols)
    profile = {
        'driver': 'GTiff', # Default, could get from dataset if needed
        'height': dataset.RasterYSize,
        'width': dataset.RasterXSize,
        'count': dataset.RasterCount,
        'dtype': gdal.GetDataTypeName(dataset.GetRasterBand(1).DataType),
        'crs': dataset.GetProjection(),
        'transform': dataset.GetGeoTransform(),
        'nodata': dataset.GetRasterBand(1).GetNoDataValue() # Get nodata from band 1
    }
    dataset = None # Close dataset
    return data, profile

def load_image(filepath, loader_type='numpy'):
    """Loads a single image using specified loader type."""
    print(f"\tLoading image: {filepath} (Type: {loader_type})")
    if loader_type.lower() == 'numpy':
        data = load_numpy(filepath)
        profile = None # No profile info for NumPy arrays
    elif loader_type.lower() == 'gdal':
        data, profile = load_gdal(filepath)
    else:
        raise ValueError(f"Unsupported loader_type: {loader_type}. Choose 'numpy' or 'gdal'.")

    # Ensure data is at least 3D (add band dimension if 2D)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]

    return data, profile

def _find_file_in_folder(folder, identifier, date_str):
    """Helper to find specific files like L.npy, M.tif, mask.npy etc."""
    # Simple check for common extensions
    for ext in ['.npy', '.tif', '.img', '.dat']:
        fname = f"{identifier}{ext}"
        fpath = os.path.join(folder, fname)
        if os.path.exists(fpath):
            return fpath
    # Fallback: Check for identifier anywhere in filename (less robust)
    try:
        for f in os.listdir(folder):
            if identifier in f:
                return os.path.join(folder, f)
    except FileNotFoundError:
        pass # Folder might not exist yet, handled later
    return None # File not found

def load_inputs_from_folder(folder_path, date_str, hr_id, lr_id, loader_type='numpy'):
    """Loads standard set (HR, LR, mask) from a dated folder."""
    print(f"Attempting to load standard set from folder: {folder_path}")
    hr_path = _find_file_in_folder(folder_path, hr_id, date_str)
    lr_path = _find_file_in_folder(folder_path, lr_id, date_str)
    mask_path = _find_file_in_folder(folder_path, "mask", date_str)

    if not hr_path: raise FileNotFoundError(f"High-res file ({hr_id}.*) not found in {folder_path}")
    if not lr_path: raise FileNotFoundError(f"Low-res file ({lr_id}.*) not found in {folder_path}")
    if not mask_path: raise FileNotFoundError(f"Mask file (mask.*) not found in {folder_path}")

    hr_data, hr_profile = load_image(hr_path, loader_type)
    lr_data, lr_profile = load_image(lr_path, loader_type)
    # Load mask always as numpy for boolean operations
    mask_data, _ = load_image(mask_path, loader_type='numpy')

    return {
        'hr': hr_data, 'lr': lr_data, 'mask': mask_data.astype(bool),
        'hr_profile': hr_profile, 'lr_profile': lr_profile
    }

def load_fusion_inputs(paths_dict, loader_type='numpy'):
    """
    Loads all necessary input images for a fusion algorithm.

    Args:
        paths_dict (dict): A dictionary where keys are input types
                           (e.g., 'F_t0', 'C_t0', 'mask_t0', 'target')
                           and values are file paths.
        loader_type (str): 'numpy' or 'gdal'.

    Returns:
        dict: A dictionary containing the loaded numpy arrays, keyed by input type.
              Includes a 'profiles' sub-dictionary if loader_type is 'gdal'.
    """
    loaded_data = {'profiles': {}}
    for key, path in paths_dict.items():
        if path is None: # Allow optional inputs like target
            loaded_data[key] = None
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file for '{key}' not found: {path}")

        data, profile = load_image(path, loader_type)
        loaded_data[key] = data
        if profile:
            loaded_data['profiles'][key] = profile

    return loaded_data
```

**3. `spatiotemporal_fusion/dataio/saver.py`**

```python
# spatiotemporal_fusion/dataio/saver.py
import os
import numpy as np
import warnings

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
    gdal.UseExceptions()
except ImportError:
    GDAL_AVAILABLE = False
    gdal = None
    warnings.warn("GDAL not found. GDAL saving operations will be disabled.")

def save_numpy(filepath, data):
    """Saves data to a .npy file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    print(f"\tSaving NumPy file: {filepath}")
    np.save(filepath, data) # Assumes data is already desired type

def save_gdal(filepath, data, profile):
    """Saves data to a GeoTIFF file using GDAL and a profile."""
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available, cannot save GDAL file.")
    if profile is None:
        raise ValueError("GDAL profile is required for saving GeoTIFF.")

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    print(f"\tSaving GDAL file (GeoTIFF): {filepath}")

    if data.ndim == 3:
        bands, rows, cols = data.shape
    elif data.ndim == 2: # Handle single band case
        bands = 1
        rows, cols = data.shape
        data = data[np.newaxis, :, :] # Add band dimension
    else:
        raise ValueError("Data must be 2D or 3D (bands, rows, cols)")

    # Determine GDAL data type from input data or profile
    gdal_dtype = None
    if data.dtype == np.float64: gdal_dtype = gdal.GDT_Float64
    elif data.dtype == np.float32: gdal_dtype = gdal.GDT_Float32
    elif data.dtype == np.uint16: gdal_dtype = gdal.GDT_UInt16
    elif data.dtype == np.int16: gdal_dtype = gdal.GDT_Int16
    elif data.dtype == np.uint8: gdal_dtype = gdal.GDT_Byte
    # Add other types as needed
    else:
        warnings.warn(f"Data type {data.dtype} not explicitly mapped to GDAL type. Trying Float32.")
        gdal_dtype = gdal.GDT_Float32
        data = data.astype(np.float32) # Convert

    driver = gdal.GetDriverByName(profile.get('driver', 'GTiff'))
    # Use dimensions from data array, override profile if necessary
    dataset = driver.Create(filepath, cols, rows, bands, gdal_dtype, options=['COMPRESS=LZW', 'TILED=YES'])

    if dataset is None:
        raise IOError(f"Could not create GDAL file: {filepath}")

    if profile.get('crs'):
        dataset.SetProjection(profile['crs'])
    if profile.get('transform'):
        dataset.SetGeoTransform(profile['transform'])

    nodata_val = profile.get('nodata')

    for i in range(bands):
        band = dataset.GetRasterBand(i + 1)
        band.WriteArray(data[i, :, :])
        if nodata_val is not None:
           try:
               band.SetNoDataValue(float(nodata_val)) # GDAL expects float/double
           except Exception as e:
               warnings.warn(f"Could not set NoData value {nodata_val}: {e}")
        band.FlushCache()

    dataset.FlushCache() # Write to disk
    dataset = None # Close dataset

def save_prediction(filepath, data, save_type='numpy', profile=None):
    """Saves prediction using specified format."""
    print(f"Saving prediction to: {filepath} (Type: {save_type})")
    if save_type.lower() == 'numpy':
        save_numpy(filepath, data)
    elif save_type.lower() == 'gdal':
        if profile is None:
            raise ValueError("GDAL profile needed for saving as GeoTIFF.")
        save_gdal(filepath, data, profile)
    else:
        raise ValueError(f"Unsupported save_type: {save_type}. Choose 'numpy' or 'gdal'.")

```

**4. `spatiotemporal_fusion/preprocessing/`** (scaling.py, resampling.py, padding.py)

```python
# spatiotemporal_fusion/preprocessing/scaling.py
import numpy as np

def scale_to_01(data, add=1.0, mul=0.5):
    """Scales data assumed to be in [-1, 1] to [0, 1]."""
    # Ensure float calculation
    return (data.astype(np.float32) + float(add)) * float(mul)

def scale_from_01(data, add=1.0, mul=0.5):
    """Scales data from [0, 1] back to original range (inverse of scale_to_01)."""
    # Ensure float calculation
    return (data.astype(np.float32) / float(mul)) - float(add)

# Add other scaling functions if needed

# spatiotemporal_fusion/preprocessing/resampling.py
import numpy as np
from skimage.transform import downscale_local_mean as skimage_downscale
from skimage.transform import resize as skimage_resize

def downscale_local_mean(image_hwc, scale_factor):
    """Downscales an image (H, W, C) using local mean."""
    if image_hwc.ndim != 3:
        raise ValueError("Input image must be 3D (H, W, C)")
    factors = (scale_factor, scale_factor, 1) # Don't downscale channel dim
    return skimage_downscale(image_hwc, factors=factors)

def resize_image(image, output_shape, order=1, anti_aliasing=True):
    """Resizes an image using skimage.transform.resize."""
    # Note: skimage.resize typically expects float images in [0, 1] or [-1, 1]
    # It outputs float64 by default, might need type conversion
    return skimage_resize(image, output_shape, order=order,
                          preserve_range=True, # Keep original range
                          anti_aliasing=anti_aliasing)

# spatiotemporal_fusion/preprocessing/padding.py
import numpy as np

def pad_image(image, pad_width_hw, mode='reflect'):
    """
    Pads an image (H, W, C) or (C, H, W).

    Args:
        image (np.ndarray): Input image.
        pad_width_hw (int or tuple): Padding width for height and width dims.
                                     If int, same padding applied to H and W.
                                     If tuple (pad_h, pad_w), specific padding.
        mode (str): Padding mode (e.g., 'reflect', 'symmetric', 'constant').

    Returns:
        np.ndarray: Padded image.
    """
    if isinstance(pad_width_hw, int):
        pad_h = pad_w = pad_width_hw
    elif isinstance(pad_width_hw, (tuple, list)) and len(pad_width_hw) == 2:
        pad_h, pad_w = pad_width_hw
    else:
        raise ValueError("pad_width_hw must be an int or a tuple/list of two ints")

    if image.ndim == 3:
        # Detect if C is first or last dimension
        if image.shape[0] < image.shape[1] and image.shape[0] < image.shape[2]: # Likely (C, H, W)
            pad_conf = ((0, 0), (pad_h, pad_h), (pad_w, pad_w))
        else: # Likely (H, W, C)
            pad_conf = ((pad_h, pad_h), (pad_w, pad_w), (0, 0))
    elif image.ndim == 2: # (H, W)
        pad_conf = ((pad_h, pad_h), (pad_w, pad_w))
    else:
        raise ValueError("Padding only supported for 2D or 3D images.")

    return np.pad(image, pad_conf, mode=mode)

```

**5. `spatiotemporal_fusion/validation/metrics.py`**

```python
# spatiotemporal_fusion/validation/metrics.py
import numpy as np
import warnings
try:
    from sewar import rmse as sewar_rmse, ssim as sewar_ssim
    SEWAR_AVAILABLE = True
except ImportError:
    SEWAR_AVAILABLE = False
    warnings.warn("Sewar library not found. RMSE and SSIM metrics will use basic numpy implementations.")

def calculate_rmse(target, prediction):
    """Calculates Root Mean Squared Error."""
    if SEWAR_AVAILABLE:
        # sewar handles NaNs if present by ignoring them in calculation
        return sewar_rmse(target, prediction)
    else:
        # Basic numpy implementation (ignores NaNs)
        return np.sqrt(np.nanmean((target - prediction) ** 2))

def calculate_ssim(target, prediction, max_val=1.0):
    """Calculates Structural Similarity Index (SSIM)."""
    if target.ndim != 2 or prediction.ndim != 2:
        raise ValueError("SSIM calculation requires 2D input arrays (single channel).")
    if SEWAR_AVAILABLE:
        # sewar's ssim returns (ssim_score, ssim_map)
        # Handle potential NaNs by filling them, as sewar might not handle them in SSIM
        target_f = np.nan_to_num(target)
        prediction_f = np.nan_to_num(prediction)
        return sewar_ssim(target_f, prediction_f, MAX=max_val)[0]
    else:
        # Basic SSIM is complex to implement correctly from scratch.
        warnings.warn("Basic SSIM not implemented. Returning NaN. Install 'sewar' for SSIM.")
        return np.nan

def calculate_mae_perc(target, prediction):
    """Calculates Mean Absolute Error Percentage relative to target mean."""
    mae = np.nanmean(np.abs(target - prediction))
    mean_target = np.nanmean(target)
    if abs(mean_target) < 1e-9:
        return np.inf # Avoid division by zero
    else:
        return (mae / mean_target) * 100.0

def calculate_metrics(target_chw, prediction_chw, mask_hw, channel_names=None, max_val=1.0):
    """
    Calculates RMSE, SSIM, MAE% for each channel using a mask.

    Args:
        target_chw (np.ndarray): Ground truth (C, H, W).
        prediction_chw (np.ndarray): Prediction (C, H, W).
        mask_hw (np.ndarray): Boolean mask (H, W), True where valid.
        channel_names (list, optional): List of names for channels.
        max_val (float): Maximum possible value for SSIM.

    Returns:
        dict: Dictionary containing lists of metrics per channel and averages.
              {'rmse': [...], 'ssim': [...], 'mae_perc': [...],
               'avg_rmse': float, 'avg_ssim': float}
    """
    if target_chw.shape != prediction_chw.shape:
        raise ValueError("Target and prediction shapes must match.")
    if target_chw.shape[1:] != mask_hw.shape:
        raise ValueError("Mask shape must match target/prediction spatial dimensions.")

    C, H, W = target_chw.shape
    if channel_names is None:
        channel_names = [f"Band_{i+1}" for i in range(C)]
    elif len(channel_names) != C:
        raise ValueError("Length of channel_names must match number of channels.")

    results = {'rmse': [], 'ssim': [], 'mae_perc': []}
    print("\nCalculating Validation Metrics:")

    for i in range(C):
        target_ch = target_chw[i]
        pred_ch = prediction_chw[i]

        # Apply mask
        target_valid = target_ch[mask_hw]
        pred_valid = pred_ch[mask_hw]

        if target_valid.size == 0:
            print(f"\t{channel_names[i]}: No valid pixels.")
            rmse_val, ssim_val, mae_perc_val = np.nan, np.nan, np.nan
        else:
            # Calculate metrics on valid pixels or masked arrays
            rmse_val = calculate_rmse(target_valid, pred_valid)
            # For SSIM, often calculated on the full image but considering the mask context
            # Or calculate on masked area (fill invalid with 0?)
            target_ch_ssim = np.where(mask_hw, target_ch, 0)
            pred_ch_ssim = np.where(mask_hw, pred_ch, 0)
            ssim_val = calculate_ssim(target_ch_ssim, pred_ch_ssim, max_val=max_val)
            mae_perc_val = calculate_mae_perc(target_valid, pred_valid)

        results['rmse'].append(rmse_val)
        results['ssim'].append(ssim_val)
        results['mae_perc'].append(mae_perc_val)

        print(f"\t{channel_names[i]}: RMSE={rmse_val:.4f}, SSIM={ssim_val:.4f}, MAE%={mae_perc_val:.2f}%")

    results['avg_rmse'] = np.nanmean(results['rmse'])
    results['avg_ssim'] = np.nanmean(results['ssim'])
    print(f"\n\tAverage: RMSE={results['avg_rmse']:.4f}, SSIM={results['avg_ssim']:.4f}")

    return results

```

**6. `spatiotemporal_fusion/core/`** (CUDA Kernels)

*   **`common_kernels.py`**:
    ```python
    # spatiotemporal_fusion/core/common_kernels.py
    import numba as nb
    import numba.cuda

    @nb.cuda.jit(device=True, inline=True)
    def clip_gpu(val, min_val, max_val):
        """Clips a value within the specified range on the GPU."""
        if val < min_val:
            return min_val
        elif val > max_val:
            return max_val
        else:
            return val

    # Add other common device functions if needed (e.g., specific math operations)
    ```
*   **`starfm_cuda.py`**: (Adapt your optimized STARFM kernel code here, using `_STARFM_WINDOW_SIZE_CONST` for local/shared arrays if needed, and ensure it takes necessary parameters like uncertainties).
*   **`estarfm_cuda.py`**: (Use the code provided in the previous response, ensuring the STARFM core call is correctly linked and dimension handling for weights is resolved).
*   **`fitfc_cuda.py`**: (Use the code provided in the previous response, ensuring `_SIMILAR_NUM_CONST` is defined and used correctly for `local.array`).
*   **`fsdaf_cuda.py`**: (Use the conceptual code from the previous response, noting that `predict_fine_residual_kernel` needs refinement based on the exact FSDAF logic).
*   **`stnlffm_cuda.py` (Conceptual)**:
    ```python
    # spatiotemporal_fusion/core/stnlffm_cuda.py
    # Conceptual Outline for STNLFFM CUDA Kernels
    import numba as nb
    import numba.cuda
    import numpy as np
    from .common_kernels import clip_gpu
    import math
    # Define local constants if needed for local/shared arrays
    # _STNLFFM_SOME_CONST = ...

    @nb.cuda.jit
    def stnlffm_find_neighbors_kernel(...):
        # Similar to select_similar_pixels, but might use different distance metrics
        # or consider temporal distance as well.
        # Output: neighbor indices and potentially weights/distances.
        pass

    @nb.cuda.jit
    def stnlffm_predict_kernel(...):
        # Core prediction loop for each fine pixel.
        # 1. Get neighbors (from previous kernel output).
        # 2. Get neighbor values (F_t0, C_t0, C_t1).
        # 3. **Non-linear Fitting/Weighting:** This is the hard part for Numba.
        #    - Simple approach: Weighted average based on spectral/spatial/temporal distance.
        #    - Complex: If fitting (e.g., TPS) is needed per pixel, it might be too slow
        #      or complex for Numba CUDA. May require CPU fitting or CuPy/C++.
        # 4. Combine neighbor contributions to predict F_t1.
        # 5. Clip result.
        pass

    def stnlffm_optimized_cuda(F_t0, C_t0, C_t1, ...): # Need C_t1 for temporal info
        # Launcher function
        # 1. Precompute distances/weights if needed.
        # 2. Pad arrays.
        # 3. Transfer data.
        # 4. Launch neighbor finding kernel.
        # 5. Launch prediction kernel.
        # 6. Transfer result back.
        print("WARNING: STNLFFM CUDA core is conceptual and needs implementation.")
        # Placeholder return
        Hf, Wf, C = F_t0.shape # Assuming F_t0 is CHW, need HWC? Adapt as needed
        return np.zeros((C, Hf, Wf), dtype=np.float32)
    ```
*   **`sfsdaf_cuda.py` (Conceptual)**:
    ```python
    # spatiotemporal_fusion/core/sfsdaf_cuda.py
    # Conceptual Outline for SFSDAF CUDA Kernels
    import numba as nb
    import numba.cuda
    import numpy as np
    from .common_kernels import clip_gpu
    import math
    # Define local constants if needed
    # _SFSDAF_SIMILAR_NUM_CONST = ...

    # Reuse STARFM core prediction if possible for initial estimate
    # from .starfm_cuda import starfm_prediction_kernel # Or similar

    @nb.cuda.jit
    def sfsdaf_downscale_prediction_kernel(...):
        # Kernel to downscale the initial fine prediction (e.g., from STARFM)
        # to coarse resolution using averaging within coarse pixel footprints.
        pass

    @nb.cuda.jit
    def sfsdaf_calculate_residual_kernel(...):
        # Calculates the coarse residual: C_tp - downscaled_initial_prediction
        pass

    @nb.cuda.jit
    def sfsdaf_upsample_residual_kernel(...):
        # Upsamples the coarse residual using nearest neighbor.
        pass

    @nb.cuda.jit
    def sfsdaf_distribute_residual_kernel(...):
        # Uses similar pixel weights (from F_t1 or F_tp_initial)
        # to distribute the upsampled residual.
        # Each pixel's final residual = weighted sum of neighbors' upsampled residuals.
        pass

    @nb.cuda.jit
    def sfsdaf_combine_kernel(...):
        # Combines initial prediction + distributed residual.
        # Clips the final result.
        pass

    def sfsdaf_optimized_cuda(F_t1, C_t1, C_tp, scale_factor, ...): # Needs STARFM params too
        # Launcher function
        # 1. Precompute distances/weights (based on F_t1 or initial pred).
        # 2. Pad arrays.
        # 3. Transfer data.
        # 4. Run initial prediction (e.g., STARFM core).
        # 5. Launch downscale kernel.
        # 6. Launch calculate residual kernel.
        # 7. Launch upsample residual kernel.
        # 8. Launch distribute residual kernel.
        # 9. Launch combine kernel.
        # 10. Transfer result back.
        print("WARNING: SFSDAF CUDA core is conceptual and needs implementation.")
        # Placeholder return
        Hf, Wf, C = F_t1.shape # Assuming F_t1 is CHW, need HWC? Adapt as needed
        return np.zeros((C, Hf, Wf), dtype=np.float32)
    ```

**7. `spatiotemporal_fusion/models/base_model.py`**

```python
# spatiotemporal_fusion/models/base_model.py
import os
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

    def _log(self, message, indent=0):
        if self.verbose:
            print(f"{'\t' * indent}{message}")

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
        """Common preprocessing: scaling to [0, 1]."""
        self._log("Applying common preprocessing (scaling to [0, 1])...", indent=1)
        self.preprocessed_data = {}
        for key, data in self.input_data.items():
            if data is not None and key != 'mask': # Don't scale mask
                 # Check if data is already float, scale if not or if range seems off
                 # Simple check: if min < -0.1 or max > 1.1, assume scaling needed
                 if data.dtype != np.float32 or data.min() < -0.1 or data.max() > 1.1:
                     self._log(f"  Scaling {key}...", indent=2)
                     self.preprocessed_data[key] = scaling.scale_to_01(data, add=scale_add, mul=scale_mul).astype(np.float32)
                 else:
                     self._log(f"  Skipping scaling for {key} (already float32 in approx [0,1] range).", indent=2)
                     self.preprocessed_data[key] = data.astype(np.float32) # Ensure float32
            elif key == 'mask' and data is not None:
                 self.preprocessed_data[key] = data.astype(bool) # Ensure mask is boolean
            else:
                 self.preprocessed_data[key] = None # Keep None values

    @abstractmethod
    def _preprocess_specific(self):
        """Algorithm-specific preprocessing (e.g., downscaling, transposing)."""
        pass

    @abstractmethod
    def _run_gpu_core(self):
        """Executes the core CUDA computation."""
        pass

    def _postprocess(self):
        """Postprocessing steps (e.g., clipping, scaling back - usually not needed if target is [0,1])."""
        self._log("Applying postprocessing...", indent=1)
        # Default: No postprocessing needed if result is already [0, 1]
        if self.result is not None:
             # Example: Clip just in case, though kernels should handle it
             self.result = np.clip(self.result, 0.0, 1.0)
             self._log("  Clipping result to [0, 1].", indent=2)
        pass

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

```

**8. `spatiotemporal_fusion/models/`** (Specific Models - STARFM Example)

```python
# spatiotemporal_fusion/models/starfm.py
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

```

*   Implement similar model classes (`estarfm.py`, `fitfc.py`, `fsdaf.py`, `stnlffm.py`, `sfsdaf.py`) inheriting from `BaseModel` and overriding methods as needed, calling their respective core CUDA functions.

**9. `spatiotemporal_fusion/gui/main_window.py` (PyQt Implementation)**

This requires `PyQt6` or `PyQt5`. Install via `pip install PyQt6`.

```python
# spatiotemporal_fusion/gui/main_window.py
import sys
import os
import traceback
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QGridLayout, QLabel, QLineEdit, QPushButton, QComboBox,
                             QFileDialog, QCheckBox, QGroupBox, QSpinBox,
                             QDoubleSpinBox, QTextEdit, QProgressBar, QMessageBox)
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtGui import QIcon, QPixmap

# Import models (adjust path if needed)
from ..models import STARFM, ESTARFM, FitFC, FSDAF, STNLFFM, SFSDAF # Assuming __init__.py exports them

# --- Worker Thread for Running Fusion ---
class FusionThread(QThread):
    progress_signal = pyqtSignal(int, str) # Percentage, message
    result_signal = pyqtSignal(object) # Result object or exception
    finished_signal = pyqtSignal()

    def __init__(self, model_instance, predict_args):
        super().__init__()
        self.model = model_instance
        self.predict_args = predict_args
        # Patch print to redirect to signal
        self.original_print = print
        builtins.print = self.log_message

    def log_message(self, *args, **kwargs):
        message = " ".join(map(str, args))
        self.progress_signal.emit(-1, message) # Use -1 for indeterminate progress message
        self.original_print(*args, **kwargs) # Also print to console

    def run(self):
        try:
            # Simulate progress updates if model doesn't provide them
            # self.progress_signal.emit(10, "Loading data...")
            # ... call predict ...
            # self.progress_signal.emit(90, "Saving results...")
            result = self.model.predict(**self.predict_args)
            self.result_signal.emit(result)
        except Exception as e:
            self.result_signal.emit(e) # Send exception back
        finally:
            builtins.print = self.original_print # Restore print
            self.finished_signal.emit()

# --- Main GUI Window ---
class FusionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Spatiotemporal Fusion Tool")
        self.setGeometry(100, 100, 800, 700) # x, y, width, height
        self.current_model_params = {}
        self.fusion_thread = None

        # Try to load icons (replace with actual paths or remove if no icons)
        self.file_icon = QIcon("icons/file_open.png") # Example path

        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)

        # --- Algorithm Selection ---
        algo_group = QGroupBox("Algorithm Selection")
        algo_layout = QHBoxLayout()
        self.algo_combo = QComboBox()
        self.algo_combo.addItems(["STARFM", "ESTARFM", "Fit-FC", "FSDAF", "STNLFFM", "SFSDAF"])
        self.algo_combo.currentIndexChanged.connect(self.update_ui_for_algorithm)
        algo_layout.addWidget(QLabel("Select Algorithm:"))
        algo_layout.addWidget(self.algo_combo)
        algo_group.setLayout(algo_layout)
        main_layout.addWidget(algo_group)

        # --- Data Loading ---
        data_group = QGroupBox("Input Data")
        data_layout = QGridLayout()
        self.loader_combo = QComboBox()
        self.loader_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF etc.)"])
        data_layout.addWidget(QLabel("Loader Type:"), 0, 0)
        data_layout.addWidget(self.loader_combo, 0, 1, 1, 2)

        # Input file paths - store LineEdits in a dictionary
        self.path_edits = {}
        self.path_labels = {} # To show/hide labels
        # Define all possible inputs needed by any algorithm
        input_keys = [
            ('F_t0 / F_t1 / F_tb', 'Fine Ref 1 Path:'), # Use combined label
            ('C_t0 / C_t1 / C_tb', 'Coarse Ref 1 Path:'),
            ('F_t2', 'Fine Ref 2 Path (ESTARFM):'),
            ('C_t2', 'Coarse Ref 2 Path (ESTARFM):'),
            ('C_t1_pred / C_tp', 'Coarse Target Path:'), # Prediction time coarse
            ('mask_t0', 'Mask Ref 1 Path (Optional):'),
            ('mask_t1', 'Mask Target Path (Optional):'),
            ('mask_t2', 'Mask Ref 2 Path (Optional):'),
            ('target', 'Truth Target Path (Optional for Validation):')
        ]

        row = 1
        for key, label_text in input_keys:
            label = QLabel(label_text)
            edit = QLineEdit()
            button = QPushButton()
            if self.file_icon and not self.file_icon.isNull():
                 button.setIcon(self.file_icon)
            else:
                 button.setText("...")
            button.setFixedWidth(40)
            # Use lambda to capture the key for the slot
            button.clicked.connect(lambda checked=False, k=key: self.browse_file(k))

            data_layout.addWidget(label, row, 0)
            data_layout.addWidget(edit, row, 1)
            data_layout.addWidget(button, row, 2)
            self.path_edits[key] = edit
            self.path_labels[key] = label
            row += 1

        data_group.setLayout(data_layout)
        main_layout.addWidget(data_group)

        # --- Parameters ---
        self.params_group = QGroupBox("Algorithm Parameters")
        self.params_layout = QGridLayout()
        self.params_group.setLayout(self.params_layout)
        main_layout.addWidget(self.params_group)
        # Parameter widgets will be added dynamically

        # --- Output ---
        output_group = QGroupBox("Output Settings")
        output_layout = QGridLayout()
        self.output_edit = QLineEdit()
        self.output_button = QPushButton()
        if self.file_icon and not self.file_icon.isNull():
             self.output_button.setIcon(self.file_icon)
        else:
             self.output_button.setText("...")
        self.output_button.setFixedWidth(40)
        self.output_button.clicked.connect(self.browse_output_file)
        self.saver_combo = QComboBox()
        self.saver_combo.addItems(["NumPy (*.npy)", "GDAL (GeoTIFF)"])

        output_layout.addWidget(QLabel("Output File Path:"), 0, 0)
        output_layout.addWidget(self.output_edit, 0, 1)
        output_layout.addWidget(self.output_button, 0, 2)
        output_layout.addWidget(QLabel("Save Format:"), 1, 0)
        output_layout.addWidget(self.saver_combo, 1, 1, 1, 2)
        output_group.setLayout(output_layout)
        main_layout.addWidget(output_group)

        # --- Validation ---
        validation_group = QGroupBox("Validation")
        validation_layout = QHBoxLayout()
        self.validate_check = QCheckBox("Perform Validation (if Truth Target Path is set)")
        self.validate_check.setChecked(True)
        validation_layout.addWidget(self.validate_check)
        validation_group.setLayout(validation_layout)
        main_layout.addWidget(validation_group)

        # --- Execution Controls ---
        run_layout = QHBoxLayout()
        self.run_button = QPushButton("Run Fusion")
        self.run_button.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; padding: 10px; font-weight: bold; }")
        self.run_button.clicked.connect(self.run_fusion)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False) # Initially hidden
        run_layout.addWidget(self.run_button)
        run_layout.addWidget(self.progress_bar)
        main_layout.addLayout(run_layout)

        # --- Log Output ---
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        main_layout.addWidget(QLabel("Log Output:"))
        main_layout.addWidget(self.log_output)

        # Initial UI setup
        self.update_ui_for_algorithm()

    def browse_file(self, key):
        loader_text = self.loader_combo.currentText()
        if "NumPy" in loader_text:
            filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in loader_text:
            filter_str = "GDAL Raster Files (*.tif *.tiff *.img *.dat);;All Files (*)"
        else:
            filter_str = "All Files (*)"

        filepath, _ = QFileDialog.getOpenFileName(self, f"Select {key} File", "", filter_str)
        if filepath:
            self.path_edits[key].setText(filepath)

    def browse_output_file(self):
        saver_text = self.saver_combo.currentText()
        if "NumPy" in saver_text:
            filter_str = "NumPy Array (*.npy)"
        elif "GDAL" in saver_text:
            filter_str = "GeoTIFF (*.tif)"
        else:
            filter_str = "All Files (*)"

        filepath, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", filter_str)
        if filepath:
            # Ensure correct extension
            if "NumPy" in saver_text and not filepath.lower().endswith(".npy"):
                filepath += ".npy"
            elif "GDAL" in saver_text and not filepath.lower().endswith(".tif"):
                filepath += ".tif"
            self.output_edit.setText(filepath)

    def update_ui_for_algorithm(self):
        algo = self.algo_combo.currentText()
        self.log_output.append(f"Selected Algorithm: {algo}")

        # --- Clear previous parameters ---
        for i in reversed(range(self.params_layout.count())):
            widget = self.params_layout.itemAt(i).widget()
            if widget is not None:
                widget.deleteLater()
        self.current_model_params = {} # Reset stored param widgets

        # --- Show/Hide Input Paths ---
        # Define required paths for each algorithm (using the combined keys)
        req = {
            'STARFM': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'C_t1_pred / C_tp'],
            'ESTARFM': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'F_t2', 'C_t2', 'C_t1_pred / C_tp'],
            'Fit-FC': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'C_t1_pred / C_tp'], # Needs C_t1(tb), C_t2(tp) coarse
            'FSDAF': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'C_t1_pred / C_tp'], # Needs F_t1, C_t1, C_tp
            'STNLFFM': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'C_t1_pred / C_tp'], # Example: Needs F_t0, C_t0, C_t1
            'SFSDAF': ['F_t0 / F_t1 / F_tb', 'C_t0 / C_t1 / C_tb', 'C_t1_pred / C_tp'], # Example: Needs F_t1, C_t1, C_tp
        }
        # Optional paths always visible but marked optional
        opt_paths = ['mask_t0', 'mask_t1', 'mask_t2', 'target']

        required_keys = req.get(algo, [])
        for key, label in self.path_labels.items():
            is_required = key in required_keys
            is_optional = key in opt_paths
            # Special handling for combined labels
            is_visible = any(req_key.startswith(key.split(' ')[0]) for req_key in required_keys) or is_optional

            label.setVisible(is_visible)
            self.path_edits[key].setVisible(is_visible)
            # Find the button associated with this row (assuming layout order)
            button_widget = self.path_edits[key].parent().layout().itemAtPosition(label.parent().layout().getItemPosition(self.path_edits[key].parent().layout().indexOf(label))[0], 2).widget()
            if button_widget: button_widget.setVisible(is_visible)

            # Update label text slightly for clarity
            base_text = label.text().split('(')[0].strip() # Get base text
            if is_required:
                 label.setText(f"{base_text}:")
            elif is_optional:
                 label.setText(f"{base_text} (Optional):")


        # --- Add Algorithm-Specific Parameters ---
        row = 0
        if algo == "STARFM" or algo == "ESTARFM": # ESTARFM uses STARFM params internally
            self.add_param_widget("window_size", "Window Size:", QSpinBox, row, min_val=3, max_val=101, step=2, default=51)
            self.add_param_widget("uncertainty_fine", "Uncertainty Fine:", QDoubleSpinBox, row+1, min_val=0.0, max_val=1.0, step=0.001, decimals=3, default=0.03)
            self.add_param_widget("uncertainty_coarse", "Uncertainty Coarse:", QDoubleSpinBox, row+2, min_val=0.0, max_val=1.0, step=0.001, decimals=3, default=0.03)
            self.add_param_widget("num_classes", "Num Classes (Threshold):", QSpinBox, row+3, min_val=1, max_val=20, step=1, default=5)
        elif algo == "Fit-FC":
            self.add_param_widget("RM_win_size", "Regression Win Size:", QSpinBox, row, min_val=3, max_val=21, step=2, default=3)
            self.add_param_widget("similar_win_size", "Similarity Win Size:", QSpinBox, row+1, min_val=3, max_val=101, step=2, default=51)
            self.add_param_widget("similar_num", "Num Similar Pixels (k):", QSpinBox, row+2, min_val=1, max_val=500, step=1, default=20)
        elif algo == "FSDAF" or algo == "SFSDAF": # Assume similar params for now
            self.add_param_widget("similar_win_size", "Similarity Win Size:", QSpinBox, row, min_val=3, max_val=101, step=2, default=51)
            self.add_param_widget("similar_num", "Num Similar Pixels (k):", QSpinBox, row+1, min_val=1, max_val=500, step=1, default=20)
            # Add other FSDAF/SFSDAF specific params if needed
        elif algo == "STNLFFM":
             self.add_param_widget("neighbor_k", "Num Neighbors (k):", QSpinBox, row, min_val=1, max_val=500, step=1, default=20)
             # Add other STNLFFM specific params (e.g., fitting method, regularization)

    def add_param_widget(self, key, label_text, widget_type, row, min_val=None, max_val=None, step=None, decimals=None, default=None):
        """Helper to add a parameter widget to the layout."""
        label = QLabel(label_text)
        widget = widget_type()
        if min_val is not None: widget.setMinimum(min_val)
        if max_val is not None: widget.setMaximum(max_val)
        if step is not None: widget.setSingleStep(step)
        if decimals is not None: widget.setDecimals(decimals)
        if default is not None: widget.setValue(default)

        self.params_layout.addWidget(label, row, 0)
        self.params_layout.addWidget(widget, row, 1)
        self.current_model_params[key] = widget # Store widget for later retrieval

    def get_parameters(self):
        """Retrieve parameter values from the UI widgets."""
        params = {}
        for key, widget in self.current_model_params.items():
            params[key] = widget.value()
        return params

    def get_paths(self):
        """Retrieve paths from the UI LineEdits."""
        paths = {}
        algo = self.algo_combo.currentText()
        # Map UI keys to model expected keys based on algorithm
        # This needs careful mapping!
        key_map = {
            'STARFM': {'F_t0': 'F_t0 / F_t1 / F_tb', 'C_t0': 'C_t0 / C_t1 / C_tb', 'C_t1': 'C_t1_pred / C_tp', 'mask_t0': 'mask_t0', 'mask_t1': 'mask_t1', 'target': 'target'},
            'ESTARFM': {'F_t0': 'F_t0 / F_t1 / F_tb', 'C_t0': 'C_t0 / C_t1 / C_tb', 'F_t2': 'F_t2', 'C_t2': 'C_t2', 'C_t1': 'C_t1_pred / C_tp', 'mask_t0': 'mask_t0', 'mask_t1': 'mask_t1', 'mask_t2': 'mask_t2', 'target': 'target'},
            'Fit-FC': {'F_tb': 'F_t0 / F_t1 / F_tb', 'C_tb': 'C_t0 / C_t1 / C_tb', 'C_tp': 'C_t1_pred / C_tp', 'mask_ref': 'mask_t0', 'mask_target': 'mask_t1', 'target': 'target'}, # Map FitFC names
            'FSDAF': {'F_t1': 'F_t0 / F_t1 / F_tb', 'C_t1': 'C_t0 / C_t1 / C_tb', 'C_tp': 'C_t1_pred / C_tp', 'mask_t1': 'mask_t0', 'mask_tp': 'mask_t1', 'target': 'target'}, # Map FSDAF names
            'STNLFFM': {'F_t0': 'F_t0 / F_t1 / F_tb', 'C_t0': 'C_t0 / C_t1 / C_tb', 'C_t1': 'C_t1_pred / C_tp', 'mask_t0': 'mask_t0', 'mask_t1': 'mask_t1', 'target': 'target'}, # Example mapping
            'SFSDAF': {'F_t1': 'F_t0 / F_t1 / F_tb', 'C_t1': 'C_t0 / C_t1 / C_tb', 'C_tp': 'C_t1_pred / C_tp', 'mask_t1': 'mask_t0', 'mask_tp': 'mask_t1', 'target': 'target'}, # Example mapping
        }
        current_map = key_map.get(algo, {})
        for model_key, ui_key in current_map.items():
             path = self.path_edits[ui_key].text().strip()
             paths[f"{model_key}_path"] = path if path else None # Store as *_path

        return paths

    def run_fusion(self):
        if self.fusion_thread and self.fusion_thread.isRunning():
            QMessageBox.warning(self, "Busy", "Fusion process is already running.")
            return

        self.log_output.clear()
        self.log_output.append("Starting fusion process...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0) # Indeterminate progress
        self.run_button.setEnabled(False)

        try:
            # --- Get UI Settings ---
            algo_name = self.algo_combo.currentText()
            params = self.get_parameters()
            paths = self.get_paths()
            output_path = self.output_edit.text().strip()
            loader_type = "numpy" if "NumPy" in self.loader_combo.currentText() else "gdal"
            save_type = "numpy" if "NumPy" in self.saver_combo.currentText() else "gdal"
            validate = self.validate_check.isChecked()

            # --- Basic Validation ---
            if not output_path:
                raise ValueError("Output path cannot be empty.")
            # Check required paths (specific to algorithm)
            required_paths_missing = []
            key_map = { # Redefine or access from get_paths logic
                'STARFM': ['F_t0_path', 'C_t0_path', 'C_t1_path'],
                'ESTARFM': ['F_t0_path', 'C_t0_path', 'F_t2_path', 'C_t2_path', 'C_t1_path'],
                'Fit-FC': ['F_tb_path', 'C_tb_path', 'C_tp_path'],
                'FSDAF': ['F_t1_path', 'C_t1_path', 'C_tp_path'],
                'STNLFFM': ['F_t0_path', 'C_t0_path', 'C_t1_path'], # Example
                'SFSDAF': ['F_t1_path', 'C_t1_path', 'C_tp_path'], # Example
            }
            for req_key in key_map.get(algo_name, []):
                if not paths.get(req_key):
                    required_paths_missing.append(req_key.replace('_path',''))
            if required_paths_missing:
                raise ValueError(f"Missing required input paths: {', '.join(required_paths_missing)}")
            if validate and not paths.get('target_path'):
                self.log_output.append("Warning: Validation checked, but no Truth Target Path provided. Skipping validation.")
                validate = False


            # --- Instantiate Model ---
            model = None
            common_args = {'verbose': True} # Pass verbose flag
            if algo_name == "STARFM":
                model = STARFM(**params, **common_args)
            elif algo_name == "ESTARFM":
                model = ESTARFM(**params, **common_args) # Assumes ESTARFM takes STARFM params
            elif algo_name == "Fit-FC":
                model = FitFC(**params, **common_args)
            elif algo_name == "FSDAF":
                model = FSDAF(**params, **common_args)
            elif algo_name == "STNLFFM":
                model = STNLFFM(**params, **common_args)
            elif algo_name == "SFSDAF":
                model = SFSDAF(**params, **common_args)
            else:
                raise ValueError(f"Algorithm {algo_name} not implemented yet.")

            # --- Prepare predict arguments ---
            predict_args = paths.copy() # Start with paths dict
            predict_args['output_path'] = output_path
            predict_args['loader_type'] = loader_type
            predict_args['save_type'] = save_type
            predict_args['validate'] = validate
            # Remove '_path' suffix from keys for the predict method
            predict_args = {k.replace('_path', ''): v for k, v in predict_args.items()}


            # --- Run in Thread ---
            self.fusion_thread = FusionThread(model, predict_args)
            self.fusion_thread.progress_signal.connect(self.update_progress)
            self.fusion_thread.result_signal.connect(self.on_fusion_complete)
            self.fusion_thread.finished_signal.connect(self.on_thread_finished)
            self.fusion_thread.start()

        except ValueError as ve:
            QMessageBox.warning(self, "Input Error", str(ve))
            self.log_output.append(f"Error: {ve}")
            self.progress_bar.setVisible(False)
            self.run_button.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An unexpected error occurred: {e}\n{traceback.format_exc()}")
            self.log_output.append(f"Unexpected Error: {e}")
            self.progress_bar.setVisible(False)
            self.run_button.setEnabled(True)


    def update_progress(self, value, message):
        if value >= 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(value)
        else: # Indeterminate message update
             self.progress_bar.setRange(0, 0) # Keep indeterminate
        if message:
            self.log_output.append(message)

    def on_fusion_complete(self, result_or_exception):
        if isinstance(result_or_exception, Exception):
            error_message = f"Fusion failed: {result_or_exception}\n{traceback.format_exc()}"
            self.log_output.append(error_message)
            QMessageBox.critical(self, "Fusion Error", f"Fusion process failed.\nSee log for details.\nError: {result_or_exception}")
        else:
            self.log_output.append("Fusion process completed successfully.")
            QMessageBox.information(self, "Success", "Fusion process completed successfully!")
        # Progress bar handled by finished signal

    def on_thread_finished(self):
        self.progress_bar.setVisible(False)
        self.run_button.setEnabled(True)
        self.fusion_thread = None # Allow running again

# Need to import builtins to patch print in thread
import builtins

```

**10. Runner Scripts**

*   **`examples/run_fusion_cli.py`**:
    ```python
    # examples/run_fusion_cli.py
    import argparse
    import sys
    import os
    # Add project root to Python path (if needed, depending on how you run it)
    # sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    from spatiotemporal_fusion.models import STARFM, ESTARFM, FitFC, FSDAF # etc.

    def main():
        parser = argparse.ArgumentParser(description="Spatiotemporal Fusion CLI Runner")
        parser.add_argument("algorithm", choices=["STARFM", "ESTARFM", "FitFC", "FSDAF"], help="Fusion algorithm to use") # Add STNLFFM, SFSDAF when ready
        parser.add_argument("--output", required=True, help="Output file path (.npy or .tif)")
        parser.add_argument("--loader", default="numpy", choices=["numpy", "gdal"], help="Input data loader type")
        parser.add_argument("--saver", default="numpy", choices=["numpy", "gdal"], help="Output data save type")
        parser.add_argument("--validate", action="store_true", help="Perform validation if target is provided")
        parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

        # --- Input Paths (add all possible paths needed by any algorithm) ---
        parser.add_argument("--f_t0", help="Path to Fine Ref 1 (STARFM, ESTARFM, FitFC F_tb, FSDAF F_t1)")
        parser.add_argument("--c_t0", help="Path to Coarse Ref 1 (STARFM, ESTARFM, FitFC C_tb, FSDAF C_t1)")
        parser.add_argument("--f_t2", help="Path to Fine Ref 2 (ESTARFM)")
        parser.add_argument("--c_t2", help="Path to Coarse Ref 2 (ESTARFM)")
        parser.add_argument("--c_t1", help="Path to Coarse Target (STARFM C_t1, ESTARFM C_t1, FitFC C_tp, FSDAF C_tp)")
        parser.add_argument("--mask_t0", help="Path to Mask Ref 1 (Optional)")
        parser.add_argument("--mask_t1", help="Path to Mask Target (Optional)")
        parser.add_argument("--mask_t2", help="Path to Mask Ref 2 (Optional, ESTARFM)")
        parser.add_argument("--target", help="Path to Truth Target (Optional, for validation)")

        # --- Algorithm Parameters ---
        # STARFM/ESTARFM
        parser.add_argument("--win_size", type=int, default=51, help="STARFM/ESTARFM window size")
        parser.add_argument("--unc_fine", type=float, default=0.03, help="STARFM/ESTARFM uncertainty fine")
        parser.add_argument("--unc_coarse", type=float, default=0.03, help="STARFM/ESTARFM uncertainty coarse")
        parser.add_argument("--num_classes", type=int, default=5, help="STARFM/ESTARFM num classes")
        # Fit-FC
        parser.add_argument("--rm_win", type=int, default=3, help="Fit-FC regression window size")
        parser.add_argument("--sim_win", type=int, default=51, help="Fit-FC/FSDAF similarity window size")
        parser.add_argument("--sim_k", type=int, default=20, help="Fit-FC/FSDAF num similar pixels (k)")
        # Add params for other algorithms

        args = parser.parse_args()

        # --- Instantiate Model ---
        model = None
        model_params = {}
        paths = {}

        if args.algorithm == "STARFM":
            model_params = {'window_size': args.win_size, 'uncertainty_fine': args.unc_fine, 'uncertainty_coarse': args.unc_coarse, 'num_classes': args.num_classes}
            paths = {'F_t0_path': args.f_t0, 'C_t0_path': args.c_t0, 'C_t1_path': args.c_t1, 'mask_t0_path': args.mask_t0, 'mask_t1_path': args.mask_t1, 'target_path': args.target}
            model = STARFM(**model_params, verbose=args.verbose)
        elif args.algorithm == "ESTARFM":
            model_params = {'window_size': args.win_size, 'uncertainty_fine': args.unc_fine, 'uncertainty_coarse': args.unc_coarse, 'num_classes': args.num_classes}
            paths = {'F_t0_path': args.f_t0, 'C_t0_path': args.c_t0, 'F_t2_path': args.f_t2, 'C_t2_path': args.c_t2, 'C_t1_path': args.c_t1, 'mask_t0_path': args.mask_t0, 'mask_t1_path': args.mask_t1, 'mask_t2_path': args.mask_t2, 'target_path': args.target}
            model = ESTARFM(**model_params, verbose=args.verbose)
        elif args.algorithm == "FitFC":
            model_params = {'RM_win_size': args.rm_win, 'similar_win_size': args.sim_win, 'similar_num': args.sim_k}
            paths = {'F_tb_path': args.f_t0, 'C_tb_path': args.c_t0, 'C_tp_path': args.c_t1, 'mask_ref_path': args.mask_t0, 'mask_target_path': args.mask_t1, 'target_path': args.target}
            model = FitFC(**model_params, verbose=args.verbose) # Assuming FitFC class exists
        elif args.algorithm == "FSDAF":
            model_params = {'similar_win_size': args.sim_win, 'similar_num': args.sim_k}
            paths = {'F_t1_path': args.f_t0, 'C_t1_path': args.c_t0, 'C_tp_path': args.c_t1, 'mask_t1_path': args.mask_t0, 'mask_tp_path': args.mask_t1, 'target_path': args.target}
            model = FSDAF(**model_params, verbose=args.verbose) # Assuming FSDAF class exists
        # Add other algorithms here...
        else:
            print(f"Error: Algorithm '{args.algorithm}' not yet supported by CLI.")
            sys.exit(1)

        # Remove None paths
        paths = {k: v for k, v in paths.items() if v is not None}

        # --- Run Prediction ---
        try:
            model.predict(
                output_path=args.output,
                save_type=args.saver,
                loader_type=args.loader,
                validate=args.validate,
                **paths # Pass paths dictionary
            )
            print(f"{args.algorithm} finished successfully.")
        except Exception as e:
            print(f"Error during {args.algorithm} execution: {e}")
            print(traceback.format_exc())
            sys.exit(1)

    if __name__ == "__main__":
        main()
    ```
*   **`examples/run_fusion_gui.py`**:
    ```python
    # examples/run_fusion_gui.py
    import sys
    from PyQt6.QtWidgets import QApplication
    # Add project root to Python path if necessary
    # import os
    # sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    from spatiotemporal_fusion.gui.main_window import FusionApp

    def main():
        app = QApplication(sys.argv)
        # Optional: Apply a style
        # app.setStyle('Fusion')
        window = FusionApp()
        window.show()
        sys.exit(app.exec())

    if __name__ == '__main__':
        main()
    ```

**11. `requirements.txt`**

```
numpy
numba>=0.57 # Ensure recent version for CUDA features
scikit-image
sewar>=0.4.5 # Or later
PyQt6>=6.4 # Or PyQt5
# Optional: gdal (installation can be complex, often via conda)
# gdal>=3.0
```

**12. `README.md` (Basic)**

```markdown
# Spatiotemporal Fusion Library (CUDA Accelerated)

Python library for performing spatiotemporal fusion using various algorithms accelerated with Numba CUDA.

## Features

*   Supports STARFM, ESTARFM, Fit-FC, FSDAF (STNLFFM, SFSDAF conceptual).
*   CUDA acceleration using Numba for high performance.
*   Modular design.
*   Flexible data loading (NumPy arrays or GDAL-compatible rasters).
*   Optional validation against ground truth.
*   Command-line interface (`examples/run_fusion_cli.py`).
*   Graphical User Interface (`examples/run_fusion_gui.py`).

## Installation

1.  **CUDA Toolkit:** Ensure you have a compatible NVIDIA driver and CUDA Toolkit installed.
2.  **Python Environment:** Create a virtual environment (recommended).
3.  **Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *   **GDAL (Optional):** Installing GDAL can be tricky. Using Conda is often easiest:
        ```bash
        conda install gdal -c conda-forge
        ```
4.  **(Optional) Install the package:**
    ```bash
    pip install .
    ```

## Usage

### Command Line

See `examples/run_fusion_cli.py --help` for arguments.

Example:
```bash
python examples/run_fusion_cli.py STARFM \
    --f_t0 path/to/fine_t0.npy \
    --c_t0 path/to/coarse_t0.npy \
    --c_t1 path/to/coarse_t1.npy \
    --output path/to/prediction.npy \
    --validate --target path/to/truth_t1.npy \
    --mask_t0 path/to/mask_t0.npy \
    --mask_t1 path/to/mask_t1.npy \
    --loader numpy --saver numpy \
    --win_size 51 --unc_fine 0.03 --unc_coarse 0.03 --num_classes 5
```

### Graphical User Interface

Run the GUI application:
```bash
python examples/run_fusion_gui.py
```
Fill in the paths and parameters in the GUI and click "Run Fusion".

## Notes

*   STNLFFM and SFSDAF CUDA implementations are conceptual outlines and require further development based on specific algorithm details.
*   Performance depends heavily on GPU hardware, data size, and algorithm parameters.
*   Ensure Numba CUDA is correctly configured for your system.

```

**Final Steps:**

1.  **Create Folders:** Create the directory structure outlined above.
2.  **Save Code:** Save each code block into its corresponding file path.
3.  **Implement Missing Kernels:** Fill in the actual CUDA kernel logic in `starfm_cuda.py`, `estarfm_cuda.py`, `fitfc_cuda.py`, `fsdaf_cuda.py`, etc., based on the previous optimized versions or conceptual outlines. Pay close attention to constants for `local.array`/`shared.array`.
4.  **Refine Conceptual Kernels:** Develop the STNLFFM and SFSDAF kernels based on their specific algorithms.
5.  **Implement Model Classes:** Create the `models/estarfm.py`, `models/fitfc.py`, etc., inheriting from `BaseModel` and calling the correct core functions.
6.  **Test Thoroughly:** Test each algorithm via the CLI and GUI with sample data. Verify accuracy against reference implementations or expected results. Debug CUDA kernels carefully.
7.  **GUI Polish:** Add icons, potentially use stylesheets (QSS) to improve the GUI appearance. Add more robust error handling and user feedback.

This comprehensive structure provides a solid foundation for your high-performance, user-friendly spatiotemporal fusion library. Remember that implementing and debugging the CUDA kernels, especially for the more complex algorithms like FSDAF, STNLFFM, and SFSDAF, will be the most time-consuming part.