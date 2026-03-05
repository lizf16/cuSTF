# cuSTFold/dataio/loader.py
# Description: Functions for loading input image data from various sources.
# 说明: 用于从不同来源加载输入影像数据的功能函数。

import os
import numpy as np
import warnings

# Attempt to import GDAL, warn if unavailable.
# 尝试导入 GDAL，如果不可用则发出警告。
try:
    from osgeo import gdal, osr
    GDAL_AVAILABLE = True
    gdal.UseExceptions() # Make GDAL raise exceptions on error
except ImportError:
    GDAL_AVAILABLE = False
    gdal = None
    osr = None
    warnings.warn("GDAL Python bindings not found. GDAL I/O operations will be disabled.")

def load_numpy(filepath):
    """
    Loads data from a .npy file.
    从 .npy 文件加载数据。

    Args:
        filepath (str): Path to the .npy file. 文件路径。

    Returns:
        np.ndarray: Loaded numpy array. 加载的 numpy 数组。

    Raises:
        FileNotFoundError: If the file does not exist. 如果文件不存在。
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"NumPy file not found: {filepath}")
    return np.load(filepath)

def load_gdal(filepath):
    """
    Loads data from a GDAL-compatible raster file (e.g., GeoTIFF).
    从 GDAL 兼容的光栅文件（例如 GeoTIFF）加载数据。

    Args:
        filepath (str): Path to the raster file. 光栅文件路径。

    Returns:
        tuple: (np.ndarray, dict)
            - data: Loaded data as a numpy array (bands, rows, cols). 加载的数据 (波段, 行, 列)。
            - profile: Dictionary containing raster metadata (driver, height, width, count, dtype, crs, transform, nodata). 包含光栅元数据（驱动、高、宽、波段数、数据类型、坐标系、变换、nodata）的字典。

    Raises:
        ImportError: If GDAL is not available. 如果 GDAL 不可用。
        FileNotFoundError: If the file does not exist. 如果文件不存在。
        IOError: If GDAL fails to open the file. 如果 GDAL 打开文件失败。
    """
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available, cannot load GDAL file.")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"GDAL file not found: {filepath}")

    dataset = gdal.Open(filepath, gdal.GA_ReadOnly)
    if dataset is None:
        raise IOError(f"Could not open GDAL file with GDAL: {filepath}")

    data = dataset.ReadAsArray() # Reads as (bands, rows, cols) by default

    # Attempt to retrieve profile information safely
    profile = {}
    try:
        profile['driver'] = dataset.GetDriver().ShortName if dataset.GetDriver() else 'GTiff'
        profile['height'] = dataset.RasterYSize
        profile['width'] = dataset.RasterXSize
        profile['count'] = dataset.RasterCount
        if profile['count'] > 0: # Ensure there's at least one band
             band1 = dataset.GetRasterBand(1)
             profile['dtype'] = gdal.GetDataTypeName(band1.DataType)
             profile['nodata'] = band1.GetNoDataValue() # Get nodata from band 1
             # Check if nodata is NaN (common issue)
             if profile['nodata'] is not None and np.isnan(profile['nodata']):
                 warnings.warn(f"GDAL NoData value is NaN in {filepath}. Setting profile nodata to None.")
                 profile['nodata'] = None # Store as None if NaN
        else:
             profile['dtype'] = None
             profile['nodata'] = None

        profile['crs'] = dataset.GetProjection()
        profile['transform'] = dataset.GetGeoTransform()

    except Exception as e:
        warnings.warn(f"Could not retrieve full GDAL profile for {filepath}: {e}. Using minimal profile.")
        # Ensure basic dimensions are present even if other parts fail
        profile['height'] = dataset.RasterYSize
        profile['width'] = dataset.RasterXSize
        profile['count'] = dataset.RasterCount
        if 'dtype' not in profile: profile['dtype'] = None
        if 'crs' not in profile: profile['crs'] = None
        if 'transform' not in profile: profile['transform'] = None
        if 'nodata' not in profile: profile['nodata'] = None


    dataset = None # Close dataset
    return data, profile

def load_image(filepath, loader_type='numpy'):
    """
    Loads a single image using the specified loader type ('numpy' or 'gdal').
    使用指定的加载器类型（'numpy' 或 'gdal'）加载单个影像。

    Args:
        filepath (str): Path to the image file. 影像文件路径。
        loader_type (str): 'numpy' or 'gdal'. 加载器类型。

    Returns:
        tuple: (np.ndarray, dict or None)
            - data: Loaded data as numpy array (C, H, W). 加载的数据 (通道, 高, 宽)。
            - profile: Metadata profile (dict) if loaded with GDAL, else None. 如果使用 GDAL 加载，则为元数据配置文件 (字典)，否则为 None。

    Raises:
        ValueError: If data dimensions are invalid or loader_type is unsupported. 如果数据维度无效或加载器类型不受支持。
        FileNotFoundError, IOError, ImportError: Propagated from specific loaders. 从特定加载器传播。
    """
    print(f"\tLoading image: {filepath} (Type: {loader_type})")
    profile = None # Default for numpy
    if loader_type.lower() == 'numpy':
        data = load_numpy(filepath)
    elif loader_type.lower() == 'gdal':
        data, profile = load_gdal(filepath)
    else:
        raise ValueError(f"Unsupported loader_type: {loader_type}. Choose 'numpy' or 'gdal'.")

    # --- Data Validation and Formatting ---
    if data is None:
        raise ValueError(f"Failed to load data from {filepath}.")

    # Ensure data is at least 3D (add band dimension if 2D)
    if data.ndim == 2:
        print(f"\tINFO: Loaded 2D data {data.shape}, adding channel dimension -> (1, H, W).")
        data = data[np.newaxis, :, :]
    elif data.ndim != 3:
        raise ValueError(f"Loaded data from {filepath} has unexpected dimensions: {data.shape}. Expected 2D or 3D.")

    # Ensure data is C, H, W format (most common for processing)
    # Heuristic: If first dim is largest, assume it's HWC and transpose.
    if data.shape[0] > data.shape[1] and data.shape[0] > data.shape[2] and data.shape[1] > 1 and data.shape[2] > 1:
        warnings.warn(f"Loaded data shape {data.shape} suggests HWC format. Transposing to CHW.")
        data = np.transpose(data, (2, 0, 1))
    elif data.shape[1] < 1 or data.shape[2] < 1: # Check for valid H, W
         raise ValueError(f"Loaded data from {filepath} has invalid spatial dimensions: {data.shape}")

    # Ensure data is contiguous in memory for performance
    if not data.flags['C_CONTIGUOUS']:
        data = np.ascontiguousarray(data)

    return data, profile


def load_fusion_inputs(paths_dict, loader_type='numpy'):
    """
    Loads all necessary input images defined in a dictionary of paths.
    加载路径字典中定义的所有必需输入影像。

    Args:
        paths_dict (dict): Dictionary where keys are logical input names (e.g., 'F_t0', 'mask')
                           and values are file paths (or None for optional inputs).
                           键是逻辑输入名称（例如 'F_t0', 'mask'），值是文件路径（对于可选输入可以是 None）的字典。
        loader_type (str): 'numpy' or 'gdal'. 加载器类型。

    Returns:
        dict: Dictionary containing loaded numpy arrays keyed by logical name.
              Includes a 'profiles' sub-dictionary if loader_type is 'gdal'.
              包含按逻辑名称键入的已加载 numpy 数组的字典。如果 loader_type 是 'gdal'，则包含 'profiles' 子字典。
    """
    loaded_data = {'profiles': {}}
    print(f"INFO: Loading fusion inputs (Loader: {loader_type})...")
    for key, path in paths_dict.items():
        if path is None: # Allow optional inputs defined as None
            loaded_data[key] = None
            print(f"\tSkipping optional input: {key}")
            continue
        if not isinstance(path, str) or not path:
             raise ValueError(f"Invalid path provided for key '{key}': {path}")

        try:
            # Load masks always as numpy for boolean ops, others as specified
            load_as = 'numpy' if 'mask' in key.lower() else loader_type
            data, profile = load_image(path, load_as)

            # Special handling for masks: ensure boolean, ensure HW format
            if 'mask' in key.lower():
                if data.shape[0] > 1: # If multiple "bands" in mask file, take intersection
                    print(f"\tINFO: Mask '{key}' has multiple channels ({data.shape[0]}), taking intersection (np.all).")
                    data = np.all(data, axis=0, keepdims=True) # Keep as (1, H, W) initially
                data = data.astype(bool) # Ensure boolean type

            loaded_data[key] = data
            if profile:
                loaded_data['profiles'][key] = profile

        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            raise # Re-raise critical errors
        except (ValueError, IOError, ImportError) as e:
            print(f"ERROR: Failed to load or process input '{key}' from {path}: {e}")
            raise # Re-raise critical errors
        except Exception as e:
            print(f"ERROR: Unexpected error loading input '{key}' from {path}: {e}")
            raise # Re-raise critical errors

    print("INFO: Finished loading fusion inputs.")
    return loaded_data
