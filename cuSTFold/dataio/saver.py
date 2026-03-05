# cuSTFold/dataio/saver.py
# Description: Functions for saving prediction results.
# 说明: 用于保存预测结果的功能函数。

import os
import numpy as np
import warnings

# Attempt to import GDAL
# 尝试导入 GDAL
try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
    gdal.UseExceptions()
except ImportError:
    GDAL_AVAILABLE = False
    gdal = None
    warnings.warn("GDAL Python bindings not found. GDAL saving operations will be disabled.")

def save_numpy(filepath, data):
    """
    Saves numpy array data to a .npy file.
    将 numpy 数组数据保存到 .npy 文件。

    Args:
        filepath (str): Path to the output .npy file. 输出 .npy 文件路径。
        data (np.ndarray): Data array to save. 要保存的数据数组。
    """
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        print(f"\tSaving NumPy file: {filepath} (Shape: {data.shape}, Dtype: {data.dtype})")
        np.save(filepath, data)
    except Exception as e:
        print(f"ERROR: Failed to save NumPy file {filepath}: {e}")
        raise # Re-raise error

def save_gdal(filepath, data, profile):
    """
    Saves numpy array data to a GDAL-compatible raster file (typically GeoTIFF) using a profile.
    使用配置文件将 numpy 数组数据保存到 GDAL 兼容的光栅文件（通常是 GeoTIFF）。

    Args:
        filepath (str): Path to the output raster file. 输出光栅文件路径。
        data (np.ndarray): Data array to save (expected C, H, W). 要保存的数据数组（期望 C, H, W）。
        profile (dict): GDAL metadata profile dictionary. GDAL 元数据配置文件字典。

    Raises:
        ImportError: If GDAL is not available. 如果 GDAL 不可用。
        ValueError: If profile is missing or data dimensions are incorrect. 如果配置文件丢失或数据维度不正确。
        IOError: If GDAL fails to create or write the file. 如果 GDAL 创建或写入文件失败。
    """
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available, cannot save GDAL file.")
    if profile is None:
        raise ValueError("GDAL profile (metadata) is required for saving GeoTIFF.")
    if not isinstance(profile, dict):
         raise ValueError("GDAL profile must be a dictionary.")

    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        print(f"\tSaving GDAL file: {filepath} (Shape: {data.shape}, Dtype: {data.dtype})")

        # --- Validate input data shape ---
        if data.ndim == 2: # Handle single band case by adding dimension
            data = data[np.newaxis, :, :]
        elif data.ndim != 3:
            raise ValueError(f"Data must be 2D (H, W) or 3D (C, H, W) for GDAL saving. Got shape: {data.shape}")

        bands, rows, cols = data.shape

        # --- Determine GDAL data type ---
        numpy_dtype = data.dtype
        gdal_dtype = None
        # Mapping from numpy dtype to GDAL GDT constants
        dtype_mapping = {
            np.dtype(np.float64): gdal.GDT_Float64, np.dtype(np.float32): gdal.GDT_Float32,
            np.dtype(np.uint16): gdal.GDT_UInt16, np.dtype(np.int16): gdal.GDT_Int16,
            np.dtype(np.uint8): gdal.GDT_Byte, np.dtype(np.int32): gdal.GDT_Int32,
            np.dtype(np.uint32): gdal.GDT_UInt32, np.dtype(np.int8): gdal.GDT_Byte # GDAL has no Int8, use Byte
            # Add more mappings if needed (e.g., complex types)
        }
        gdal_dtype = dtype_mapping.get(numpy_dtype)

        if gdal_dtype is None:
            warnings.warn(f"Data type {numpy_dtype} not explicitly mapped to GDAL type. Attempting to save as Float32.")
            gdal_dtype = gdal.GDT_Float32
            data = data.astype(np.float32) # Convert data if type not directly supported

        # --- Update profile with actual data dimensions ---
        profile['height'] = rows
        profile['width'] = cols
        profile['count'] = bands
        # profile['dtype'] = gdal.GetDataTypeName(gdal_dtype) # Store GDAL name if needed

        # --- Create GDAL Dataset ---
        driver_name = profile.get('driver', 'GTiff') # Default to GeoTIFF
        driver = gdal.GetDriverByName(driver_name)
        if driver is None:
            raise ValueError(f"GDAL driver '{driver_name}' not found.")

        # GDAL Create options (common for GeoTIFF)
        create_options = ['COMPRESS=LZW', 'TILED=YES', 'BIGTIFF=IF_SAFER']

        dataset = driver.Create(filepath, cols, rows, bands, gdal_dtype, options=create_options)
        if dataset is None:
            raise IOError(f"Could not create GDAL dataset file: {filepath}")

        # --- Set Georeferencing and Metadata ---
        if profile.get('crs') not in [None, '']:
            dataset.SetProjection(profile['crs'])
        if profile.get('transform') not in [None, ()]: # Check for empty tuple too
            dataset.SetGeoTransform(profile['transform'])

        nodata_val = profile.get('nodata')

        # --- Write Raster Bands ---
        for i in range(bands):
            band_index = i + 1
            band = dataset.GetRasterBand(band_index)
            if band is None:
                 warnings.warn(f"Could not get band {band_index} for writing.")
                 continue

            # Write array data for the current band
            band.WriteArray(data[i, :, :])

            # Set NoData value if provided and valid
            if nodata_val is not None:
                try:
                    # GDAL expects float/double for NoData, even for integer types sometimes
                    band.SetNoDataValue(float(nodata_val))
                except Exception as e:
                    warnings.warn(f"Could not set NoData value {nodata_val} for band {band_index}: {e}")

            band.FlushCache() # Recommended after writing each band

        dataset.FlushCache() # Final flush to ensure all data is written
        dataset = None # Close dataset by dereferencing

    except ImportError: # Catch GDAL import error specifically
        raise
    except Exception as e:
        print(f"ERROR: Failed to save GDAL file {filepath}: {e}")
        # Clean up partially created file if it exists? Difficult to do reliably.
        raise # Re-raise error


def save_prediction(filepath, data, save_type='numpy', profile=None):
    """
    Saves prediction result using the specified format ('numpy' or 'gdal').
    使用指定的格式（'numpy' 或 'gdal'）保存预测结果。

    Args:
        filepath (str): Path to the output file. 输出文件路径。
        data (np.ndarray): Prediction data array (expected C, H, W). 预测数据数组（期望 C, H, W）。
        save_type (str): 'numpy' or 'gdal'. 保存类型。
        profile (dict, optional): GDAL metadata profile, required if save_type is 'gdal'.
                                  GDAL 元数据配置文件，如果 save_type 是 'gdal' 则必需。
    """
    print(f"INFO: Saving prediction to: {filepath} (Format: {save_type})")
    if save_type.lower() == 'numpy':
        save_numpy(filepath, data)
    elif save_type.lower() == 'gdal':
        save_gdal(filepath, data, profile) # Requires profile
    else:
        raise ValueError(f"Unsupported save_type: {save_type}. Choose 'numpy' or 'gdal'.")