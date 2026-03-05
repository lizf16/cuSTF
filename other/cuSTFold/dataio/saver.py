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