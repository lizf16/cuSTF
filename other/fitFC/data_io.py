# data_io.py
import os
import numpy as np
import config as cfg

# Try importing GDAL, handle if not installed
try:
    from osgeo import gdal, osr
    GDAL_AVAILABLE = True
    # Ensure GDAL exceptions are raised
    gdal.UseExceptions()
    print("GDAL imported successfully.")
except ImportError:
    GDAL_AVAILABLE = False
    print("WARNING: GDAL Python bindings not found. GDAL I/O will not be available.")
    gdal = None # Define gdal as None if import fails
    osr = None

def load_numpy(filepath):
    """Loads data from a .npy file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    print(f"\tLoading NumPy file: {filepath}")
    return np.load(filepath).astype(cfg.T_FLOAT)

def save_numpy(filepath, data):
    """Saves data to a .npy file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    print(f"\tSaving NumPy file: {filepath}")
    np.save(filepath, data.astype(cfg.T_FLOAT)) # Ensure saving as correct type

def load_gdal(filepath):
    """Loads data from a GDAL-compatible raster file."""
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available.")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    print(f"\tLoading GDAL file: {filepath}")
    dataset = gdal.Open(filepath, gdal.GA_ReadOnly)
    if dataset is None:
        raise IOError(f"Could not open GDAL file: {filepath}")

    projection = dataset.GetProjection()
    geotransform = dataset.GetGeoTransform()
    rows = dataset.RasterYSize
    cols = dataset.RasterXSize
    bands = dataset.RasterCount

    # Check data type (optional, adapt as needed)
    # band1 = dataset.GetRasterBand(1)
    # gdal_dtype = band1.DataType
    # np_dtype = gdal.GetDataTypeName(gdal_dtype) # Can map to numpy type if needed

    data = dataset.ReadAsArray().astype(cfg.T_FLOAT) # Read all bands

    # Handle 2D case (single band) -> promote to 3D (1, rows, cols)
    if data.ndim == 2:
        data = data[np.newaxis, :, :]

    dataset = None # Close dataset

    return data, projection, geotransform

def save_gdal(filepath, data, projection, geotransform):
    """Saves data to a GeoTIFF file using GDAL."""
    if not GDAL_AVAILABLE:
        raise ImportError("GDAL is not available.")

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

    # Map numpy dtype to GDAL dtype (only Float32 needed here)
    if data.dtype == np.float32:
        gdal_dtype = gdal.GDT_Float32
    # Add other mappings if needed (e.g., np.int16 -> gdal.GDT_Int16)
    else:
        # Defaulting to Float32, or raise error
        print(f"Warning: Data type {data.dtype} not explicitly mapped. Saving as Float32.")
        gdal_dtype = gdal.GDT_Float32
        data = data.astype(np.float32)

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(filepath, cols, rows, bands, gdal_dtype, options=['COMPRESS=LZW', 'TILED=YES'])

    if dataset is None:
        raise IOError(f"Could not create GDAL file: {filepath}")

    dataset.SetProjection(projection)
    dataset.SetGeoTransform(geotransform)

    # Set NoData value if needed (assuming nodata applies to all bands)
    # Here we assume cfg.IMG_NODATA is the value AFTER scaling, if used.
    # If nodata is complex, handle it band-wise.
    nodata_val = cfg.IMG_NODATA # Or derive from input if needed
    for i in range(bands):
        band = dataset.GetRasterBand(i + 1)
        band.WriteArray(data[i, :, :])
        if nodata_val is not None:
           band.SetNoDataValue(float(nodata_val)) # GDAL expects float for NoData
        band.FlushCache()

    dataset.FlushCache() # Write to disk
    dataset = None # Close dataset