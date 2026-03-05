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
