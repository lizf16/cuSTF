# spatiotemporal_fusion/config.py
import numpy as np
import numba as nb
import numba.cuda
import os

# --- General ---
T_FLOAT = np.float32
# BASE_PATH = "/dataSSD/ss/DF_Datasets" # Linux example
BASE_PATH = os.environ.get("STF_DATA_PATH", "F:/DF_Datasets") # Windows example, allow override via environment variable
CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"] # Default channel names
IMG_NODATA = -9999.0 # Use a float nodata value

# --- Data Scaling (Assume input is [-1, 1]) ---
SCALE_FACTOR_ADD = 1.0
SCALE_FACTOR_MUL = 0.5
INTERNAL_MAX_VAL = 1.0 # Max value after scaling to [0, 1]
INTERNAL_MIN_VAL = 0.0 # Min value after scaling to [0, 1]

# --- Algorithm Names & Output Dirs ---
ALGORITHM_NAME_STARFM = "STARFM_Optimized_v2"
PREDS_DIR_STARFM = "pred_starfm"
ALGORITHM_NAME_ESTARFM = "ESTARFM_Optimized_v2"
PREDS_DIR_ESTARFM = "pred_estarfm"
ALGORITHM_NAME_FITFC = "FitFC_Optimized_v3"
PREDS_DIR_FITFC = "pred_fitfc"
ALGORITHM_NAME_FSDAF = "FSDAF_Optimized_v2"
PREDS_DIR_FSDAF = "pred_fsdaf"
ALGORITHM_NAME_STNLFFM = "STNLFFM_Optimized_v1"
PREDS_DIR_STNLFFM = "pred_stnlffm"
ALGORITHM_NAME_SFSDAF = "SFSDAF_Optimized_v1"
PREDS_DIR_SFSDAF = "pred_sfsdaf"

# --- Default Algorithm Parameters ---
# STARFM / ESTARFM Core
STARFM_WINDOW_SIZE = 51
STARFM_UNCERTAINTY_FINE_RES = 0.03
STARFM_UNCERTAINTY_COARSE_RES = 0.03
STARFM_NUM_CLASSES = 5
# ESTARFM Specific
ESTARFM_MIN_PIXEL = 5 # Minimum similar pixels for main calc

# Fit-FC
FITFC_RM_WIN_SIZE = 3
FITFC_SIMILAR_WIN_SIZE = 51
FITFC_SIMILAR_NUM = 20

# FSDAF / SFSDAF
FSDAF_SIMILAR_WIN_SIZE = 51
FSDAF_SIMILAR_NUM = 20

# STNLFFM
STNLFFM_SIMILAR_WIN_SIZE = 21 # Example smaller window
STNLFFM_SIMILAR_NUM = 20

# --- Derived Constants (Used by Kernels/Models) ---
# STARFM / ESTARFM
STARFM_MID_IDX = STARFM_WINDOW_SIZE // 2
STARFM_SPEC_UNCERTAINTY = T_FLOAT(np.sqrt(STARFM_UNCERTAINTY_FINE_RES ** 2 + STARFM_UNCERTAINTY_COARSE_RES ** 2))
STARFM_TEMP_UNCERTAINTY = T_FLOAT(np.sqrt(2 * STARFM_UNCERTAINTY_COARSE_RES ** 2))
# Fit-FC
FITFC_RM_WIN_MID = FITFC_RM_WIN_SIZE // 2
FITFC_SIMILAR_WIN_MID = FITFC_SIMILAR_WIN_SIZE // 2
# FSDAF / SFSDAF
FSDAF_SIMILAR_WIN_MID = FSDAF_SIMILAR_WIN_SIZE // 2
# STNLFFM
STNLFFM_SIMILAR_WIN_MID = STNLFFM_SIMILAR_WIN_SIZE // 2

# --- CUDA Config ---
CUDA_BLOCK_DIM_XY_8 = 8
CUDA_BLOCK_DIM_XY_16 = 16
CUDA_BLOCK_DIM_XY_32 = 32
CUDA_BLOCK_DIM_Z = 1

# --- Helper Functions ---
def clear_cuda_cache():
    """Clears Numba CUDA context memory and cache."""
    try:
        nb.cuda.current_context().deallocations.clear()
        nb.cuda.current_context().reset()
        print("CUDA context reset and deallocations cleared.")
    except Exception as e:
        print(f"Could not clear CUDA cache: {e}")

def get_predictions_dir(algorithm_name):
    """Gets the prediction directory based on algorithm name."""
    if "STARFM" in algorithm_name: return PREDS_DIR_STARFM
    if "ESTARFM" in algorithm_name: return PREDS_DIR_ESTARFM
    if "FitFC" in algorithm_name: return PREDS_DIR_FITFC
    if "FSDAF" in algorithm_name: return PREDS_DIR_FSDAF
    if "STNLFFM" in algorithm_name: return PREDS_DIR_STNLFFM
    if "SFSDAF" in algorithm_name: return PREDS_DIR_SFSDAF
    return "pred_unknown" # Default