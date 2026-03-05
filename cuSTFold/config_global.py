# spatiotemporal_fusion/config_global.py
# Description: Global configuration settings for the fusion framework.
# 说明: 融合框架的全局配置设置。
import os
import numpy as np
import numba as nb
import numba.cuda

# --- File System Paths ---
BASE_PATH = os.environ.get("STF_DATA_PATH", "F:/DF_Datasets")
PREDICTIONS_BASE_DIR = "predictions"

# --- Default Data Handling ---
T_FLOAT = np.float32
IMG_NODATA = -99.0
SCALE_FACTOR_ADD = 0.0
SCALE_FACTOR_MUL = 1.0
INTERNAL_MIN_VAL = 0.0
INTERNAL_MAX_VAL = 1.0
DEFAULT_CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"]
# *** ADD Constant for Max Channels ***
# Maximum number of channels supported by local arrays in kernels.
# 内核中本地数组支持的最大通道数。
MAX_CHANNELS = 6 # Adjust if you expect more channels

# --- Algorithm Names & Output Dirs ---
# (Keep these as before)
ALGORITHM_NAME_STARFM = "STARFM_Optimized_v3"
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


# --- Default Algorithm Parameters (Ensure ALL needed constants are here) ---

# STARFM / ESTARFM Core
STARFM_WINDOW_SIZE = 51
STARFM_UNCERTAINTY_FINE_RES = 0.03
STARFM_UNCERTAINTY_COARSE_RES = 0.03
STARFM_NUM_CLASSES = 5 # <<<--- *** ADDED THIS LINE ***

# ESTARFM Specific
ESTARFM_MIN_PIXEL = 5
ESTARFM_WINDOW_SIZE = 51
ESTARFM_NUM_CLASSES = 4 # <<<--- *** ADDED THIS LINE ***

# Fit-FC
FITFC_RM_WIN_SIZE = 3
FITFC_SIMILAR_WIN_SIZE = 51
FITFC_SIMILAR_NUM = 20

# FSDAF / SFSDAF
FSDAF_SIMILAR_WIN_SIZE = 51
FSDAF_SIMILAR_NUM = 20

# STNLFFM
STNLFFM_SIMILAR_WIN_SIZE = 21
STNLFFM_SIMILAR_NUM = 20

# --- Derived Constants (Calculated from above) ---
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

# --- CUDA Configuration ---
# Default CUDA block dimensions (can be overridden by specific algorithms).
# 默认 CUDA 块维度 (可被特定算法覆盖)。
CUDA_BLOCK_DIM_X = 32
CUDA_BLOCK_DIM_Y = 32
CUDA_BLOCK_DIM_XY = 32
CUDA_BLOCK_DIM_XY_8 = 8
CUDA_BLOCK_DIM_XY_16 = 16
CUDA_BLOCK_DIM_XY_32 = 32
CUDA_BLOCK_DIM_Z = 1

# --- Helper Functions ---
def clear_cuda_cache():
    try:
        if nb.cuda.is_available():
            nb.cuda.current_context().deallocations.clear()
            nb.cuda.current_context().reset()
            print("INFO: CUDA context reset and deallocations cleared.")
        else:
            print("INFO: CUDA not available, skipping cache clear.")
    except Exception as e:
        print(f"WARNING: Could not clear CUDA cache: {e}")

def get_predictions_dir(algorithm_name):
    # Use the constants defined above
    if "STARFM" in algorithm_name.upper():
        return PREDS_DIR_STARFM
    if "ESTARFM" in algorithm_name.upper():
        return PREDS_DIR_ESTARFM
    if "FitFC" in algorithm_name.upper():
        return PREDS_DIR_FITFC
    if "FSDAF" in algorithm_name.upper():
        return PREDS_DIR_FSDAF
    if "STNLFFM" in algorithm_name.upper():
        return PREDS_DIR_STNLFFM
    if "SFSDAF" in algorithm_name.upper():
        return PREDS_DIR_SFSDAF
    return "pred_unknown"