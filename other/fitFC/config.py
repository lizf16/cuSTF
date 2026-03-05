# config.py
import numpy as np
import numba as nb

# --- General ---
T_FLOAT = np.float32
# BASE_PATH = "/dataSSD/ss/DF_Datasets"
BASE_PATH = "F:/DF_Datasets" # Example Windows path
CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"] # Assuming 6 bands
IMG_NODATA = -9999 # Define a nodata value if applicable

# --- Data Scaling ---
# Input data assumed to be in [-1, 1] range from np.load
# We will scale it to [0, 1] for internal processing
SCALE_FACTOR_ADD = 1.0
SCALE_FACTOR_MUL = 0.5

# --- Fit-FC Specific ---
ALGORITHM_NAME_FITFC = "FitFC_Optimized_v3" # New version name
PREDS_DIR_FITFC = "pred_optimized_fitfc"

# Default Fit-FC Parameters (can be overridden per dataset)
# Regression model window size (coarse) - MUST BE ODD and >= 3
RM_WIN_SIZE = 3
# Similarity search window size (fine) - MUST BE ODD
SIMILAR_WIN_SIZE = 51
# Number of similar pixels to find (k)
SIMILAR_NUM = 20 # MaxNum in the original CUDA attempt was 200? Let's use the value from fit_fc_acc.py main block
# SCALE_FACTOR will be determined per dataset in the runner

# Derived Fit-FC constants
RM_WIN_MID = RM_WIN_SIZE // 2
SIMILAR_WIN_MID = SIMILAR_WIN_SIZE // 2

# Internal value range after scaling [0, 1]
INTERNAL_MAX_VAL = 1.0
INTERNAL_MIN_VAL = 0.0

# --- CUDA Config (General, can be shared or specific) ---
# Block dims for different kernels
CUDA_BLOCK_DIM_XY_8 = 8   # For regression kernel (small window)
CUDA_BLOCK_DIM_XY_16 = 16 # For similarity/main kernel (larger window)
CUDA_BLOCK_DIM_Z = 1

# Helper function to clear CUDA cache
def clear_cuda_cache():
    try:
        nb.cuda.current_context().deallocations.clear()
        nb.cuda.current_context().reset()
        print("CUDA context reset and deallocations cleared.")
    except Exception as e:
        print(f"Could not clear CUDA cache: {e}")