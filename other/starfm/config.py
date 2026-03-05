# config.py
import numpy as np
import numba as nb
import numba.cuda

# Basic Parameters
WINDOW_SIZE = 51
LOG_WEIGHT = True  # Note: Original code had this but didn't seem to use it in the kernel logic? Check usage if needed.
IMG_NODATA = -99
NUM_CLASSES = 5  # For similarity threshold calculation
UNCERTAINTY_FINE_RES = 0.03
UNCERTAINTY_COARSE_RES = 0.03

# Data Paths & Naming
# BASE_PATH = "/dataSSD/ss/DF_Datasets"
BASE_PATH = "F:/DF_Datasets" # Example Windows path
PREDS_DIR = "pred_optimized" # Store optimized results separately
ALGORITHM_NAME = "STARFM_v2_Optimized"
CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"]

# Data Types and Derived Values
T_FLOAT = np.float32
MID_IDX = WINDOW_SIZE // 2
SPEC_UNCERTAINTY = T_FLOAT(np.sqrt(UNCERTAINTY_FINE_RES ** 2 + UNCERTAINTY_COARSE_RES ** 2))
TEMP_UNCERTAINTY = T_FLOAT(np.sqrt(2 * UNCERTAINTY_COARSE_RES ** 2))

# Preprocessing factors (adjust if needed based on original data scale)
# These were used in the original loading, ensure they match data expectations
ADD_FACTOR = T_FLOAT(1.0)
MUL_FACTOR = T_FLOAT(0.5)

# CUDA Kernel Configuration (can be tuned)
# Note: Block size affects shared memory usage. 16x16 = 256 threads.
# Larger blocks load more data cooperatively but use more resources.
CUDA_BLOCK_DIM_X = 16
CUDA_BLOCK_DIM_Y = 16
CUDA_BLOCK_DIM_Z = 1 # Keep Z=1, process channels via grid dimension Z


# --- Derived CUDA constants ---
# Size of the tile loaded into shared memory
SHARED_MEM_TILE_WIDTH = CUDA_BLOCK_DIM_X + WINDOW_SIZE - 1
SHARED_MEM_TILE_HEIGHT = CUDA_BLOCK_DIM_Y + WINDOW_SIZE - 1

# Helper function to clear CUDA cache if needed during development/debugging
def clear_cuda_cache():
    try:
        nb.cuda.current_context().deallocations.clear()
        nb.cuda.current_context().reset()
        print("CUDA context reset and deallocations cleared.")
    except Exception as e:
        print(f"Could not clear CUDA cache: {e}")