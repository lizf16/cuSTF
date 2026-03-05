# example_estarfm.py
import numpy as np
import time
import os
# Optional: Import validation metrics if needed
from sewar import rmse  # Using sewar like the original .cu's python version did for RMSE
# Note: The SSIM function provided in the STARFM example uses PyTorch.
# If you don't have PyTorch, you might use skimage.metrics.structural_similarity
# or another library. We'll use sewar's rmse for consistency with the python ref.
# from skimage.metrics import structural_similarity as ssim_skimage

# Import the ESTARFM class
import cuSTF
from cuSTF.models import StarFM, ESTARFM

# --- Configuration ---
# Adjust these paths based on your data structure
t0_date = "20041126"  # Reference date 1
t1_date = "20041228"  # Reference date 2
t2_date = "20041212"  # Prediction date

# Assuming data is organized like test_data/npy/{date}/{L|M}.npy and test_data/npy/{date}/mask.npy
data_base_path = "test_data/npy"  # ADJUST THIS PATH
f_table_path = "cuSTFold/algorithms/estarfm/f_table/F_table_estarfm_51.npy"  # ADJUST THIS PATH if needed (or None to use default logic)
LR = "M"  # Coarse resolution identifier
HR = "L"  # Fine resolution identifier

t0_path = os.path.join(data_base_path, t0_date)
t1_path = os.path.join(data_base_path, t1_date)
t2_path = os.path.join(data_base_path, t2_date)

nodata_val = -99.0
window_size = 51  # Should match the F-table if using default name

# --- Load Input Data ---
print("Loading input data...")
try:
    # t0 pair (Reference 1)
    c0 = np.load(os.path.join(t0_path, f"{LR}.npy")).astype(np.float32)
    f0 = np.load(os.path.join(t0_path, f"{HR}.npy")).astype(np.float32)
    mask0 = np.load(os.path.join(t0_path, "mask.npy"))  # Load as boolean or int

    # t1 pair (Reference 2)
    c1 = np.load(os.path.join(t1_path, f"{LR}.npy")).astype(np.float32)
    f1 = np.load(os.path.join(t1_path, f"{HR}.npy")).astype(np.float32)
    mask1 = np.load(os.path.join(t1_path, "mask.npy"))

    # t2 coarse (Prediction date)
    c2 = np.load(os.path.join(t2_path, f"{LR}.npy")).astype(np.float32)
    mask2 = np.load(os.path.join(t2_path, "mask.npy"))

    # Optional: Load ground truth fine image at t2 for validation
    f2_gt_path = os.path.join(t2_path, f"{HR}.npy")
    f2_gt = None
    if os.path.exists(f2_gt_path):
        f2_gt = np.load(f2_gt_path).astype(np.float32)
        print("Loaded ground truth F2 for validation.")
    else:
        print("Ground truth F2 not found, skipping detailed validation.")

except FileNotFoundError as e:
    print(f"Error loading input files: {e}")
    print("Please ensure data paths and file names are correct.")
    exit()

# --- Combine Masks ---
# Ensure masks are boolean, then combine using logical AND
# User is responsible for providing masks where True means valid
mask0_bool = mask0.astype(bool)
mask1_bool = mask1.astype(bool)
mask2_bool = mask2.astype(bool)
combined_mask = mask0_bool & mask1_bool & mask2_bool  # True where all are valid

# --- Instantiate ESTARFM Model ---
print("Instantiating ESTARFM model...")
try:
    # Provide path to F-table file
    # Optionally set block_dims=(32, 8) or similar 2D tuple
    model = ESTARFM(
        window_size=window_size,
        im_nodata=nodata_val,
        number_class=4,  # Default for ESTARFM in original code
        dn_min=0.0,
        dn_max=1.0,
        min_pixel_threshold=5,
        block_dims=(32, 32),  # Example 2D block size
        f_table=f_table_path,  # Pass path or loaded array
        verbose=False
    )
    print(f"Using block dimensions: {model.block_dims}")

except Exception as e:
    print(f"Error creating ESTARFM model: {e}")
    exit()

# --- Run Prediction ---
C, H, W = c0.shape
print(f"Running prediction for ({C}, {H}, {W})...")
start_time = time.time()

try:
    # Call the model with the 5 images and the single combined mask
    preds, timings = model(c0=c0, f0=f0, c1=c1, f1=f1, c2=c2, mask=combined_mask)
except Exception as e:
    print(f"Error during ESTARFM prediction: {e}")
    exit()

end_time = time.time()

# --- Print Results & Timings ---
print("-" * 30)
print(f"Prediction complete.")
print(f"Output shape: {preds.shape}")
print(f"Output dtype: {preds.dtype}")

# Calculate basic statistics on valid predicted pixels
valid_mask_for_pred = (preds != model.im_nodata) & np.isfinite(preds)
if np.any(valid_mask_for_pred):
    valid_preds_data = preds[valid_mask_for_pred]
    print(f"Output Min (valid): {np.min(valid_preds_data):.4f}")
    print(f"Output Max (valid): {np.max(valid_preds_data):.4f}")
    print(f"Output Mean (valid): {np.mean(valid_preds_data):.4f}")
else:
    print("No valid (non-nodata, finite) predictions found in output.")

print("-" * 30)
print("Timings (ms):")
for name, ms in timings.items():
    print(f"  {name}: {ms:.4f} ms")

print(f"\nTotal Python call time: {(end_time - start_time) * 1000:.4f} ms")
print("-" * 30)

# --- Optional: Validation against Ground Truth (f2_gt) ---
if f2_gt is not None:
    print("Validating prediction against ground truth F2...")

    # Apply the combined mask to ground truth and predictions
    # Ensure mask is broadcastable for element-wise multiplication
    combined_mask_broadcast = combined_mask[np.newaxis, :, :]  # Add channel dim

    # Apply mask - set invalid pixels to 0 or NaN for metric calculation
    # Using 0 might slightly affect RMSE/SSIM if true value is non-zero
    # Using NaN requires nan-aware metrics. Let's use 0 for simplicity with rmse/ssim.
    valid_preds_eval = np.where(combined_mask_broadcast, preds, 0)
    valid_f2_gt_eval = np.where(combined_mask_broadcast, f2_gt, 0)

    # Exclude nodata values that might still exist within the valid mask area
    nodata_mask_pred = (preds == model.im_nodata) | ~np.isfinite(preds)
    nodata_mask_gt = (f2_gt == model.im_nodata) | ~np.isfinite(f2_gt)
    final_eval_mask = combined_mask_broadcast & ~nodata_mask_pred & ~nodata_mask_gt

    print(f"Number of pixels used for final evaluation: {np.sum(final_eval_mask)}")

    if np.sum(final_eval_mask) > 0:
        rmse_list = []
        # ssim_list = [] # Uncomment if using SSIM

        print("-" * 30)
        print("Band-wise RMSE:")  # Add SSIM if desired
        for i in range(C):
            # Select valid pixels for this band
            band_mask = final_eval_mask[i, :, :]
            gt_band_valid = f2_gt[i][band_mask]
            pred_band_valid = preds[i][band_mask]

            if gt_band_valid.size > 0:  # Ensure there are valid pixels to compare
                band_rmse = rmse(gt_band_valid, pred_band_valid)
                # band_ssim = ssim_skimage(gt_band_valid, pred_band_valid, data_range=model.dn_max - model.dn_min) # Example using skimage
                rmse_list.append(band_rmse)
                # ssim_list.append(band_ssim)
                print(f"\tBand {i + 1} RMSE: {band_rmse:.4f}")  # Add SSIM if calculated
            else:
                print(f"\tBand {i + 1} RMSE: N/A (No valid pixels)")
                rmse_list.append(np.nan)
                # ssim_list.append(np.nan)

        avg_rmse = np.nanmean(rmse_list)
        # avg_ssim = np.nanmean(ssim_list) # Uncomment if using SSIM
        print(f"\tAverage: RMSE={avg_rmse:.4f}")  # Add SSIM if calculated
        print("-" * 30)
    else:
        print("No valid overlapping pixels found between prediction and ground truth after masking.")

else:
    print("Ground truth F2 not provided, skipping validation metrics.")
