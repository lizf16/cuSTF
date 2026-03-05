import numpy as np
import time  # For overall timing comparison

import torch.nn.functional as F
import torch

# Calculate constants
C1 = 1.0e-4
C2 = 9.0e-4
kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()


def ssim(GT, P, max_val=1.0, **kwargs):
    # kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()
    if max_val != 1.0:
        GT = GT / max_val
        P = P / max_val

    with torch.no_grad():
        # Convert inputs to float64
        GT = torch.from_numpy(GT.astype(np.float64)).cuda().unsqueeze(0).unsqueeze(0)
        P = torch.from_numpy(P.astype(np.float64)).cuda().unsqueeze(0).unsqueeze(0)
        # kernel = torch.ones(1, 1, 11, 11, dtype=torch.float64).cuda()
        # Calculate means
        mu1 = F.conv2d(GT, kernel, padding=0) / 121
        mu2 = F.conv2d(P, kernel, padding=0) / 121

        # Calculate squares of means
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        # Calculate variances and covariance
        sigma1_sq = F.conv2d(GT * GT, kernel, padding=0) / 121 - mu1_sq
        sigma2_sq = F.conv2d(P * P, kernel, padding=0) / 121 - mu2_sq
        sigma12 = F.conv2d(GT * P, kernel, padding=0) / 121 - mu1_mu2

        # Calculate SSIM map
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
                (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        # Return mean values
        return np.mean(ssim_map.cpu().numpy()), None


# Import the Python wrapper class
from cuSTF.models import StarFM

# Example Data (replace with your actual data)
# Ensure float32 for performance
c0 = np.load("test_data/npy/20041126/M.npy").astype(np.float32)
f0 = np.load("test_data/npy/20041126/L.npy").astype(np.float32)
c1 = np.load("test_data/npy/20041212/M.npy").astype(np.float32)

mask0 = np.load("test_data/npy/20041126/mask.npy")
mask1 = np.load("test_data/npy/20041212/mask.npy")
mask = mask0 & mask1

# Add some nodata for testing (optional)
nodata_val = -99.0
# c0[:, H//4:H//2, W//4:W//2] = nodata_val
# f0[:, H//3:H//1, W//3:W//1] = nodata_val

print("Instantiating StarFM model...")
# Set verbose=True to see C++ print statements (if any added)
# and CUDA compilation info during first run (if using JIT tools like torch)
model = StarFM(window_size=51, im_nodata=nodata_val, number_class=5, verbose=False, block_dims=(32, 32, 1))

C, H, W = c0.shape
print(f"Running prediction for ({C}, {H}, {W})...")
start_time = time.time()

# Call the model like a function
preds, timings = model(c0=c0, f0=f0, c1=c1, mask=mask)

end_time = time.time()

print("-" * 30)
print(f"Prediction complete.")
print(f"Output shape: {preds.shape}")
print(f"Output dtype: {preds.dtype}")
valid_preds = preds[preds != model.im_nodata]
if len(valid_preds) > 0:
    print(f"Output Min (valid): {np.min(valid_preds):.4f}")
    print(f"Output Max (valid): {np.max(valid_preds):.4f}")
    print(f"Output Mean (valid): {np.mean(valid_preds):.4f}")
else:
    print("No valid predictions found in output.")

print("-" * 30)
print("Timings (ms):")
for name, ms in timings.items():
    print(f"  {name}: {ms:.4f} ms")

print(f"\nTotal Python call time: {(end_time - start_time) * 1000:.4f} ms")
print("-" * 30)

# 验证模型精度
f1 = np.load("test_data/npy/20041212/L.npy").astype(np.float32)

from sewar import rmse


mask0 = np.load("test_data/npy/20041126/mask.npy")
mask1 = np.load("test_data/npy/20041212/mask.npy")
mask = mask0 & mask1

valid_preds = preds * mask
valid_f1 = f1 * mask

rmse_list = []
ssim_list = []
print("-" * 30)
print("Band-wise RMSE and SSIM:")
for i in range(C):
    band_rmse = rmse(valid_f1[i], valid_preds[i])
    band_ssim = ssim(valid_f1[i], valid_preds[i])[0]
    rmse_list.append(band_rmse)
    ssim_list.append(band_ssim)
    print(f"\tBand {i + 1} RMSE: {band_rmse:.4f}; SSIM: {band_ssim:.4f}")

avg_rmse = np.mean(rmse_list)
avg_ssim = np.mean(ssim_list)
print(f"\tAverage: RMSE={avg_rmse:.4f}, SSIM={avg_ssim:.4f}")

print(valid_f1.mean(), valid_f1.std(), valid_preds.mean(), valid_preds.std())
print(mask.mean(), mask.shape)
