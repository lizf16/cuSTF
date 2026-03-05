import numpy as np


preds = np.load("fitfc_cuda_cpp.npy")
target = np.load("test_data/npy/20041212/L.npy")
mask = np.load("test_data/npy/20041212/mask.npy").reshape(1, preds.shape[1], preds.shape[2])
mask0 = np.load("test_data/npy/20041126/mask.npy").reshape(1, preds.shape[1], preds.shape[2])
mask *= mask0
mask1 = np.all(preds > 0, axis=0)
mask = mask * mask1
preds *= mask
target *= mask

print(preds.shape, preds.dtype, preds.max(), preds.min(), preds.mean(), preds.std())
print(target.shape, target.dtype, target.max(), target.min(), target.mean(), target.std())

SSIM_List = []
RMSE_List = []
from sewar import rmse
from ssimDIY import ssim
CHANNELS_NAME = ["B", "G", "R", "NIR", "SWIR1", "SWIR2"]

for i in range(6):
    SSIM = ssim(target[i], preds[i], MAX=1.0)[0]
    RMSE = rmse(target[i], preds[i])
    SSIM_List.append(SSIM)
    RMSE_List.append(RMSE)
    print(f"\t\tBand: {CHANNELS_NAME[i]}; RMSE: {RMSE:.4f}; SSIM: {SSIM:.4f}; "
          f"MAE%: {np.mean(np.abs(target[i] - preds[i])) / np.mean(target[i]) * 100:.2f}%")

print(f"\t\tAverage SSIM: {np.mean(SSIM_List):.4f}; Average RMSE: {np.mean(RMSE_List):.4f}\n\n")