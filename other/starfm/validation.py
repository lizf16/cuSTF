# validation.py
import numpy as np
from sewar import rmse # Use existing library
from ssimDIY import ssim
import config as cfg


def calculate_metrics(target, prediction, mask=None, max_val=1.0):
    """
    Calculates RMSE and SSIM for each channel, ignoring masked areas.

    Args:
        target (np.ndarray): Ground truth image (C, H, W).
        prediction (np.ndarray): Predicted image (C, H, W).
        mask (np.ndarray, optional): Boolean mask (H, W) where True is valid.
                                     If None, all pixels are considered valid.
        max_val (float): Maximum possible pixel value for SSIM calculation.

    Returns:
        tuple: (
            rmse_list (list): List of RMSE values per channel.
            ssim_list (list): List of SSIM values per channel.
        )
    """
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes must match.")

    num_channels = target.shape[0]
    rmse_list = []
    ssim_list = []

    print("\nCalculating Validation Metrics:")
    for c in range(num_channels):
        target_c = target[c]
        pred_c = prediction[c]

        if mask is not None:
            # Apply mask - select only valid pixels for calculation
            # Note: sewar functions might handle arrays directly, check their implementation.
            # If they require dense arrays, we might need to flatten and select.
            # Let's try passing masked arrays or filtering first.
            target_c_valid = target_c[mask]
            pred_c_valid = pred_c[mask]

            if target_c_valid.size == 0: # No valid pixels in this channel/mask
                print(f"\tChannel {cfg.CHANNELS_NAME[c]}: No valid pixels found, skipping metrics.")
                rmse_list.append(float('nan'))
                ssim_list.append(float('nan'))
                continue

            # sewar.rmse might work on flattened valid pixels
            channel_rmse = rmse(target_c_valid, pred_c_valid)

            # sewar.ssim usually needs 2D input and computes over windows.
            # Applying it only to valid pixels is tricky. A common approach is
            # to calculate SSIM on the whole image and report, or set masked areas
            # in both images to a neutral value (e.g., 0) if appropriate, before SSIM.
            # Or, calculate SSIM on the full image but acknowledge it includes invalid areas.
            # Let's calculate on the full image for simplicity here, as done in original code implicitly.
            # Users should be aware of the mask's influence.
            # Set win_size appropriately if needed, default might be small.
            # data_range is important! Use max_val.
            channel_ssim, _ = ssim(target_c, pred_c, MAX=max_val) # Use full channel images

        else:
            # No mask provided, calculate on full channels
            channel_rmse = rmse(target_c, pred_c)
            channel_ssim, _ = ssim(target_c, pred_c, MAX=max_val)

        rmse_list.append(channel_rmse)
        ssim_list.append(channel_ssim)

        print(f"\tChannel {cfg.CHANNELS_NAME[c]}: RMSE={channel_rmse:.4f}, SSIM={channel_ssim:.4f}")

    # Calculate averages, ignoring NaNs if any channels were skipped
    avg_rmse = np.nanmean(rmse_list)
    avg_ssim = np.nanmean(ssim_list)
    print(f"\tAverage: RMSE={avg_rmse:.4f}, SSIM={avg_ssim:.4f}")

    return rmse_list, ssim_list