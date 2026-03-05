# spatiotemporal_fusion/validation/metrics.py
import numpy as np
import warnings
try:
    from sewar import rmse as sewar_rmse, ssim as sewar_ssim
    from .ssimDIY import ssim as convSSIM
    SEWAR_AVAILABLE = True
except ImportError:
    SEWAR_AVAILABLE = False
    warnings.warn("Sewar library not found. RMSE and SSIM metrics will use basic numpy implementations.")

def calculate_rmse(target, prediction):
    """Calculates Root Mean Squared Error."""
    if SEWAR_AVAILABLE:
        # sewar handles NaNs if present by ignoring them in calculation
        return sewar_rmse(target, prediction)
    else:
        # Basic numpy implementation (ignores NaNs)
        return np.sqrt(np.nanmean((target - prediction) ** 2))

def calculate_ssim(target, prediction, max_val=1.0):
    """Calculates Structural Similarity Index (SSIM)."""
    if target.ndim != 2 or prediction.ndim != 2:
        raise ValueError("SSIM calculation requires 2D input arrays (single channel).")
    if SEWAR_AVAILABLE:
        # sewar's ssim returns (ssim_score, ssim_map)
        # Handle potential NaNs by filling them, as sewar might not handle them in SSIM
        target_f = np.nan_to_num(target)
        prediction_f = np.nan_to_num(prediction)
        # return sewar_ssim(target_f, prediction_f, MAX=max_val)[0]
        return convSSIM(target_f, prediction_f, max_val=max_val)[0]
    else:
        # Basic SSIM is complex to implement correctly from scratch.
        warnings.warn("Basic SSIM not implemented. Returning NaN. Install 'sewar' for SSIM.")
        return np.nan

def calculate_mae_perc(target, prediction):
    """Calculates Mean Absolute Error Percentage relative to target mean."""
    mae = np.nanmean(np.abs(target - prediction))
    mean_target = np.nanmean(target)
    if abs(mean_target) < 1e-9:
        return np.inf # Avoid division by zero
    else:
        return (mae / mean_target) * 100.0

def calculate_metrics(target_chw, prediction_chw, mask_hw, channel_names=None, max_val=1.0):
    """
    Calculates RMSE, SSIM, MAE% for each channel using a mask.

    Args:
        target_chw (np.ndarray): Ground truth (C, H, W).
        prediction_chw (np.ndarray): Prediction (C, H, W).
        mask_hw (np.ndarray): Boolean mask (H, W), True where valid.
        channel_names (list, optional): List of names for channels.
        max_val (float): Maximum possible value for SSIM.

    Returns:
        dict: Dictionary containing lists of metrics per channel and averages.
              {'rmse': [...], 'ssim': [...], 'mae_perc': [...],
               'avg_rmse': float, 'avg_ssim': float}
    """
    if target_chw.shape != prediction_chw.shape:
        raise ValueError("Target and prediction shapes must match.")
    if target_chw.shape[1:] != mask_hw.shape:
        raise ValueError("Mask shape must match target/prediction spatial dimensions.")

    C, H, W = target_chw.shape
    if channel_names is None:
        channel_names = [f"Band_{i+1}" for i in range(C)]
    elif len(channel_names) != C:
        raise ValueError("Length of channel_names must match number of channels.")

    results = {'rmse': [], 'ssim': [], 'mae_perc': []}
    print("\nCalculating Validation Metrics:")

    for i in range(C):
        target_ch = target_chw[i]
        pred_ch = prediction_chw[i]

        # Apply mask
        target_valid = target_ch[mask_hw]
        pred_valid = pred_ch[mask_hw]

        if target_valid.size == 0:
            print(f"\t{channel_names[i]}: No valid pixels.")
            rmse_val, ssim_val, mae_perc_val = np.nan, np.nan, np.nan
        else:
            # Calculate metrics on valid pixels or masked arrays
            rmse_val = calculate_rmse(target_valid, pred_valid)
            # For SSIM, often calculated on the full image but considering the mask context
            # Or calculate on masked area (fill invalid with 0?)
            target_ch_ssim = np.where(mask_hw, target_ch, 0)
            pred_ch_ssim = np.where(mask_hw, pred_ch, 0)
            ssim_val = calculate_ssim(target_ch_ssim, pred_ch_ssim, max_val=max_val)
            mae_perc_val = calculate_mae_perc(target_valid, pred_valid)

        results['rmse'].append(rmse_val)
        results['ssim'].append(ssim_val)
        results['mae_perc'].append(mae_perc_val)

        print(f"\t{channel_names[i]}: RMSE={rmse_val:.4f}, SSIM={ssim_val:.4f}, MAE%={mae_perc_val:.2f}%")

    results['avg_rmse'] = np.nanmean(results['rmse'])
    results['avg_ssim'] = np.nanmean(results['ssim'])
    print(f"\n\tAverage: RMSE={results['avg_rmse']:.4f}, SSIM={results['avg_ssim']:.4f}")

    return results