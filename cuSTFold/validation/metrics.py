# cuSTFold/validation/metrics.py
# Description: Functions for calculating validation metrics.
# 说明: 用于计算验证指标的功能函数。

import numpy as np
import warnings

# Attempt to import sewar for potentially more robust metrics
# 尝试导入 sewar 以获得可能更鲁棒的指标
try:
    from sewar import rmse as sewar_rmse, ssim as sewar_ssim
    from .ssimDIY import ssim as convSSIM

    SEWAR_AVAILABLE = True
except ImportError:
    SEWAR_AVAILABLE = False
    warnings.warn(
        "Sewar library not found. RMSE and SSIM metrics will use basic numpy implementations, which might differ slightly.")


    # Define dummy functions if sewar not found
    def sewar_rmse(t, p):
        return np.sqrt(np.nanmean((t - p) ** 2))


    def sewar_ssim(t, p, MAX=1.0):
        return np.nan, None  # Cannot easily replicate SSIM


def calculate_rmse(target_valid, prediction_valid):
    """
    Calculates Root Mean Squared Error on valid (1D flattened) pixels.
    在有效（一维展平）像素上计算均方根误差。

    Args:
        target_valid (np.ndarray): 1D array of valid target pixels. 有效目标像素的一维数组。
        prediction_valid (np.ndarray): 1D array of valid prediction pixels. 有效预测像素的一维数组。

    Returns:
        float: RMSE value.
    """
    if target_valid.size == 0: return np.nan  # Handle empty input
    # Use sewar if available (might handle edge cases better), otherwise numpy
    return sewar_rmse(target_valid, prediction_valid)


def calculate_ssim(target_ch_masked, prediction_ch_masked, max_val=1.0):
    """
    Calculates Structural Similarity Index (SSIM) for a single channel.
    计算单个通道的结构相似性指数 (SSIM)。
    Requires 2D input arrays. Assumes invalid pixels are masked (e.g., with 0 or NaN).
    需要二维输入数组。假设无效像素已被掩膜（例如，用 0 或 NaN）。

    Args:
        target_ch_masked (np.ndarray): 2D masked target channel. 二维掩膜后的目标通道。
        prediction_ch_masked (np.ndarray): 2D masked prediction channel. 二维掩膜后的预测通道。
        max_val (float): Maximum possible pixel value (data range). 最大可能像素值（数据范围）。

    Returns:
        float: SSIM score, or NaN if calculation fails or sewar is unavailable. SSIM 分数，如果计算失败或 sewar 不可用则为 NaN。
    """
    if target_ch_masked.ndim != 2 or prediction_ch_masked.ndim != 2:
        warnings.warn("SSIM calculation requires 2D input arrays. Returning NaN.")
        return np.nan

    if SEWAR_AVAILABLE:
        try:
            # sewar's ssim returns (ssim_score, ssim_map)
            # Ensure no NaNs are passed to sewar SSIM if it doesn't handle them
            target_f = np.nan_to_num(target_ch_masked)
            prediction_f = np.nan_to_num(prediction_ch_masked)
            # ssim_score, _ = sewar_ssim(target_f, prediction_f, MAX=max_val)
            ssim_score, _ = convSSIM(target_f, prediction_f, max_val=max_val)
            return ssim_score
        except Exception as e:
            warnings.warn(f"Sewar SSIM calculation failed: {e}. Returning NaN.")
            return np.nan
    else:
        warnings.warn("Cannot calculate SSIM: Sewar library not installed. Returning NaN.")
        return np.nan


def calculate_mae_perc(target_valid, prediction_valid):
    """
    Calculates Mean Absolute Error Percentage relative to target mean on valid pixels.
    在有效像素上计算相对于目标均值的平均绝对误差百分比。

    Args:
        target_valid (np.ndarray): 1D array of valid target pixels. 有效目标像素的一维数组。
        prediction_valid (np.ndarray): 1D array of valid prediction pixels. 有效预测像素的一维数组。

    Returns:
        float: MAE percentage, or np.inf if target mean is near zero. MAE 百分比，如果目标均值接近零则为 np.inf。
    """
    if target_valid.size == 0: return np.nan  # Handle empty input
    mae = np.nanmean(np.abs(target_valid - prediction_valid))
    mean_target = np.nanmean(target_valid)
    if abs(mean_target) < 1e-9:  # Avoid division by zero or near-zero
        warnings.warn("Target mean is close to zero, MAE% is infinite.")
        return np.inf
    else:
        return (mae / mean_target) * 100.0


def calculate_metrics(target_chw, prediction_chw, mask_hw, channel_names=None, max_val=1.0):
    """
    Calculates RMSE, SSIM, MAE% for each channel using a mask.
    使用掩膜计算每个通道的 RMSE、SSIM、MAE%。

    Args:
        target_chw (np.ndarray): Ground truth (C, H, W), scaled [0, 1]. 地面真值（C, H, W），已缩放至 [0, 1]。
        prediction_chw (np.ndarray): Prediction (C, H, W), scaled [0, 1]. 预测值（C, H, W），已缩放至 [0, 1]。
        mask_hw (np.ndarray): Boolean mask (H, W), True where valid. 布尔掩膜（H, W），True 表示有效。
        channel_names (list, optional): List of names for channels. 通道的名称列表。
        max_val (float): Maximum possible value for SSIM (typically 1.0 for [0,1] data). SSIM 的最大可能值（对于 [0,1] 数据通常为 1.0）。

    Returns:
        dict: Dictionary containing lists of metrics per channel and averages.
              包含每个通道的指标列表和平均值的字典。
              {'rmse': [...], 'ssim': [...], 'mae_perc': [...],
               'avg_rmse': float, 'avg_ssim': float}
    """
    if target_chw.shape != prediction_chw.shape:
        raise ValueError("Target and prediction shapes must match.")
    if target_chw.ndim != 3 or prediction_chw.ndim != 3:
        raise ValueError("Target and prediction must be 3D (C, H, W).")
    if target_chw.shape[1:] != mask_hw.shape or mask_hw.ndim != 2:
        raise ValueError("Mask must be 2D (H, W) and match target/prediction spatial dimensions.")

    C, H, W = target_chw.shape
    if channel_names is None:
        # Use default channel names from config if available
        try:
            from .. import config_global as cfg; channel_names = cfg.DEFAULT_CHANNELS_NAME[:C]
        except:
            channel_names = [f"Band_{i + 1}" for i in range(C)]
    elif len(channel_names) != C:
        warnings.warn("Length of channel_names does not match number of channels. Using default names.")
        channel_names = [f"Band_{i + 1}" for i in range(C)]

    results = {'rmse': [], 'ssim': [], 'mae_perc': []}
    print("\n--- Validation Metrics ---")

    valid_pixel_count = np.sum(mask_hw)
    if valid_pixel_count == 0:
        print("WARNING: No valid pixels found in the mask. Cannot calculate metrics.")
        results = {'rmse': [np.nan] * C, 'ssim': [np.nan] * C, 'mae_perc': [np.nan] * C, 'avg_rmse': np.nan,
                   'avg_ssim': np.nan}
        return results

    # Pre-calculate masked stats for overall picture
    try:
        target_masked_overall = np.where(mask_hw[np.newaxis, :, :], target_chw, np.nan)
        pred_masked_overall = np.where(mask_hw[np.newaxis, :, :], prediction_chw, np.nan)
        print(
            f"  Overall Target Stats (Valid Pixels): Mean={np.nanmean(target_masked_overall):.4f}, Std={np.nanstd(target_masked_overall):.4f}, Min={np.nanmin(target_masked_overall):.4f}, Max={np.nanmax(target_masked_overall):.4f}")
        print(
            f"  Overall Pred. Stats (Valid Pixels):  Mean={np.nanmean(pred_masked_overall):.4f}, Std={np.nanstd(pred_masked_overall):.4f}, Min={np.nanmin(pred_masked_overall):.4f}, Max={np.nanmax(pred_masked_overall):.4f}")
    except Exception as e:
        print(f"Warning: Could not calculate overall stats: {e}")

    print("\n  Per-Channel Metrics:")
    for i in range(C):
        target_ch = target_chw[i]
        pred_ch = prediction_chw[i]

        # Extract valid pixels for RMSE, MAE%
        target_valid = target_ch[mask_hw]
        pred_valid = pred_ch[mask_hw]

        # Calculate metrics
        rmse_val = calculate_rmse(target_valid, pred_valid)
        mae_perc_val = calculate_mae_perc(target_valid, pred_valid)

        # For SSIM, use the 2D channel masked with 0s where invalid
        target_ch_ssim = np.where(mask_hw, target_ch, 0)
        pred_ch_ssim = np.where(mask_hw, pred_ch, 0)
        ssim_val = calculate_ssim(target_ch_ssim, pred_ch_ssim, max_val=max_val)

        results['rmse'].append(rmse_val)
        results['ssim'].append(ssim_val)
        results['mae_perc'].append(mae_perc_val)

        print(f"\t- {channel_names[i]}: RMSE={rmse_val:.4f}, SSIM={ssim_val:.4f}, MAE%={mae_perc_val:.2f}%")

    # Calculate averages, ignoring NaNs
    results['avg_rmse'] = np.nanmean(results['rmse'])
    results['avg_ssim'] = np.nanmean(results['ssim'])
    print(f"\n  Average: RMSE={results['avg_rmse']:.4f}, SSIM={results['avg_ssim']:.4f}")
    print("--- End Validation ---")

    return results
