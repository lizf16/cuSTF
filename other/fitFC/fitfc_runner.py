# fitfc_runner.py
import os
import time
import numpy as np
from skimage.transform import downscale_local_mean # For creating coarse images
from sewar import rmse # For validation metrics
from ssimDIY import ssim
import argparse # 导入 argparse

# Import our modules
import config as cfg
import data_io
import fitfc_core_cuda as fitfc_core # Import the optimized CUDA core
from utils import Timer

def run_fitfc_pair(dataset, date_ref, date_target, test_run=True):
    """
    Runs the optimized Fit-FC prediction and validation for a single pair of dates.
    (函数内容与上一版本相同，无需修改)
    """
    print("-" * 60)
    print(f"Processing Dataset: {dataset}")
    print(f"Reference Date (t0/tb): {date_ref}")
    print(f"Target Date (t1/tp): {date_target}")
    print(f"Algorithm: {cfg.ALGORITHM_NAME_FITFC}")
    print("-" * 60)

    # --- 1. Determine Dataset Specific Parameters ---
    if dataset in ["LGC", "CIA"]:
        scale_factor = 20
    elif dataset in ["AHB", "Daxing", "Tianjin"]:
        scale_factor = 16
    elif dataset == "Wuhan":
        scale_factor = 4
    else:
        # Try to infer scale factor if not predefined (example logic)
        # This part might need adjustment based on actual data dimensions if needed
        print(f"Warning: Scale factor not predefined for dataset {dataset}. Attempting to infer.")
        # Example inference (replace with actual logic if possible)
        # try:
        #     # Quick check of dimensions if possible without full load
        #     # This is tricky without loading data first. Assume default or require explicit setting.
        #     scale_factor = 16 # Default fallback
        #     print(f"Using default scale factor: {scale_factor}")
        # except:
        raise ValueError(f"Scale factor must be defined for dataset: {dataset}")


    if dataset == "Wuhan":
        hr_id = "G" # High-res identifier (e.g., GaoFen)
        lr_id = "L" # Low-res identifier (e.g., Landsat)
    else:
        hr_id = "L" # High-res identifier (e.g., Landsat)
        lr_id = "M" # Low-res identifier (e.g., MODIS)

    # --- 2. Define Paths ---
    t_ref_path = os.path.join(cfg.BASE_PATH, dataset, "valid", date_ref)
    t_target_path = os.path.join(cfg.BASE_PATH, dataset, "valid", date_target)
    output_dir = os.path.join(cfg.BASE_PATH, cfg.PREDS_DIR_FITFC, dataset, cfg.ALGORITHM_NAME_FITFC)
    os.makedirs(output_dir, exist_ok=True)
    pred_filename_base = f"{dataset}_{cfg.ALGORITHM_NAME_FITFC}_{date_target}_{date_ref}"
    pred_output_path = os.path.join(output_dir, f"{pred_filename_base}.npy")

    # Input file paths
    F_tb_path = os.path.join(t_ref_path, f"{hr_id}.npy")
    C_tb_path = os.path.join(t_ref_path, f"{lr_id}.npy")
    C_tp_path = os.path.join(t_target_path, f"{lr_id}.npy")
    target_path = os.path.join(t_target_path, f"{hr_id}.npy")
    mask_ref_path = os.path.join(t_ref_path, "mask.npy")
    mask_target_path = os.path.join(t_target_path, "mask.npy")

    # --- 3. Load Data & Preprocessing (CPU) ---
    print("Loading and preprocessing data...")
    try:
        with Timer("Data Loading and Initial Scaling", indent=1):
            F_tb_raw = data_io.load_numpy(F_tb_path)
            C_tb_raw = data_io.load_numpy(C_tb_path)
            C_tp_raw = data_io.load_numpy(C_tp_path)
            target_raw = data_io.load_numpy(target_path)
            mask_ref = data_io.load_numpy(mask_ref_path).astype(bool)
            mask_target = data_io.load_numpy(mask_target_path).astype(bool)

            F_tb_scaled = (F_tb_raw + cfg.SCALE_FACTOR_ADD) * cfg.SCALE_FACTOR_MUL
            C_tb_scaled = (C_tb_raw + cfg.SCALE_FACTOR_ADD) * cfg.SCALE_FACTOR_MUL
            C_tp_scaled = (C_tp_raw + cfg.SCALE_FACTOR_ADD) * cfg.SCALE_FACTOR_MUL
            target_scaled = (target_raw + cfg.SCALE_FACTOR_ADD) * cfg.SCALE_FACTOR_MUL

            F_tb = np.transpose(F_tb_scaled, (1, 2, 0)).astype(cfg.T_FLOAT)
            C_tb = np.transpose(C_tb_scaled, (1, 2, 0)).astype(cfg.T_FLOAT)
            C_tp = np.transpose(C_tp_scaled, (1, 2, 0)).astype(cfg.T_FLOAT)

        with Timer("Downscaling Coarse Images", indent=1):
            C_tb_coarse = downscale_local_mean(C_tb, factors=(scale_factor, scale_factor, 1)).astype(cfg.T_FLOAT)
            C_tp_coarse = downscale_local_mean(C_tp, factors=(scale_factor, scale_factor, 1)).astype(cfg.T_FLOAT)

        with Timer("Mask Processing", indent=1):
             if mask_ref.ndim == 3: mask_ref = np.all(mask_ref, axis=0)
             if mask_target.ndim == 3: mask_target = np.all(mask_target, axis=0)
             valid_mask = np.logical_and(mask_ref, mask_target)

    except FileNotFoundError as e:
        print(f"Error loading files: {e}. Skipping this pair.")
        return
    except Exception as e:
        print(f"An error occurred during data loading/preprocessing: {e}. Skipping this pair.")
        return

    # --- 4. Run Fit-FC Core Prediction (GPU) ---
    print("Running Fit-FC CUDA kernels...")
    try:
        with Timer("Fit-FC Prediction (GPU)", indent=1):
            F_tp_pred = fitfc_core.fit_fc_optimized_cuda(
                F_tb, C_tb_coarse, C_tp_coarse, scale_factor
            )
    except Exception as e:
         print(f"An error occurred during CUDA kernel execution: {e}. Skipping this pair.")
         return

    # --- 5. Post-processing and Saving ---
    print("Post-processing and saving prediction...")
    try:
        with Timer("Saving Results", indent=1):
            F_tp_pred_save = np.transpose(F_tp_pred, (2, 0, 1))
            data_io.save_numpy(pred_output_path, F_tp_pred_save)
            print(f"\tPrediction saved to: {pred_output_path}")
    except Exception as e:
        print(f"An error occurred during saving: {e}.")

    # --- 6. Validation (Optional) ---
    if test_run:
        print("Running validation...")
        try:
            with Timer("Validation", indent=1):
                Target = target_scaled # Already (C, H, W), scaled [0, 1]
                Preds = F_tp_pred_save # Already (C, H, W), scaled [0, 1]

                if valid_mask.ndim == 2:
                    valid_mask_3d = np.broadcast_to(valid_mask[np.newaxis, :, :], Target.shape)
                else:
                    valid_mask_3d = valid_mask

                num_channels = Target.shape[0]
                H_v, W_v = Target.shape[1:]

                print(f"\tMetrics:")
                print(f"\t\tImage Shape: ({H_v}, {W_v}); Channels: {num_channels}")
                print(f"\t\tValid Pixels: {valid_mask.sum()}; Valid Rate: {valid_mask.mean() * 100.:.2f}%")

                Target_masked = np.where(valid_mask_3d, Target, np.nan)
                Preds_masked = np.where(valid_mask_3d, Preds, np.nan)

                print(f"\t\tTarget Stats (Valid): Max={np.nanmax(Target_masked):.4f}, Min={np.nanmin(Target_masked):.4f}, "
                      f"Mean={np.nanmean(Target_masked):.4f}, Std={np.nanstd(Target_masked):.4f}")
                print(f"\t\tPreds Stats (Valid):  Max={np.nanmax(Preds_masked):.4f}, Min={np.nanmin(Preds_masked):.4f}, "
                      f"Mean={np.nanmean(Preds_masked):.4f}, Std={np.nanstd(Preds_masked):.4f}\n")

                SSIM_List = []
                RMSE_List = []
                MAE_pct_List = []

                for i in range(num_channels):
                    target_ch_valid = Target[i][valid_mask]
                    preds_ch_valid = Preds[i][valid_mask]

                    if target_ch_valid.size == 0:
                        print(f"\t\tBand: {cfg.CHANNELS_NAME[i]}; No valid pixels.")
                        SSIM_List.append(np.nan)
                        RMSE_List.append(np.nan)
                        MAE_pct_List.append(np.nan)
                        continue

                    target_ch_ssim = np.where(valid_mask, Target[i], 0)
                    preds_ch_ssim = np.where(valid_mask, Preds[i], 0)
                    channel_ssim = ssim(target_ch_ssim, preds_ch_ssim, MAX=1.0)[0]
                    channel_rmse = rmse(target_ch_valid, preds_ch_valid)

                    mean_target_valid = np.mean(target_ch_valid)
                    if abs(mean_target_valid) < 1e-9:
                         channel_mae_pct = np.inf
                    else:
                         channel_mae_pct = np.mean(np.abs(target_ch_valid - preds_ch_valid)) / mean_target_valid * 100.0

                    SSIM_List.append(channel_ssim)
                    RMSE_List.append(channel_rmse)
                    MAE_pct_List.append(channel_mae_pct)

                    print(f"\t\tBand: {cfg.CHANNELS_NAME[i]}; RMSE: {channel_rmse:.4f}; SSIM: {channel_ssim:.4f}; "
                          f"MAE%: {channel_mae_pct:.2f}%")

                print(f"\n\t\tAverage SSIM: {np.nanmean(SSIM_List):.4f}; Average RMSE: {np.nanmean(RMSE_List):.4f}")

        except Exception as e:
            print(f"An error occurred during validation: {e}.")

    print(f"Finished processing pair: {dataset} / {date_ref} -> {date_target}")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    run_fitfc_pair("LGC", "20041126", "20041212", test_run=True)
    # # --- 添加命令行参数解析 ---
    # parser = argparse.ArgumentParser(description="Run Optimized Fit-FC CUDA Prediction")
    # parser.add_argument("-d", "--dataset", type=str, help="Name of the dataset (e.g., LGC, CIA)")
    # parser.add_argument("-r", "--ref_date", type=str, help="Reference date (t_base) string (e.g., 20041126)")
    # parser.add_argument("-t", "--target_date", type=str, help="Target date (t_pred) string (e.g., 20041212)")
    # parser.add_argument("--all", action="store_true", help="Run for all predefined datasets and dates in config")
    # parser.add_argument("--skip_validation", action="store_true", help="Skip the validation step")
    #
    # args = parser.parse_args()
    #
    # # --- 执行逻辑 ---
    # overall_start_time = time.time()
    #
    # # 数据集字典 (与原始脚本相同)
    # datasets_to_run_dic = {
    #     "LGC": {"date_ref": ["20041126", "20041228"], "date_target": "20041212"},
    #     "CIA": {"date_ref": ["20011125", "20020222"], "date_target": "20020112"},
    #     "AHB": {"date_ref": ["20160131", "20161013"], "date_target": "20160607"},
    #     "Daxing": {"date_ref": ["20150822", "20161214"], "date_target": "20160214"},
    #     "Tianjin": {"date_ref": ["20150822", "20161214"], "date_target": "20160214"},
    #     "Wuhan": {"date_ref": ["20190522", "20210118"], "date_target": "20191114"},
    # }
    #
    # if args.all:
    #     # 运行所有预定义的组合
    #     for ds, dates in datasets_to_run_dic.items():
    #         target = dates["date_target"]
    #         for ref in dates["date_ref"]:
    #             run_fitfc_pair(ds, ref, target, test_run=(not args.skip_validation))
    # elif args.dataset and args.ref_date and args.target_date:
    #     # 运行指定的单个组合
    #     # 检查数据集是否存在于字典中，以获取目标日期（如果需要的话，虽然这里直接用了参数）
    #     if args.dataset not in datasets_to_run_dic:
    #          print(f"Warning: Dataset '{args.dataset}' not found in predefined dictionary. Ensure scale factor is handled.")
    #          # 如果需要从字典获取 target_date:
    #          # print(f"Error: Dataset '{args.dataset}' not found.")
    #          # exit()
    #     # target_date = datasets_to_run_dic[args.dataset]["date_target"] # 如果需要从字典获取
    #     run_fitfc_pair(args.dataset, args.ref_date, args.target_date, test_run=(not args.skip_validation))
    # else:
    #     # 如果没有提供参数也没有 --all，则打印帮助信息
    #     print("Please provide dataset, ref_date, and target_date OR use --all flag.")
    #     parser.print_help()
    #
    # overall_end_time = time.time()
    # print(f"\nTotal execution time: {overall_end_time - overall_start_time:.2f} seconds.")