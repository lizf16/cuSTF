# main_runner.py
import os
import time
import numpy as np
import argparse

# Import our modules
import config as cfg
from fitFC import data_io
import preprocessing
import starfm_core_ptx as ptx_core # PTX via CuPy
import validation
from utils import Timer


def run_starfm_pair(dataset, date_ref, date_target, io_format='numpy', test_run=True):
    """
    Runs the STARFM prediction and validation for a single pair of dates.
    """
    print("-" * 60)
    print(f"Processing Dataset: {dataset}")
    print(f"Reference Date (t0): {date_ref}")
    print(f"Target Date (t1): {date_target}")
    print(f"I/O Format: {io_format}")
    print("-" * 60)

    # --- 1. Define Paths ---
    t0_path = os.path.join(cfg.BASE_PATH, dataset, "valid", date_ref)
    t1_path = os.path.join(cfg.BASE_PATH, dataset, "valid", date_target)
    output_dir = os.path.join(cfg.BASE_PATH, cfg.PREDS_DIR, dataset, cfg.ALGORITHM_NAME)
    os.makedirs(output_dir, exist_ok=True)
    pred_filename_base = f"{dataset}_{cfg.ALGORITHM_NAME}_{date_target}_{date_ref}"

    # Determine Land/MODIS identifiers based on dataset
    if dataset == "Wuhan": # Example dataset-specific logic
        lr_id = "L" # Assuming Landsat is LR here? Check conventions
        hr_id = "G" # Assuming GaoFen is HR here? Check conventions
    else:
        lr_id = "M" # MODIS
        hr_id = "L" # Landsat

    # --- 2. Load Data ---
    print("Loading input data...")
    proj, geo = None, None # Placeholders for GDAL metadata
    try:
        with Timer("Data Loading", indent=1):
            if io_format == 'numpy':
                c0_file = os.path.join(t0_path, f"{lr_id}.npy")
                c1_file = os.path.join(t1_path, f"{lr_id}.npy")
                f0_file = os.path.join(t0_path, f"{hr_id}.npy")
                f1_val_file = os.path.join(t1_path, f"{hr_id}.npy") # Fine res target for validation
                mask0_file = os.path.join(t0_path, "mask.npy")
                mask1_file = os.path.join(t1_path, "mask.npy")

                coarse_t0 = data_io.load_numpy(c0_file)
                coarse_t1 = data_io.load_numpy(c1_file)
                fine_t0 = data_io.load_numpy(f0_file)
                target_fine_t1 = data_io.load_numpy(f1_val_file) # Load target for validation
                mask0 = data_io.load_numpy(mask0_file).astype(bool)
                mask1 = data_io.load_numpy(mask1_file).astype(bool)

            elif io_format == 'gdal' and data_io.GDAL_AVAILABLE:
                # Assume standard naming like date/band.tif or similar
                # User might need to specify exact filenames if convention varies
                # Example using GeoTIFFs named L.tif, M.tif, mask.tif etc.
                c0_file = os.path.join(t0_path, f"{lr_id}.tif")
                c1_file = os.path.join(t1_path, f"{lr_id}.tif")
                f0_file = os.path.join(t0_path, f"{hr_id}.tif")
                f1_val_file = os.path.join(t1_path, f"{hr_id}.tif")
                mask0_file = os.path.join(t0_path, "mask.tif")
                mask1_file = os.path.join(t1_path, "mask.tif")

                coarse_t0, proj, geo = data_io.load_gdal(c0_file) # Get geo-info from one file
                coarse_t1, _, _ = data_io.load_gdal(c1_file)
                fine_t0, _, _ = data_io.load_gdal(f0_file)
                target_fine_t1, _, _ = data_io.load_gdal(f1_val_file) # Load target for validation
                mask0, _, _ = data_io.load_gdal(mask0_file)
                mask1, _, _ = data_io.load_gdal(mask1_file)
                mask0 = mask0.astype(bool).squeeze() # Ensure boolean, remove band dim if present
                mask1 = mask1.astype(bool).squeeze()

            else:
                 raise ValueError(f"Unsupported io_format '{io_format}' or GDAL not available.")

            # Combine masks (True where *both* are valid)
            # Ensure masks are broadcastable if they came from single-band files
            if mask0.ndim == 2: mask0 = mask0[np.newaxis, :, :]
            if mask1.ndim == 2: mask1 = mask1[np.newaxis, :, :]
            # Use the mask from the first band if multiple bands exist in mask file
            valid_mask = np.logical_and(mask0[0,:,:], mask1[0,:,:]) # Use mask from first band

    except FileNotFoundError as e:
        print(f"Error loading files: {e}. Skipping this pair.")
        return
    except Exception as e:
        print(f"An error occurred during data loading: {e}. Skipping this pair.")
        return

    # --- 3. Preprocess Data ---
    print("Preprocessing data...")
    try:
        with Timer("Preprocessing", indent=1):
             Ma, sim_thresh, spat_dist, orig_shape, n_chans = preprocessing.prepare_starfm_inputs(
                 coarse_t0, coarse_t1, fine_t0, data_mask=valid_mask
             )
             # Store some derived values in config for potential use? Or pass explicitly.
             cfg.image_shape = orig_shape
             cfg.channels = n_chans
    except Exception as e:
        print(f"An error occurred during preprocessing: {e}. Skipping this pair.")
        # Consider clearing CUDA cache if error might be GPU related
        # cfg.clear_cuda_cache()
        return

    # --- 4. Run STARFM Core Prediction ---
    print("Running STARFM CUDA kernel...")
    try:
        # Clear cache before potentially large allocation/kernel launch
        # cfg.clear_cuda_cache()
        with Timer("STARFM Prediction (GPU)", indent=1):
            # preds = starfm_core.starfm_prediction_cuda_optimized_revised(  # Use revised function
            #     Ma, sim_thresh, spat_dist, orig_shape, n_chans
            # )
            preds = ptx_core.starfm_prediction_cuda_runtime_compile( # CALL THE CUPY LAUNCHER
                Ma, sim_thresh, spat_dist, orig_shape, n_chans
            )
    except Exception as e:
         print(f"An error occurred during CUDA kernel execution: {e}. Skipping this pair.")
         # Clear cache after failure
         cfg.clear_cuda_cache()
         return

    # --- 5. Save Prediction ---
    print("Saving prediction...")
    try:
        with Timer("Saving Results", indent=1):
            if io_format == 'numpy':
                out_path = os.path.join(output_dir, f"{pred_filename_base}.npy")
                data_io.save_numpy(out_path, preds)
            elif io_format == 'gdal' and data_io.GDAL_AVAILABLE:
                if proj is None or geo is None:
                     print("Warning: GDAL metadata not available. Saving GeoTIFF without georeferencing.")
                out_path = os.path.join(output_dir, f"{pred_filename_base}.tif")
                # Need to apply inverse scaling if desired before saving?
                # preds_save = (preds / cfg.MUL_FACTOR) - cfg.ADD_FACTOR # Inverse scaling
                # For now, save the processed values (often 0-1 range or similar)
                data_io.save_gdal(out_path, preds, proj, geo) # Save scaled preds
            print(f"\tPrediction saved to: {out_path}")
    except Exception as e:
        print(f"An error occurred during saving: {e}.")
        # Continue to validation even if saving fails

    # --- 6. Validation (Optional) ---
    if test_run:
        print("Running validation...")
        try:
            with Timer("Validation", indent=1):
                # Apply the same scaling and masking to the target image as was done to inputs
                target_fine_t1_scaled = (target_fine_t1 + cfg.ADD_FACTOR) * cfg.MUL_FACTOR
                # Ensure nodata values are consistent if scaling affects them
                target_fine_t1_scaled[target_fine_t1 == cfg.IMG_NODATA] = cfg.IMG_NODATA

                # Use the combined valid_mask for comparison
                validation.calculate_metrics(target_fine_t1_scaled, preds, mask=valid_mask, max_val=1.0) # Adjust max_val if needed
        except Exception as e:
            print(f"An error occurred during validation: {e}.")

    print(f"Finished processing pair: {dataset} / {date_ref} -> {date_target}")
    print("-" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Optimized STARFM CUDA Prediction")
    parser.add_argument("-d", "--dataset", type=str, help="Name of the dataset (e.g., LGC, CIA)")
    parser.add_argument("-r", "--ref_date", type=str, help="Reference date (t0) string (e.g., 20041126)")
    parser.add_argument("-t", "--target_date", type=str, help="Target date (t1) string (e.g., 20041212)")
    parser.add_argument("--io", type=str, default="numpy", choices=['numpy', 'gdal'], help="Input/Output format ('numpy' or 'gdal')")
    parser.add_argument("--all", action="store_true", help="Run for all predefined datasets and dates in config")
    parser.add_argument("--skip_validation", action="store_true", help="Skip the validation step")

    args = parser.parse_args()

    # --- Execution Logic ---
    overall_start_time = time.time()

    if args.all:
        # Use the dictionary from the original script (or move it to config.py)
        datasets_to_run = {
             "LGC": {"date_ref": ["20041126", "20041228"], "date_target": "20041212"},
             "CIA": {"date_ref": ["20011125", "20020222"], "date_target": "20020112"},
             # Add other datasets here...
             "Wuhan": {"date_ref": ["20190522", "20210118"], "date_target": "20191114"},
        }
        for ds, dates in datasets_to_run.items():
            target = dates["date_target"]
            for ref in dates["date_ref"]:
                run_starfm_pair(ds, ref, target, io_format=args.io, test_run=(not args.skip_validation))
    elif args.dataset and args.ref_date and args.target_date:
        run_starfm_pair(args.dataset, args.ref_date, args.target_date, io_format=args.io, test_run=(not args.skip_validation))
    else:
        print("Please provide dataset, ref_date, and target_date OR use --all flag.")
        parser.print_help()

    overall_end_time = time.time()
    print(f"\nTotal execution time: {overall_end_time - overall_start_time:.2f} seconds.")