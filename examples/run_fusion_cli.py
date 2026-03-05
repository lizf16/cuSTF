# examples/run_fusion_cli.py
import argparse
import sys
import os
import warnings
import traceback
import yaml
import numpy as np
# Add project root to Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import necessary components from the package
from cuSTFold.models import (create_model_instance, get_available_algorithms,
                             get_available_versions, find_and_register_implementations)
from cuSTFold.utils.config_parser import get_algorithm_definition, load_algorithm_definitions
from cuSTFold.dataio import loader, saver
from cuSTFold.validation import metrics
from cuSTFold.utils.timer import Timer
# Import preprocessing functions needed here
from cuSTFold.preprocessing import scaling
from cuSTFold import config_global as cfg

def run_from_config(config_path, verbose=True):
    """Runs fusion based on a YAML configuration file."""
    # ... (Function remains the same as previous version) ...
    print(f"INFO: Loading configuration from: {config_path}")
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"ERROR: Failed to load or parse config file {config_path}: {e}")
        sys.exit(1)
    algo_key = config.get('algorithm')
    version = config.get('version')
    paths = config.get('paths', {})
    params = config.get('parameters', {})
    options = config.get('options', {})
    output_path = options.get('output_path')
    loader_type = options.get('loader_type', 'numpy')
    save_type = options.get('saver_type', 'numpy')
    validate = options.get('validate', False)
    input_hook_str = options.get('input_hook')
    output_hook_str = options.get('output_hook')
    verbose_cfg = options.get('verbose', verbose)
    if not algo_key or not version or not output_path:
        print("ERROR: Config file must specify 'algorithm', 'version', and 'options.output_path'.")
        sys.exit(1)
    if algo_key not in get_available_algorithms():
        print(f"ERROR: Algorithm '{algo_key}' not defined or registered.")
        sys.exit(1)
    if version not in get_available_versions(algo_key):
        print(f"ERROR: Version '{version}' not available for algorithm '{algo_key}'.")
        sys.exit(1)
    input_hook_func = None
    if input_hook_str:
        try: input_hook_func = eval(input_hook_str, {"np": np}); assert callable(input_hook_func)
        except Exception as e: print(f"ERROR evaluating input_hook: {e}. Exiting."); sys.exit(1)
    output_hook_func = None
    if output_hook_str:
        try: output_hook_func = eval(output_hook_str, {"np": np}); assert callable(output_hook_func)
        except Exception as e: print(f"ERROR evaluating output_hook: {e}. Exiting."); sys.exit(1)
    run_fusion_logic(algo_key, version, paths, params, output_path, loader_type, save_type,
                     validate, input_hook_func, output_hook_func, verbose_cfg)


def run_fusion_logic(algo_key, version, paths, params, output_path, loader_type, save_type,
                     validate, input_hook_func, output_hook_func, verbose):
    """Core logic to instantiate model and run fusion."""
    """实例化模型和运行融合的核心逻辑。"""
    overall_timer = Timer(f"{algo_key} v{version} Process", verbose=verbose)
    with overall_timer:
        instance = None
        try:
            # 1. Instantiate Model Implementation
            print(f"INFO: Instantiating model: {algo_key} version {version}")
            instance = create_model_instance(algo_key, version, params, verbose)
            instance.input_hook = input_hook_func
            instance.output_hook = output_hook_func
            # Pass clipping params if needed (though handled by output_hook now or postprocess)
            # instance.clip_output = ... # Set based on args if added

            # 2. Load and Preprocess Data using the instance method
            print("INFO: Loading and preprocessing input data...")
            # The prepare_inputs method now handles loading, common preprocessing,
            # and algorithm-specific preprocessing.
            instance.prepare_inputs(paths_dict=paths, loader_type=loader_type)
            print("INFO: Preprocessing complete.")

            # 3. Run Core Algorithm
            print("INFO: Running core fusion algorithm...")
            with Timer("Algorithm Execution", indent=1, verbose=verbose):
                instance.run() # Populates instance.result
                print("INFO: Core algorithm execution complete.")

            # 4. Postprocess
            print("INFO: Postprocessing result...")
            with Timer("Postprocessing", indent=1, verbose=verbose):
                instance.postprocess() # Applies specific postprocessing + common hooks/clipping
                print("INFO: Postprocessing complete.")

            # 5. Save Result
            # Construct full output path
            try:
                first_path = next((p for p in paths.values() if p is not None), None)
                if first_path:
                    dataset_name = os.path.basename(os.path.dirname(os.path.dirname(first_path)))
                else:
                    dataset_name = "unknown_dataset"
            except Exception:
                dataset_name = "unknown_dataset"
                warnings.warn("Unable to determine dataset name from paths. Using 'unknown_dataset'.")
            output_dir = os.path.join(cfg.BASE_PATH, cfg.get_predictions_dir(algo_key), dataset_name)
            final_output_path = os.path.join(output_dir, os.path.basename(output_path))
            print(f"INFO: Saving prediction to {final_output_path}...")
            output_profile = instance.get_profile_for_output()
            with Timer(f"Saving Prediction ({save_type})", indent=1, verbose=verbose):
                saver.save_prediction(final_output_path, instance.get_result(), save_type, output_profile)
                print(f"INFO: Prediction saved successfully.")

            # 6. Validate (Optional)
            # Use the preprocessed target and mask from the instance's input_data
            target_data_processed = instance.input_data.get('target')
            mask_data_processed = instance.input_data.get('mask')
            if validate and target_data_processed is not None and mask_data_processed is not None:
                print("INFO: Performing validation...")
                with Timer("Validation", indent=1, verbose=verbose):
                    metrics.calculate_metrics(
                        target_data_processed, # CHW, [0,1]
                        instance.get_result(), # CHW, [0,1]
                        mask_data_processed,   # HW, bool
                        channel_names=cfg.DEFAULT_CHANNELS_NAME,
                        max_val=cfg.INTERNAL_MAX_VAL
                    )
                    print("INFO: Validation complete.")
            elif validate:
                print("INFO: Validation skipped: Target or Mask data not available after preprocessing.")

        # ... (except blocks remain the same) ...
        except FileNotFoundError as e: print(f"\nERROR: Input file not found - {e}"); sys.exit(1)
        except ValueError as e: print(f"\nERROR: Configuration or Value Error - {e}\n{traceback.format_exc()}"); sys.exit(1)
        except Exception as e: print(f"\nERROR: An unexpected error occurred: {e}\n{traceback.format_exc()}"); sys.exit(1)
        finally: del instance; cfg.clear_cuda_cache()

def main_cli():
    find_and_register_implementations()
    available_algorithms = get_available_algorithms()
    if not available_algorithms: print("ERROR: No algorithms found."); sys.exit(1)
    parser = argparse.ArgumentParser(description="Spatiotemporal Fusion CLI Runner", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", type=str, default=None, help="Path to YAML configuration file to run.")
    parser.add_argument("--list_algorithms", action="store_true", help="List available algorithms and versions.")
    parser.add_argument("-a", "--algorithm", choices=available_algorithms, help="Fusion algorithm to use.")
    parser.add_argument("-v", "--version", type=str, help="Implementation version (e.g., cuda_v1, cpu).")
    parser.add_argument("-o", "--output", help="Output file path (.npy or .tif).")
    parser.add_argument("--loader", default="numpy", choices=["numpy", "gdal"], help="Input data loader type.")
    parser.add_argument("--saver", default="numpy", choices=["numpy", "gdal"], help="Output data save type.")
    parser.add_argument("--validate", action="store_true", help="Perform validation if target is provided.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    parser.add_argument("--input_hook", type=str, default=None, help="Lambda function string for input preprocessing. Ex: 'lambda x: x/10k'")
    parser.add_argument("--output_hook", type=str, default=None, help="Lambda function string for output postprocessing. Ex: 'lambda x: x*10k'")
    parser.add_argument("--paths", type=str, default=None, help="Paths as YAML string '{\"key\": \"path\", ...}' or specify individually.")
    parser.add_argument("--params", type=str, default=None, help="Parameters as YAML string '{\"key\": value, ...}' or specify individually.")
    args = parser.parse_args()

    if args.list_algorithms:
        print("Available Algorithms and Versions:")
        definitions = load_algorithm_definitions()
        for key, defn in definitions.items():
            display = defn.get('display_name', key); versions = defn.get('versions', [])
            print(f"  - {key} ({display}): {', '.join(versions)}")
        sys.exit(0)

    if args.config:
        run_from_config(args.config, args.verbose)
    elif args.algorithm and args.version and args.output:
        print("INFO: Running from command-line arguments.")
        cli_paths = {}; cli_params = {}
        if args.paths:
            try: cli_paths = yaml.safe_load(args.paths); assert isinstance(cli_paths, dict)
            except: print("ERROR: Invalid YAML format for --paths."); sys.exit(1)
        if args.params:
            try: cli_params = yaml.safe_load(args.params); assert isinstance(cli_params, dict)
            except: print("ERROR: Invalid YAML format for --params."); sys.exit(1)
        if not cli_paths: print("ERROR: Input paths must be provided via --paths YAML string."); sys.exit(1)
        input_hook_func = None
        if args.input_hook:
            try: input_hook_func = eval(args.input_hook, {"np": np}); assert callable(input_hook_func)
            except: print(f"Error evaluating input_hook: {args.input_hook}. Exiting."); sys.exit(1)
        output_hook_func = None
        if args.output_hook:
            try:
                output_hook_func = eval(args.output_hook, {"np": np})
                assert callable(output_hook_func)
            except:
                print(f"Error evaluating output_hook: {args.output_hook}. Exiting.");
                sys.exit(1)
        run_fusion_logic(args.algorithm, args.version, cli_paths, cli_params, args.output,
                         args.loader, args.saver, args.validate,
                         input_hook_func, output_hook_func, args.verbose)
    else:
        print("Usage Error: Either provide --config OR (--algorithm, --version, --output, --paths).")
        print("Use --list_algorithms to see available options.")
        parser.print_help(); sys.exit(1)

if __name__ == "__main__":
    main_cli()
