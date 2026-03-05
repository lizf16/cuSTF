# cuSTF API Documentation 📚

**(Replace `cuSTF` with your chosen library name throughout)**

Welcome to the API documentation for **cuSTF**, a high-performance, extensible Python framework for CUDA-accelerated spatiotemporal fusion of remote sensing data.

This document details the structure, modules, classes, and functions available for users and developers.

## Table of Contents

1.  [Overview & Core Concepts](#overview--core-concepts)
2.  [Project Structure](#project-structure)
3.  [High-Level Usage (Models API)](#high-level-usage-models-api)
    *   [Model Instantiation](#model-instantiation)
    *   [Running Predictions (`model.predict`)](#running-predictions-modelpredict)
4.  [Module Reference](#module-reference)
    *   [`cuSTF.config_global`](#cuSTFconfig_global)
    *   [`cuSTF.dataio`](#cuSTFdataio)
        *   [`loader.py`](#dataioloaderpy)
        *   [`saver.py`](#dataiosaverpy)
    *   [`cuSTF.preprocessing`](#cuSTFpreprocessing)
        *   [`scaling.py`](#preprocessingscalingpy)
        *   [`padding.py`](#preprocessingpaddingpy)
        *   [`resampling.py`](#preprocessingresamplingpy)
        *   [`similarity.py`](#preprocessingsimilaritypy)
    *   [`cuSTF.validation`](#cuSTFvalidation)
        *   [`metrics.py`](#validationmetricspy)
    *   [`cuSTF.models`](#cuSTFmodels)
        *   [`registry.py`](#modelsregistrypy)
        *   [`base_model.py`](#modelsbase_modelpy)
        *   [Specific Models (`starfm.py`, etc.)](#modelsspecific-models-starfmpy-etc)
    *   [`cuSTF.algorithms`](#cuSTFalgorithms)
        *   [YAML Definitions (`definitions/`)](#algorithmsyaml-definitions-definitions)
        *   [Implementations (`<algo_name>/`)](#algorithmsimplementations-algo_name)
    *   [`cuSTF.utils`](#cuSTFutils)
        *   [`timer.py`](#utilstimerpy)
        *   [`config_parser.py`](#utilsconfig_parserpy)
    *   [`cuSTF.gui`](#cuSTFgui)
        *   [`main_window.py`](#guimain_windowpy)
5.  [Extending cuSTF (Adding Algorithms)](#extending-cuSTF-adding-algorithms)
6.  [`setup.py`](#setuppy)

---

## Overview & Core Concepts

cuSTF provides a structured way to perform spatiotemporal fusion using different algorithms and implementations (CPU, CUDA).

*   **Algorithms:** Defined by YAML files specifying inputs, parameters, and available versions.
*   **Implementations:** Python classes (`BaseModelImplementation`) containing the actual logic (`preprocess`, `run`, `postprocess`) for a specific algorithm version (e.g., `STARFM_CUDA_V1`). Kernels (like Numba CUDA functions) reside within these implementation files.
*   **Registry:** Dynamically discovers and manages available algorithm implementations.
*   **Models API:** High-level functions (`create_model_instance`) provide easy access to run fusion tasks without needing to know the internal implementation details.
*   **Configuration:** Global settings in `config_global.py`, algorithm specifics in YAML definitions, and runtime options via CLI/GUI or YAML config files.
*   **Modularity:** Components like data I/O, preprocessing, and validation are separated for clarity and reuse.

---

## Project Structure

```
cuSTF/
├── cuSTF/      # Main package source
│   ├── algorithms/             # Algorithm implementations & definitions
│   │   ├── definitions/*.yaml  # Algorithm definitions
│   │   └── <algo_name>/        # Folder for each algorithm
│   │       └── <impl_name>.py  # Specific implementation (e.g., starfm_cuda_v1.py)
│   ├── core/                   # Common low-level components (e.g., common_kernels.py)
│   ├── dataio/                 # Data loading & saving
│   ├── models/                 # High-level API & Registry
│   ├── preprocessing/          # Preprocessing steps
│   ├── validation/             # Validation metrics
│   ├── utils/                  # Utility functions
│   ├── gui/                    # Graphical User Interface
│   ├── config_global.py        # Global configuration
│   └── __init__.py             # Package initializer
├── examples/                   # Usage examples
│   ├── configs/*.yaml          # Example run configurations
│   ├── run_fusion_cli.py       # Command-line runner
│   └── run_fusion_gui.py       # GUI launcher
├── scripts/                    # Runner scripts (.sh, .bat)
├── README.md                   # This file
├── requirements.txt            # Dependencies
└── setup.py                    # Packaging script
```

---

## High-Level Usage (Models API)

The primary way to use the library programmatically is through the model registry.

### Model Instantiation

Use `create_model_instance` from the registry to get a ready-to-use model implementation object.

```python
from cuSTFold.models import create_model_instance, get_available_algorithms, get_available_versions

# List available algorithms and their versions
print("Available Algorithms:", get_available_algorithms())
print("Versions for STARFM:", get_available_versions('starfm'))

# Define parameters for the chosen algorithm and version
# These usually correspond to the 'parameters' section in the YAML definition
starfm_params = {
    'window_size': 51,
    'uncertainty_fine': 0.03,
    'uncertainty_coarse': 0.03,
    'num_classes': 5
}

# Create an instance
try:
    # Specify algorithm key, version key, parameters, and verbosity
    starfm_model_cuda = create_model_instance(
        algo_key='starfm',
        version='cuda_v1',
        params=starfm_params,
        verbose=True
    )
    print("Model instance created successfully!")
except ValueError as e:
    print(f"Error creating model instance: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")

```

### Running Predictions (`model.predict`)

While the `BaseModelImplementation` defines `preprocess`, `run`, `postprocess`, these are typically called internally. For convenience, specific model classes (like `STARFM` if you create one inheriting from `BaseModelImplementation` and adding a `predict` method) or a helper function could wrap the process.

*Self-Correction:* The previous `BaseModel` structure was slightly different. The current structure uses `BaseModelImplementation` which is instantiated directly by the registry. A high-level `predict` function wrapping the `set_inputs`, `preprocess`, `run`, `postprocess`, `save`, `validate` steps is better placed in the **runner scripts** (`run_fusion_cli.py`, `run_fusion_gui.py`) or potentially in a new high-level API module if desired, rather than within `BaseModelImplementation` itself.

The `run_fusion_logic` function inside `examples/run_fusion_cli.py` demonstrates this high-level workflow:

```python
# Simplified workflow from run_fusion_cli.py run_fusion_logic

# 1. Instantiate Model
instance = create_model_instance(algo_key, version, params, verbose)
instance.input_hook = input_hook_func # Assign hooks if any
instance.output_hook = output_hook_func

# 2. Load Data
loaded = loader.load_fusion_inputs(paths, loader_type)
instance.set_inputs(...) # Pass loaded data and profiles

# 3. Preprocess
instance._preprocess_common(...) # Apply common scaling/hooks
instance.preprocess()          # Apply algorithm-specific preprocessing

# 4. Run Core Algorithm
instance.run()                 # Executes the main algorithm logic

# 5. Postprocess
instance.postprocess()         # Applies clipping/output hooks

# 6. Save Result
output_profile = instance.get_profile_for_output()
saver.save_prediction(output_path, instance.get_result(), save_type, output_profile)

# 7. Validate (Optional)
# ... validation logic using instance.input_data['target'], instance.input_data['mask'], instance.get_result() ...
```

---

## Module Reference

### `cuSTF.config_global`

*(File: `cuSTF/config_global.py`)*

Contains global configuration constants used throughout the library.

*   `BASE_PATH`: Default root directory for datasets.
*   `PREDICTIONS_BASE_DIR`: Default base directory for saving results.
*   `T_FLOAT`: Default NumPy float type (`np.float32`).
*   `IMG_NODATA`: Default NoData value.
*   `SCALE_FACTOR_ADD`, `SCALE_FACTOR_MUL`: Default scaling parameters for `[-1, 1]` to `[0, 1]`.
*   `INTERNAL_MIN_VAL`, `INTERNAL_MAX_VAL`: Default internal data range (`[0, 1]`).
*   `DEFAULT_CHANNELS_NAME`: Default list of channel names.
*   `ALGORITHM_NAME_*`, `PREDS_DIR_*`: Default names and output subdirectories for algorithms.
*   `*_WINDOW_SIZE`, `*_UNCERTAINTY_*`, etc.: Default algorithm parameters.
*   `*_MID_IDX`, `*_SPEC_UNCERTAINTY`, etc.: Derived constants.
*   `CUDA_BLOCK_DIM_*`: Default CUDA block dimensions.
*   `clear_cuda_cache()`: Utility function to clear Numba's CUDA context.
*   `get_predictions_dir()`: Utility function to construct output paths.

### `cuSTF.dataio`

Handles data input and output.

#### `loader.py`

*   `load_numpy(filepath)`: Loads a `.npy` file.
*   `load_gdal(filepath)`: Loads a GDAL-compatible raster, returns `(data, profile)`. Requires GDAL.
*   `load_image(filepath, loader_type='numpy')`: Loads a single image (NumPy or GDAL), ensures CHW format, returns `(data, profile)`.
*   `load_fusion_inputs(paths_dict, loader_type='numpy')`: Loads multiple input files specified in `paths_dict`, returns a dictionary of loaded data arrays and profiles. Handles optional inputs (value=None).

#### `saver.py`

*   `save_numpy(filepath, data)`: Saves data to `.npy`.
*   `save_gdal(filepath, data, profile)`: Saves data to GeoTIFF using metadata from `profile`. Requires GDAL.
*   `save_prediction(filepath, data, save_type='numpy', profile=None)`: Saves prediction using specified format.

### `cuSTF.preprocessing`

Contains data preprocessing functions.

#### `scaling.py`

*   `scale_to_01(data, add, mul)`: Scales data to `[0, 1]` (default assumes input `[-1, 1]`).
*   `scale_from_01(data, add, mul)`: Inverse scaling from `[0, 1]` to original range.

#### `padding.py`

*   `pad_image(image, pad_width_hw, mode='reflect', constant_values=0)`: Pads 2D/3D arrays (handles CHW/HWC detection).

#### `resampling.py`

*   `downscale_local_mean(image_hwc, scale_factor)`: Downscales HWC image using local mean. Requires `scikit-image`.
*   `resize_image_cpu(image, output_shape, order=1, anti_aliasing=True)`: Resizes image using CPU interpolation (bilinear, cubic, etc.). Requires `scikit-image`.

#### `similarity.py`

*   `calculate_similarity_threshold(fine_image_chw, num_classes)`: Calculates STARFM similarity thresholds based on standard deviation.
*   `spectral_distance(im0_chw, im1_chw)`: Calculates difference and distance (`abs(diff) + 1`).
*   `spatial_distance_weights(window_size)`: Calculates spatial distance weights (`1 + d/mid`) for a window.

### `cuSTF.validation`

Contains functions for evaluating prediction accuracy.

#### `metrics.py`

*   `calculate_rmse(target_valid, prediction_valid)`: Calculates RMSE on 1D valid pixel arrays. Uses `sewar` if available.
*   `calculate_ssim(target_ch_masked, prediction_ch_masked, max_val=1.0)`: Calculates SSIM for a single 2D channel. Requires `sewar`.
*   `calculate_mae_perc(target_valid, prediction_valid)`: Calculates MAE% on 1D valid pixel arrays.
*   `calculate_metrics(target_chw, prediction_chw, mask_hw, channel_names=None, max_val=1.0)`: Calculates all metrics per channel and averages, returning a results dictionary.

### `cuSTF.models`

Defines the high-level model structure and registry.

#### `registry.py`

*   `register_algorithm(algo_key, version, implementation_class)`: Manually registers an implementation.
*   `find_and_register_implementations()`: Automatically discovers and registers implementations from the `algorithms/` directory based on naming conventions and YAML definitions. Called automatically on import.
*   `get_implementation_class(algo_key, version)`: Retrieves the class for a specific algorithm and version.
*   `create_model_instance(algo_key, version, params, verbose=True)`: Creates an instance of the specified algorithm implementation class, passing parameters. **This is the main entry point for creating models.**
*   `get_available_algorithms()`: Returns a list of registered algorithm keys.
*   `get_available_versions(algo_key)`: Returns a list of registered versions for an algorithm.

#### `base_model.py`

*   `BaseModelImplementation(ABC)`: Abstract base class that all algorithm implementations (e.g., `STARFM_CUDA_V1`) must inherit from. Defines the required methods:
    *   `__init__(self, params, verbose=True)`: Constructor taking parameters.
    *   `set_inputs(self, input_data, profiles=None)`: Method to receive loaded data.
    *   `preprocess(self)`: Abstract method for algorithm-specific preprocessing.
    *   `run(self)`: Abstract method to execute the core algorithm logic (populates `self.result`).
    *   `postprocess(self)`: Abstract method for postprocessing (modifies `self.result`).
    *   `get_result(self)`: Returns the final prediction.
    *   `get_profile_for_output(self)`: Tries to find a suitable GDAL profile.
    *   Includes internal `_log` helper and attributes like `self.input_hook`, `self.output_hook`.

#### Specific Models (`starfm.py`, etc.)

These files are **no longer needed** in the revised structure. The logic previously in `models/starfm.py` is now part of `algorithms/starfm/starfm_cuda_v1.py` (the `STARFM_CUDA_V1` class inheriting from `BaseModelImplementation`).

### `cuSTF.algorithms`

Contains the core logic and definitions for each algorithm.

#### YAML Definitions (`definitions/`)

*   `*.yaml`: Files defining algorithm metadata:
    *   `display_name`: Name for GUI/logs.
    *   `versions`: List of implemented version keys (e.g., `cpu`, `cuda_v1`). Must match implementation filenames/registry keys.
    *   `inputs`: Dictionary with `required` and `optional` sub-dictionaries. Keys are logical input names (e.g., `F_t0`, `mask_t1`), values are descriptions for the GUI/CLI help.
    *   `parameters`: Dictionary defining algorithm parameters. Each parameter key has:
        *   `type`: `int`, `float`, `bool`, `choice`, `str`.
        *   `default`: Default value.
        *   `description`: Description for GUI/CLI help.
        *   `min`, `max`, `step`, `decimals` (for numeric types).
        *   `choices` (list for `choice` type).

#### Implementations (`<algo_name>/`)

*   `<impl_name>.py` (e.g., `starfm_cuda_v1.py`): Contains a class inheriting from `BaseModelImplementation` (e.g., `STARFM_CUDA_V1`). This class implements the `preprocess`, `run`, and `postprocess` methods for that specific algorithm version. Any CUDA kernels used by this implementation should reside within this file or be imported from `core.common_kernels`.

### `cuSTF.utils`

General utility functions.

#### `timer.py`

*   `Timer`: Context manager for timing code blocks.

#### `config_parser.py`

*   `load_algorithm_definitions()`: Loads all YAML definitions.
*   `get_algorithm_definition(algo_key)`: Gets definition for one algorithm.
*   `get_available_algorithms()`: Lists available algorithm keys.
*   `get_display_name(algo_key)`: Gets display name.
*   `get_available_versions(algo_key)`: Lists available versions.

### `cuSTF.gui`

Graphical User Interface components.

#### `main_window.py`

*   `FusionThread`: QThread for running fusion in the background.
*   `DonationDialog`: Simple dialog to display QR code.
*   `BackgroundWidget`: Custom widget for background image/gradient.
*   `FusionApp`: The main application window class. Dynamically builds the UI based on selected algorithm's YAML definition. Handles user interaction, parameter setting, execution, logging, and theme switching.

---

## Extending cuSTF (Adding Algorithms)

Adding a new algorithm (e.g., "MyAlgo") involves these steps:

1.  **Create Definition:** Add `algorithms/definitions/myalgo.yaml` defining its name, inputs, parameters, and intended versions (e.g., `cuda_v1`).
2.  **Create Implementation Folder:** Create `algorithms/myalgo/`.
3.  **Implement:** Create `algorithms/myalgo/myalgo_cuda_v1.py` (or `myalgo_cpu.py`).
    *   Define a class `MyAlgo_CUDA_V1(BaseModelImplementation)`.
    *   Implement `__init__`, `preprocess`, `run`, `postprocess`.
    *   Include any Numba CUDA kernels within this file or `core/common_kernels.py`.
4.  **Register (Automatic):** The `registry.py` should automatically find and register your new implementation when the library is imported, provided the naming convention (`myalgo_cuda_v1.py`) and inheritance (`BaseModelImplementation`) are correct, and the version (`cuda_v1`) is listed in `myalgo.yaml`.
5.  **Test:** Use the CLI or GUI to select and run "MyAlgo".

---

**To use `setup.py`:**

1.  Create a `MANIFEST.in` file in the root directory to include non-code files:
    ```
    # MANIFEST.in
    include cuSTF/algorithms/definitions/*.yaml
    include cuSTF/gui/icons/*.png
    include cuSTF/gui/*.png
    include README.md
    include requirements.txt
    recursive-include examples *
    recursive-include scripts *
    ```
2.  Run `pip install .` to install the package in your environment.
3.  Run `pip install -e .` for development mode (changes reflect immediately).
4.  Run `python setup.py sdist bdist_wheel` to build distribution packages.

This documentation and `setup.py` provide a solid foundation for sharing and using your cuSTF library.