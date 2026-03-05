#!/bin/bash

# Basic script to run the fusion CLI using a config file

# Default config file path (can be overridden)
CONFIG_FILE="examples/configs/starfm_example.yaml"
VERBOSE_FLAG=""

# --- Argument Parsing (Simple) ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -c|--config) CONFIG_FILE="$2"; shift ;;
        -v|--verbose) VERBOSE_FLAG="--verbose" ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

# --- Environment Setup (Optional) ---
# Activate virtual environment if needed
# source /path/to/your/venv/bin/activate

# Set data path if needed (overrides config_global.py default)
# export STF_DATA_PATH="/path/to/your/datasets"

# --- Execution ---
echo "Running fusion with config: ${CONFIG_FILE}"
# Assuming the script is run from the project root directory
python examples/run_fusion_cli.py --config "${CONFIG_FILE}" ${VERBOSE_FLAG}

# Check exit status
if [ $? -ne 0 ]; then
    echo "Fusion script failed."
    exit 1
else
    echo "Fusion script completed."
    exit 0
fi