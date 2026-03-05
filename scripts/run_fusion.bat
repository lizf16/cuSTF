@echo off
REM Basic script to run the fusion CLI using a config file

REM Default config file path (can be overridden)
set CONFIG_FILE=..\examples\configs\estarfm_example.yaml
set VERBOSE_FLAG=

REM --- Argument Parsing (Simple) ---
:ArgLoop
if "%1"=="" goto EndArgs
if /I "%1"=="-c" set CONFIG_FILE=%2 & shift & shift & goto ArgLoop
if /I "%1"=="--config" set CONFIG_FILE=%2 & shift & shift & goto ArgLoop
if /I "%1"=="-v" set VERBOSE_FLAG=--verbose & shift & goto ArgLoop
if /I "%1"=="--verbose" set VERBOSE_FLAG=--verbose & shift & goto ArgLoop
echo Unknown parameter passed: %1
exit /b 1
goto ArgLoop
:EndArgs

REM --- Environment Setup (Optional) ---
REM Activate virtual environment if needed
REM call \path\to\your\venv\Scripts\activate.bat

REM Set data path if needed (overrides config_global.py default)
REM set STF_DATA_PATH=C:\path\to\your\datasets

REM --- Execution ---
echo Running fusion with config: %CONFIG_FILE%
REM Assuming the script is run from the project root directory
D:/anaconda3/envs/dl/python.exe ../examples/run_fusion_cli.py --config "%CONFIG_FILE%" %VERBOSE_FLAG%

REM Check exit status
if %errorlevel% neq 0 (
    echo Fusion script failed.
    exit /b 1
) else (
    echo Fusion script completed.
    exit /b 0
)