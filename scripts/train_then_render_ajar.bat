@echo off
setlocal enabledelayedexpansion

if not defined MAX_RENDER set "MAX_RENDER=20"
for %%I in ("%~dp0..") do set "PROJECT_ROOT=%%~fI"
set "EXPERIMENT_NAME=ajar-t0.4-k6-specular"
set "DATA_PATH=%PROJECT_ROOT%\data\processed\ajar"
set "OUTPUT_BASE=%PROJECT_ROOT%\outputs\%EXPERIMENT_NAME%\unmixnerf"
set "PYTHON_EXE=g:\anaconda_Envs\nerfstudio\python.exe"
set "NS_TRAIN_EXE=g:\anaconda_Envs\nerfstudio\Scripts\ns-train.exe"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=g:\anaconda_Envs\nerfstudio"
set "PATH=g:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
set "PYTHONIOENCODING=utf-8"

pushd "%PROJECT_ROOT%" || exit /b 1

echo ============================================
echo   Step 1: Training...
echo   Experiment: %EXPERIMENT_NAME%
echo   Data:       %DATA_PATH%
echo ============================================

"%NS_TRAIN_EXE%" unmixnerf ^
  --steps_per_save 1000 ^
  --steps_per_eval_batch 500 ^
  --steps_per_eval_all_images 25000 ^
  --log-gradients True ^
  --optimizers.fields.scheduler.max-steps 30000 ^
  --pipeline.num_classes 7 ^
  --pipeline.model.cone-angle 0.004 ^
  --pipeline.model.eval-num-rays-per-chunk 512 ^
  --pipeline.model.grid-resolution 128 ^
  --pipeline.model.grid-levels 4 ^
  --pipeline.model.implementation tcnn ^
  --pipeline.model.background-color random ^
  --pipeline.model.load_vca True ^
  --pipeline.model.log2-hashmap-size 19 ^
  --pipeline.model.max-res 2048 ^
  --pipeline.model.method rgb+spectral ^
  --pipeline.model.pred_specular True ^
  --pipeline.model.spectral_loss_weight 5.0 ^
  --pipeline.model.temperature 0.4 ^
  --pipeline.datamanager.images-on-gpu True ^
  --pipeline.datamanager.train-num-rays-per-batch 4096 ^
  --output-dir "%PROJECT_ROOT%\outputs" ^
  --experiment-name "%EXPERIMENT_NAME%" ^
  --vis tensorboard ^
  unmix-data-parser-config ^
  --data "%DATA_PATH%"

if errorlevel 1 (
  popd
  exit /b 1
)

echo.
echo ============================================
echo   Training finished. Finding latest output...
echo ============================================

if not exist "%OUTPUT_BASE%" (
  echo ERROR: Output directory not found: %OUTPUT_BASE%
  popd
  exit /b 1
)

set "LATEST_DIR="
for /f "delims=" %%d in ('dir /b /ad /o-n "%OUTPUT_BASE%"') do (
  if not defined LATEST_DIR set "LATEST_DIR=%%d"
)

if not defined LATEST_DIR (
  echo ERROR: No training output folder found in %OUTPUT_BASE%
  popd
  exit /b 1
)

set "CONFIG_PATH=%OUTPUT_BASE%\%LATEST_DIR%\config.yml"

echo Found latest run: %LATEST_DIR%
echo Config path: %CONFIG_PATH%

if not exist "%CONFIG_PATH%" (
  echo ERROR: config.yml not found at %CONFIG_PATH%
  popd
  exit /b 1
)

echo.
echo ============================================
echo   Step 2: Rendering outputs...
echo   Max images: %MAX_RENDER%
echo ============================================

"%PYTHON_EXE%" "%PROJECT_ROOT%\scripts\render_outputs.py" ^
  --config-path "%CONFIG_PATH%" ^
  --max-images %MAX_RENDER% ^
  --split eval

if errorlevel 1 (
  popd
  exit /b 1
)

echo.
echo ============================================
echo   All done!
echo   Training output:  %OUTPUT_BASE%\%LATEST_DIR%\
echo   Rendered images:  %OUTPUT_BASE%\%LATEST_DIR%\rendered_outputs\
echo ============================================

popd
endlocal
