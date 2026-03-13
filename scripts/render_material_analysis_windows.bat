@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=G:\anaconda_Envs\nerfstudio"
set "PATH=G:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
set "PYTHONIOENCODING=utf-8"

rem ===== User-editable settings =====
set "RESULT_DIR=G:\vscode_git\UnMix-NeRF-1\output_remote\2026-03-07_193256"
set "CONFIG_PATH=%RESULT_DIR%\config.yml"
set "SPLIT=eval"
set "MAX_IMAGES=5"
set "EPS=1e-6"
set "GRADIENT_AGGREGATION=l2"
set "OUTPUT_DIR=%RESULT_DIR%\rendered_outputs_material_analysis"

echo ============================================
echo  Rendering Material Analysis Maps
echo ============================================
echo Result dir: %RESULT_DIR%
echo Config path: %CONFIG_PATH%
echo Split: %SPLIT%
echo Max images: %MAX_IMAGES%
echo Output dir: %OUTPUT_DIR%
echo.

"G:\anaconda_Envs\nerfstudio\python.exe" G:\vscode_git\UnMix-NeRF-1\scripts\render_material_analysis.py ^
  --config-path "%CONFIG_PATH%" ^
  --split %SPLIT% ^
  --max-images %MAX_IMAGES% ^
  --eps %EPS% ^
  --gradient-aggregation %GRADIENT_AGGREGATION% ^
  --output-dir "%OUTPUT_DIR%"

echo.
echo ============================================
echo  Done
echo ============================================

endlocal
