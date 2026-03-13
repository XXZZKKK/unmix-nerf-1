@echo off
setlocal enabledelayedexpansion

echo ============================================
echo  Step 1: Running training...
echo ============================================

call "G:\vscode_git\UnMix-NeRF-1\scripts\run_scene1_full_windows2.bat"

if errorlevel 1 (
    echo.
    echo ERROR: Training failed. Aborting render step.
    exit /b 1
)

echo.
echo ============================================
echo  Training finished. Finding latest output...
echo ============================================

REM Find the latest timestamp folder under outputs\scene1-t0.4-k6-specular\unmixnerf\
REM Sort by name descending (/o-n) since folder names are timestamps (YYYY-MM-DD_HHMMSS)
set "OUTPUT_BASE=G:\vscode_git\UnMix-NeRF-1\outputs\scene1-t0.4-k6-specular\unmixnerf"
set "LATEST_DIR="

for /f "delims=" %%d in ('dir /b /ad /o-n "%OUTPUT_BASE%"') do (
    if not defined LATEST_DIR set "LATEST_DIR=%%d"
)

if not defined LATEST_DIR (
    echo ERROR: No training output folder found in %OUTPUT_BASE%
    exit /b 1
)

set "CONFIG_PATH=%OUTPUT_BASE%\%LATEST_DIR%\config.yml"

echo Found latest run: %LATEST_DIR%
echo Config path: %CONFIG_PATH%

if not exist "%CONFIG_PATH%" (
    echo ERROR: config.yml not found at %CONFIG_PATH%
    exit /b 1
)

REM Update render_scene1_windows.bat with the new config path using PowerShell helper
set "RENDER_SCRIPT=G:\vscode_git\UnMix-NeRF-1\scripts\render_scene1_windows.bat"

powershell -ExecutionPolicy Bypass -File "G:\vscode_git\UnMix-NeRF-1\scripts\update_render_path.ps1" -RenderScript "%RENDER_SCRIPT%" -NewConfigPath "%CONFIG_PATH%"

echo.
echo render_scene1_windows.bat updated successfully.
echo.
echo ============================================
echo  Step 2: Running render...
echo ============================================

call "%RENDER_SCRIPT%"

echo.
echo ============================================
echo  All done!
echo ============================================

endlocal
