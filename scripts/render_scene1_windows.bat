@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=g:\anaconda_Envs\nerfstudio"
set "PATH=g:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
set "PYTHONIOENCODING=utf-8"

rem ===== Max images to render; use -1 for all =====
set MAX_IMAGES=20

rem --config-path is updated by train_then_render_scene1.bat
"g:\anaconda_Envs\nerfstudio\python.exe" scripts/render_outputs.py ^
  --config-path "G:\vscode_git\UnMix-NeRF-1\outputs\scene1-t0.4-k6-specular\unmixnerf\LATEST\config.yml" ^
  --max-images %MAX_IMAGES%

endlocal
