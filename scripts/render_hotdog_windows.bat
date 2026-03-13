@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=g:\anaconda_Envs\nerfstudio"
set "PATH=g:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
set "PYTHONIOENCODING=utf-8"

rem ===== 渲染图片数量（-1 表示全部渲染） =====
set MAX_IMAGES=20

rem  --config-path "G:\vscode_git\UnMix-NeRF-1\outputs\hotdog-t0.4-k6-specular\unmixnerf\2026-03-09_094818\config.yml"
"g:\anaconda_Envs\nerfstudio\python.exe" scripts/render_outputs.py ^
  --config-path "G:\vscode_git\UnMix-NeRF-1\outputs\hotdog-t0.4-k6-specular\unmixnerf\2026-03-09_094818\config.yml" ^
  --max-images %MAX_IMAGES%

endlocal
