@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=g:\anaconda_Envs\nerfstudio"
set "PATH=g:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
REM set "CUDA_LAUNCH_BLOCKING=1"

REM Reconstructed from output_remote\2026-03-07_193256\config.yml.
REM Only keeps parameters that differ from the current local unmixnerf defaults.
"g:\anaconda_Envs\nerfstudio\Scripts\ns-train.exe" unmixnerf ^
  --steps_per_save 1000 ^
  --steps_per_eval_batch 500 ^
  --steps_per_eval_all_images 25000 ^
  --log-gradients True ^
  --optimizers.fields.scheduler.max-steps 30000 ^
  --pipeline.num_classes 6 ^
  --pipeline.model.cone-angle 0.004 ^
  --pipeline.model.eval-num-rays-per-chunk 512 ^
  --pipeline.model.grid-resolution 128 ^
  --pipeline.model.grid-levels 4 ^
  --pipeline.model.implementation tcnn ^
  --pipeline.model.load_vca True ^
  --pipeline.model.log2-hashmap-size 19 ^
  --pipeline.model.max-res 2048 ^
  --pipeline.model.method rgb+spectral ^
  --pipeline.model.pred_specular True ^
  --pipeline.model.spectral_loss_weight 5.0 ^
  --pipeline.model.temperature 0.3 ^
  --pipeline.datamanager.images-on-gpu True ^
  --pipeline.datamanager.train-num-rays-per-batch 4096 ^
  --data data/processed/hotdog ^
  --experiment-name hotdog-t0.4-k6-specular ^
  --vis tensorboard

endlocal
