@echo off
setlocal

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

set "CUDA_HOME=g:\anaconda_Envs\nerfstudio"
set "PATH=g:\anaconda_Envs\nerfstudio\bin;%PATH%"
set "CUDA_VISIBLE_DEVICES=0"
REM set "CUDA_LAUNCH_BLOCKING=1"

"g:\anaconda_Envs\nerfstudio\Scripts\ns-train.exe" unmixnerf ^
  --steps_per_save 2000 ^
  --save_only_latest_checkpoint True ^
  --machine.seed 42 ^
  --log-gradients False ^
  --steps_per_eval_batch 5000 ^
  --steps_per_eval_image 5000 ^
  --steps_per_eval_all_images 5000 ^
  --pipeline.num_classes 6 ^
  --pipeline.model.far-plane 1000 ^
  --pipeline.model.near_plane 0.05 ^
  --pipeline.model.background-color random ^
  --pipeline.model.spectral_loss_weight 5.0 ^
  --pipeline.model.temperature 0.4 ^
  --pipeline.model.pred_dino False ^
  --pipeline.model.pred_specular True ^
  --pipeline.model.load_vca True ^
  --pipeline.model.implementation tcnn ^
  --pipeline.model.log2-hashmap-size 19 ^
  --pipeline.datamanager.images-on-gpu False ^
  --pipeline.datamanager.patch-size 1 ^
  --pipeline.datamanager.train-num-rays-per-batch 4096 ^
  --pipeline.datamanager.eval-num-rays-per-batch 4096 ^
  --pipeline.model.eval-num-rays-per-chunk 512 ^
  --pipeline.model.method rgb+spectral ^
  --max-num-iterations 5000 ^
  --experiment-name hotdog-full ^
  --vis tensorboard ^
  --optimizers.fields.scheduler.max-steps 5000 ^
  unmix-data-parser-config ^
  --data data/processed/hotdog

endlocal
