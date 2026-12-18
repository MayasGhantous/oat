#!/bin/bash
# Dr. GRPO on a single 48GB GPU (tested on a RunPod A40), with optional
# asymmetric length-aware reward shaping (--asym_len_reward).
#
# Usage: bash examples/math_rl_a40.sh <run_name> <batch> <max_train> <gen_len> <eval_steps> [extra flags...]
#   Baseline: bash examples/math_rl_a40.sh drgrpo_base 64 6400 3000 20
#   Shaped:   bash examples/math_rl_a40.sh drgrpo_asym 64 6400 3000 20 \
#               --asym_len_reward --len_bonus_correct 0.1 --len_penalty_incorrect 0.5
#   Smoke:    bash examples/math_rl_a40.sh smoke 16 64 1024 -1 --asym_len_reward
#
# Pod setup notes (RunPod PyTorch image, Ubuntu 24.04):
#   uv venv /root/venv -p 3.10 --seed && source /root/venv/bin/activate
#   uv pip install vllm==0.11.0 psutil ninja packaging wheel setuptools
#   uv pip install flash-attn==2.8.3 --no-build-isolation   # 2.7.4 has no torch-2.8 wheel
#   echo "flash-attn==2.8.3" > overrides.txt && uv pip install -e . --override overrides.txt
#   uv pip install "fsspec[http]==2023.6.0"   # datasets 2.14 breaks with newer fsspec
#   cp -r data /root/oat_data   # /workspace (geesefs) forbids chmod, which datasets' cache needs
#   launchpad needs libpython3.10.so on LD_LIBRARY_PATH (exported below).
NAME=$1; BS=$2; MAXTRAIN=$3; GEN=$4; EVAL=$5; shift 5
source /root/venv/bin/activate
export HF_HOME=/root/hf_cache
export LD_LIBRARY_PATH=/root/.local/share/uv/python/cpython-3.10.22-linux-x86_64-gnu/lib:$LD_LIBRARY_PATH
cd /workspace/oat
python -m oat.experiment.run_math_rl \
  --critic_type drgrpo --gpus 1 --collocate --vllm_sleep --vllm_gpu_ratio 0.3 \
  --enable_prefix_caching --gradient-checkpointing --flash-attn --bf16 --rnd-seed \
  --zero-stage 2 --ref_offload --beta 0 \
  --learning_rate 0.000001 --lr_scheduler constant --num_ppo_epochs 1 \
  --oracle_type reward --oracle math \
  --pretrain Qwen/Qwen2.5-Math-1.5B --prompt_template qwen_math \
  --prompt_data /root/oat_data/train/math_lvl3to5_8k --train_split train \
  --input_key problem --output_key answer --max-train $MAXTRAIN \
  --num_prompt_epoch 1 --prompt_max_length 1024 \
  --num_samples 8 --temperature 1 --top_p 1 --generate_max_length $GEN \
  --train_batch_size $BS --train_batch_size_per_device 1 \
  --rollout_batch_size $BS --rollout_batch_size_per_device $BS \
  --pi_buffer_maxlen_per_device $(( BS * 8 )) \
  --save_steps -1 --save_path /workspace/oat-output \
  --eval_steps $EVAL --eval_batch_size 200 --eval_temperature 0 --eval_top_p 1 \
  --eval_n 1 --eval_generate_max_length $GEN \
  --eval_data /root/oat_data/evaluation_suite --eval_input_key input \
  --wb-run-name $NAME "$@"
