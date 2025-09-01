#!/bin/bash
# set -x  # 开启调试

# # Example: Chinese Math Reasoning
# ACCELERATE_LOG_LEVEL=info \
# accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=3 \
# src/x_r1/grpo.py \
# --config recipes/examples/mathcn_zero_3B_config.yaml \
# > ./output/mathcn_3B_sampling.log 2>&1

# # 需要先登录 wandb
# wandb login e7ed666bc81a0db87a16f40b0055262deaac80b0

# echo "启动第一个任务..."
# # Multi-GPU
# # CUDA_VISIBLE_DEVICES=6,7 \
# ACCELERATE_LOG_LEVEL=info \
# nohup accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_k3_config.yaml \
# > ./output/x_r1_1dot5B_k3_sampling.log 2>&1 &
# echo "第一个任务退出状态码: $?"


# ===================k1 k2 k3=====================  #


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_k3_config.yaml \
# > ./output/x_r1_1dot5B_k3_sampling.log 2>&1


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_k2_config.yaml \
# > ./output/x_r1_1dot5B_k2_sampling.log 2>&1


echo "启动任务..."
ACCELERATE_LOG_LEVEL=info accelerate launch \
--config_file recipes/zero3.yaml \
--num_processes=7 src/x_r1/grpo.py \
--config recipes/my_1dot5B_k1_config.yaml \
> ./output/x_r1_1dot5B_k1_sampling.log 2>&1
echo "任务退出状态码: $?"


# ===================改进估计=====================  #


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_k3_clip_config.yaml \
# > ./output/x_r1_1dot5B_k3_clip_sampling.log 2>&1


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_k3_clip_new_config.yaml \
# > ./output/x_r1_1dot5B_k3_clip_new_sampling.log 2>&1


ACCELERATE_LOG_LEVEL=info accelerate launch \
--config_file recipes/zero3.yaml \
--num_processes=7 src/x_r1/grpo.py \
--config recipes/my_1dot5B_k1_new_config.yaml \
> ./output/x_r1_1dot5B_k1_new_sampling.log 2>&1


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_improved_k3_config.yaml \
# > ./output/x_r1_1dot5B_improved_k3_sampling.log 2>&1


ACCELERATE_LOG_LEVEL=info accelerate launch \
--config_file recipes/zero3.yaml \
--num_processes=7 src/x_r1/grpo.py \
--config recipes/my_1dot5B_improved_k3_clip_config.yaml \
> ./output/x_r1_1dot5B_improved_k3_clip_sampling.log 2>&1


ACCELERATE_LOG_LEVEL=info accelerate launch \
--config_file recipes/zero3.yaml \
--num_processes=7 src/x_r1/grpo.py \
--config recipes/my_1dot5B_improved_k1_new_config.yaml \
> ./output/x_r1_1dot5B_improved_k1_new_sampling.log 2>&1


# ===================其他=====================  #


# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_noKL_config.yaml \
# > ./output/x_r1_1dot5B_noKL_sampling.log 2>&1


# # CUDA_VISIBLE_DEVICES=0,4,5,6 \
# ACCELERATE_LOG_LEVEL=info accelerate launch \
# --config_file recipes/zero3.yaml \
# --num_processes=7 src/x_r1/grpo.py \
# --config recipes/my_1dot5B_aKL_config.yaml \
# > ./output/x_r1_1dot5B_aKL_sampling.log 2>&1
