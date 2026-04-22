#!/bin/bash
#
# Training script for SketchingReality paper reproduction
# 
# Usage:
#   Single GPU:   bash scripts/train.sh
#   Multi-GPU:    bash scripts/train.sh --multi_gpu --num_gpus 4
#   Resume:       bash scripts/train.sh --resume outputs/training/checkpoint_latest.pt
#
# To stop: Press Ctrl+C (may need to press twice)

# DON'T use set -e so Ctrl+C works properly
# set -e

# ===========================
# Default Configuration (paper main setup)
# ===========================
# export CUDA_VISIBLE_DEVICES=0,1,2,3  

# ===========================================
# GH200 GPU Optimizations (Grace Hopper)
# ===========================================
# Memory optimization - max_split_size helps with fragmentation
# Note: expandable_segments not supported on GH200
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# NCCL optimizations for GH200 NVLink
export NCCL_IB_DISABLE=0
export NCCL_P2P_LEVEL=NVL  # Use NVLink for P2P
export NCCL_NET_GDR_LEVEL=5  # GPU Direct RDMA level
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1  # Updated from deprecated NCCL_ASYNC_ERROR_HANDLING
export NCCL_DEBUG=WARN

# CUDA optimizations
export CUDA_LAUNCH_BLOCKING=0  # Async kernel launches
export TORCH_CUDNN_V8_API_ENABLED=1  # Use cuDNN v8 API
export CUDNN_BENCHMARK=1  # Enable cuDNN autotuning

# PyTorch performance flags
export TORCH_COMPILE_DEBUG=0
export TORCHINDUCTOR_CACHE_DIR=/tmp/torch_compile_cache

# Multi-GPU settings
MULTI_GPU=false
NUM_GPUS=1
NUM_NODES=${SLURM_NNODES:-1}  # Number of nodes from SLURM
TOTAL_GPUS=$((NUM_GPUS * NUM_NODES))  # Total GPUs across all nodes
MAIN_PROCESS_PORT=${MASTER_PORT:-29500}

# Data settings
DATA_ROOT="DATA/organized"
NUM_WORKERS=4
PREFETCH_FACTOR=2
IMAGE_SIZE=512

# Model settings (paper default)
SD_MODEL_ID="stabilityai/stable-diffusion-2-1-base"
SKETCH_ENCODER_PATH="Scene-Sketch-Segmentation/sketch_seg_best_miou.pth"
BACKBONE="sd21"
FINETUNE_LAYERS=3

# Training settings
BATCH_SIZE=2
GRADIENT_ACCUMULATION_STEPS=16
NUM_ITERATIONS=5000
LEARNING_RATE=1e-5
WEIGHT_DECAY=0.01
WARMUP_STEPS=100
MAX_GRAD_NORM=1.0

# Performance optimization flags
# NOTE: torch.compile() disabled by default - requires compatible C++ compiler
# On systems with older GCC/ARM NEON issues, torch.compile fails to build
USE_TORCH_COMPILE=false  # Set to true only if torch.compile works on your system
USE_FUSED_ADAMW=false
GRADIENT_CHECKPOINTING=true  # Trade compute for memory

# Memory optimization settings
# memory_efficient_attention=true uses only lowest resolution attention (16 instead of 16,32,64)
# This reduces memory by ~16x for attention maps!
MEMORY_EFFICIENT_ATTENTION=true
ATTENTION_SUPERVISION=true

# Loss weights (paper defaults)
LAMBDA_0=1.0
LAMBDA_1=1.0
LAMBDA_2=0.1
LAMBDA_REG=0.1

# Diffusion settings
TIMESTEP_MIN_RATIO=0.9
NUM_INFERENCE_STEPS=50
GUIDANCE_SCALE=7.5

# Validation settings
VAL_INTERVAL=500
NUM_VAL_SAMPLES=20

# Checkpointing
SAVE_INTERVAL=1000
OUTPUT_DIR="outputs/training_sd21_paper"
# RESUME=""

# Logging
WANDB_PROJECT="sketching-reality"
WANDB_RUN_NAME="train_sd21_paper"
REPORT_TO="wandb"   # wandb, tensorboard, or none

# Hardware
MIXED_PRECISION="fp16"
ALLOW_TF32=true
SEED=42

# ===========================
# Parse Command Line Arguments
# ===========================

while [[ $# -gt 0 ]]; do
    case $1 in
        # Multi-GPU
        --multi_gpu)
            MULTI_GPU=true
            shift
            ;;
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --main_process_port)
            MAIN_PROCESS_PORT="$2"
            shift 2
            ;;
        # Data
        --data_root)
            DATA_ROOT="$2"
            shift 2
            ;;
        --num_workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --prefetch_factor)
            PREFETCH_FACTOR="$2"
            shift 2
            ;;
        --image_size)
            IMAGE_SIZE="$2"
            shift 2
            ;;
        # Model
        --sd_model_id)
            SD_MODEL_ID="$2"
            shift 2
            ;;
        --sketch_encoder_path)
            SKETCH_ENCODER_PATH="$2"
            shift 2
            ;;
        --backbone)
            BACKBONE="$2"
            shift 2
            ;;
        --finetune_layers)
            FINETUNE_LAYERS="$2"
            shift 2
            ;;
        # Training
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --gradient_accumulation_steps)
            GRADIENT_ACCUMULATION_STEPS="$2"
            shift 2
            ;;
        --num_iterations)
            NUM_ITERATIONS="$2"
            shift 2
            ;;
        --learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --weight_decay)
            WEIGHT_DECAY="$2"
            shift 2
            ;;
        --warmup_steps)
            WARMUP_STEPS="$2"
            shift 2
            ;;
        --max_grad_norm)
            MAX_GRAD_NORM="$2"
            shift 2
            ;;
        # Loss
        --lambda_0)
            LAMBDA_0="$2"
            shift 2
            ;;
        --lambda_1)
            LAMBDA_1="$2"
            shift 2
            ;;
        --lambda_2)
            LAMBDA_2="$2"
            shift 2
            ;;
        --lambda_reg)
            LAMBDA_REG="$2"
            shift 2
            ;;
        # Diffusion
        --timestep_min_ratio)
            TIMESTEP_MIN_RATIO="$2"
            shift 2
            ;;
        --num_inference_steps)
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --guidance_scale)
            GUIDANCE_SCALE="$2"
            shift 2
            ;;
        # Validation
        --val_interval)
            VAL_INTERVAL="$2"
            shift 2
            ;;
        --num_val_samples)
            NUM_VAL_SAMPLES="$2"
            shift 2
            ;;
        # Checkpointing
        --save_interval)
            SAVE_INTERVAL="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        # Logging
        --wandb_project)
            WANDB_PROJECT="$2"
            shift 2
            ;;
        --wandb_run_name)
            WANDB_RUN_NAME="$2"
            shift 2
            ;;
        --report_to)
            REPORT_TO="$2"
            shift 2
            ;;
        # Hardware
        --mixed_precision)
            MIXED_PRECISION="$2"
            shift 2
            ;;
        --no_tf32)
            ALLOW_TF32=false
            shift
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --use_torch_compile)
            USE_TORCH_COMPILE=true
            shift
            ;;
        --no_torch_compile)
            USE_TORCH_COMPILE=false
            shift
            ;;
        --use_fused_adamw)
            USE_FUSED_ADAMW=true
            shift
            ;;
        --no_fused_adamw)
            USE_FUSED_ADAMW=false
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# ===========================
# Auto-Resume from Latest Checkpoint
# ===========================
# If no explicit --resume provided, check for existing checkpoint
if [[ -z "$RESUME" ]] && [[ -f "${OUTPUT_DIR}/checkpoint_latest.pt" ]]; then
    echo "Found existing checkpoint at ${OUTPUT_DIR}/checkpoint_latest.pt"
    echo "Auto-resuming from checkpoint..."
    RESUME="${OUTPUT_DIR}/checkpoint_latest.pt"
fi

# ===========================
# Build Training Command
# ===========================

# Build the training arguments
TRAIN_ARGS=(
    --data_root "$DATA_ROOT"
    --num_workers "$NUM_WORKERS"
    --prefetch_factor "$PREFETCH_FACTOR"
    --image_size "$IMAGE_SIZE"
    --sd_model_id "$SD_MODEL_ID"
    --sketch_encoder_path "$SKETCH_ENCODER_PATH"
    --backbone "$BACKBONE"
    --finetune_layers "$FINETUNE_LAYERS"
    --batch_size "$BATCH_SIZE"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --num_iterations "$NUM_ITERATIONS"
    --learning_rate "$LEARNING_RATE"
    --weight_decay "$WEIGHT_DECAY"
    --warmup_steps "$WARMUP_STEPS"
    --max_grad_norm "$MAX_GRAD_NORM"
    --lambda_0 "$LAMBDA_0"
    --lambda_1 "$LAMBDA_1"
    --lambda_2 "$LAMBDA_2"
    --lambda_reg "$LAMBDA_REG"
    --timestep_min_ratio "$TIMESTEP_MIN_RATIO"
    --num_inference_steps "$NUM_INFERENCE_STEPS"
    --guidance_scale "$GUIDANCE_SCALE"
    --val_interval "$VAL_INTERVAL"
    --num_val_samples "$NUM_VAL_SAMPLES"
    --save_interval "$SAVE_INTERVAL"
    --output_dir "$OUTPUT_DIR"
    --wandb_project "$WANDB_PROJECT"
    --report_to "$REPORT_TO"
    --mixed_precision "$MIXED_PRECISION"
    --seed "$SEED"
)

# Add memory optimization flags
if [[ "$MEMORY_EFFICIENT_ATTENTION" == true ]]; then
    TRAIN_ARGS+=(--memory_efficient_attention)
else
    TRAIN_ARGS+=(--no_memory_efficient_attention)
fi

if [[ "$ATTENTION_SUPERVISION" == true ]]; then
    TRAIN_ARGS+=(--attention_supervision)
else
    TRAIN_ARGS+=(--no_attention_supervision)
fi

# Add optional arguments
if [[ -n "$WANDB_RUN_NAME" ]]; then
    TRAIN_ARGS+=(--wandb_run_name "$WANDB_RUN_NAME")
fi

if [[ -n "$RESUME" ]]; then
    TRAIN_ARGS+=(--resume "$RESUME")
fi

if [[ "$ALLOW_TF32" == true ]]; then
    TRAIN_ARGS+=(--allow_tf32)
else
    TRAIN_ARGS+=(--no_tf32)
fi

if [[ "$USE_TORCH_COMPILE" == true ]]; then
    TRAIN_ARGS+=(--use_torch_compile)
fi

if [[ "$USE_FUSED_ADAMW" == true ]]; then
    TRAIN_ARGS+=(--use_fused_adamw)
fi

if [[ "$GRADIENT_CHECKPOINTING" == true ]]; then
    TRAIN_ARGS+=(--gradient_checkpointing)
fi

# ===========================
# Print Configuration
# ===========================

echo "=============================================="
echo "SketchingReality Training (paper defaults)"
echo "=============================================="
echo ""
echo "Multi-GPU: $MULTI_GPU"
if [[ "$MULTI_GPU" == true ]]; then
    echo "  GPUs per node: $NUM_GPUS"
    echo "  Num nodes: $NUM_NODES"
    echo "  Total GPUs: $TOTAL_GPUS"
fi
echo ""
echo "Data:"
echo "  Data root: $DATA_ROOT"
echo "  Image size: $IMAGE_SIZE"
echo "  Num workers: $NUM_WORKERS"
echo ""
echo "Model:"
echo "  SD model: $SD_MODEL_ID"
echo "  Sketch encoder: $SKETCH_ENCODER_PATH"
echo "  Backbone: $BACKBONE"
echo "  Finetune layers: $FINETUNE_LAYERS"
echo ""
echo "Training:"
echo "  Batch size (per GPU): $BATCH_SIZE"
echo "  Gradient accumulation: $GRADIENT_ACCUMULATION_STEPS"
if [[ "$MULTI_GPU" == true ]]; then
    EFFECTIVE_BATCH=$((BATCH_SIZE * TOTAL_GPUS * GRADIENT_ACCUMULATION_STEPS))
else
    EFFECTIVE_BATCH=$((BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
fi
echo "  Effective batch size: $EFFECTIVE_BATCH"
echo "  Num iterations: $NUM_ITERATIONS"
echo "  Learning rate: $LEARNING_RATE"
echo ""
echo "Loss weights:"
echo "  λ₀ (denoising): $LAMBDA_0"
echo "  λ₁ (attention): $LAMBDA_1"
echo "  λ₂ (regularization): $LAMBDA_2"
echo ""
echo "Output: $OUTPUT_DIR"
if [[ -n "$RESUME" ]]; then
    echo "Resume: $RESUME"
fi
echo "=============================================="
echo ""
echo "Press Ctrl+C twice to stop training"
echo ""

# ===========================
# Run Training
# ===========================

if [[ "$MULTI_GPU" == true ]]; then
    if [[ "$NUM_NODES" -gt 1 ]]; then
        # Multi-node training with SLURM
        echo "Launching multi-node training: $NUM_NODES nodes × $NUM_GPUS GPUs = $TOTAL_GPUS total GPUs"
        echo "  Master: $MASTER_ADDR:$MAIN_PROCESS_PORT"
        echo "  Node rank: $NODE_RANK"
        echo ""
        
        # Use torchrun for multi-node (more reliable than accelerate for multi-node)
        torchrun \
            --nnodes="$NUM_NODES" \
            --nproc_per_node="$NUM_GPUS" \
            --node_rank="$NODE_RANK" \
            --master_addr="$MASTER_ADDR" \
            --master_port="$MAIN_PROCESS_PORT" \
            src/training/trainer.py \
            "${TRAIN_ARGS[@]}"
    else
        # Single-node multi-GPU
        echo "Launching single-node multi-GPU training with $NUM_GPUS GPUs..."
        echo ""
        
        accelerate launch \
            --multi_gpu \
            --num_processes "$NUM_GPUS" \
            --main_process_port "$MAIN_PROCESS_PORT" \
            --mixed_precision "$MIXED_PRECISION" \
            src/training/trainer.py \
            "${TRAIN_ARGS[@]}"
    fi
else
    echo "Launching single-GPU training..."
    echo ""
    
    accelerate launch \
        --num_processes 1 \
        --mixed_precision "$MIXED_PRECISION" \
        src/training/trainer.py \
        "${TRAIN_ARGS[@]}"
fi

echo ""
echo "Training complete!"