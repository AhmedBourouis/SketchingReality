"""
Training pipeline for SketchingReality.

This module implements the full training loop with:
- Mixed training on freehand (50%) and synthetic (50%) sketches
- Modulation network + last 3 layers of sketch encoder training
- Attention supervision loss on cross-attention maps
- WandB logging with epoch-wise validation image generation
- Checkpoint saving
- Multi-GPU support via HuggingFace Accelerate

Training follows the paper's main setup:
- Stable Diffusion 2.1 backbone (frozen) - 512x512 images, 64x64 latents
- Only top 10% of timesteps (t ∈ [900, 1000])
- λ0=1.0 for synthetic, λ0=0.0 for freehand (no denoising loss for freehand)
- λ1=1.0 (attention loss), λ2=0.1 (regularization)
- 50 DDIM inference steps during generation

The code also retains an SDXL path for appendix experiments, but the defaults are
set to the SD2.1 configuration described in Sec. 4.2.

Reference: SketchingReality paper, Section 4.2
"""

import os
import sys
import argparse
import json
import csv
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules
from src.models import SemanticSketchEncoder, create_sketch_encoder
from src.models import ModulationNetwork, create_modulation_network
from src.losses import AttentionSupervisionLoss, CrossAttentionExtractorV2
from src.data.dataset import BalancedBatchSampler, SketchRealityDataset, SketchRealityEvalDataset

# Accelerate for multi-GPU
try:
    from accelerate import Accelerator
    from accelerate.utils import set_seed, ProjectConfiguration
    from accelerate.logging import get_logger
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False
    print("Warning: accelerate not installed. Install with: pip install accelerate")

# Diffusers imports
try:
    from diffusers import (
        StableDiffusionXLPipeline,
        DDPMScheduler,
        DDIMScheduler,
        EulerDiscreteScheduler,
        AutoencoderKL,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("Warning: diffusers not installed. Install with: pip install diffusers transformers")

# WandB import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with: pip install wandb")


class TrainingConfig:
    """Configuration for training."""
    
    def __init__(
        self,
        # Data
        data_root: str = "data/organized",
        num_workers: int = 4,
        prefetch_factor: int = 2,  # Number of batches to prefetch per worker
        image_size: int = 512,  # Paper default: 512 for SD2.1
        # Model
        sd_model_id: str = "stabilityai/stable-diffusion-2-1-base",
        sketch_encoder_path: str = "Scene-Sketch-Segmentation/sketch_seg_best_miou.pth",
        backbone: str = "sd21",  # Paper default; 'sd21' or 'sdxl'
        finetune_layers: int = 3,
        # Training
        batch_size: int = 2,
        gradient_accumulation_steps: int = 16,  # Effective batch size = batch_size * num_gpus * grad_accum
        num_iterations: int = 5000,
        learning_rate: float = 1e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        max_grad_norm: float = 1.0,
        # Performance optimization flags
        use_torch_compile: bool = False,  # torch.compile() for 20-40% speedup
        use_fused_adamw: bool = False,  # Fused AdamW optimizer kernels
        gradient_checkpointing: bool = True,  # Trade compute for memory
        # Loss weights
        # IMPORTANT: Balance is critical for photorealism vs sketch-following
        # - Too high lambda_1: model overfit to attention patterns, loses photorealism
        # - Too low lambda_1: model ignores sketch spatial guidance
        # Recommended starting point: lambda_0=1.0, lambda_1=1.0-5.0 (not 50!)
        lambda_0: float = 1.0,  # Denoising loss weight for synthetic sketches
        lambda_0_freehand: float = 0.0,  # Denoising loss weight for freehand sketches (0 = ignore, try 0.1-0.5)
        lambda_1: float = 1.0,  # Attention loss weight (try 1.0-5.0, not 50!)  
        lambda_2: float = 0.1,  # Regularization weight
        lambda_reg: float = 0.1,  # Attention loss regularization term
        # Diffusion
        timestep_min_ratio: float = 0.9,  # Only train on top 10% timesteps
        num_train_timesteps: int = 1000,
        num_inference_steps: int = 50,  # Paper default
        guidance_scale: float = 7.5,
        # Validation
        val_interval: int = 500,  # Validate every N iterations
        num_val_samples: int = 10,  # Fewer samples since generation is slower
        # Checkpointing
        save_interval: int = 1000,
        output_dir: str = "outputs/training",
        # WandB
        wandb_project: str = "sketching-reality",
        wandb_run_name: Optional[str] = None,
        report_to: str = "wandb",  # 'wandb', 'tensorboard', or 'none'
        # Hardware
        mixed_precision: str = "fp16",  # 'no', 'fp16', 'bf16'
        seed: int = 42,
        # Multi-GPU (handled by accelerate)
        allow_tf32: bool = True,
        # Memory optimization
        memory_efficient_attention: bool = False,  # Paper default supervises 8x8, 16x16, and 32x32 attention
        attention_supervision: bool = True,  # Enable/disable attention supervision (disable to save memory)
        # Optional LoRA configuration for appendix-style backbone fine-tuning.
        # The main paper model keeps the diffusion backbone frozen.
        use_lora: bool = False,
        lora_rank: int = 8,  # LoRA rank (lower = fewer params, higher = more expressive)
        lora_alpha: int = 8,  # LoRA alpha (scaling = alpha/rank)
        lora_dropout: float = 0.0,  # LoRA dropout (0 for stability)
    ):
        self.data_root = data_root
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.image_size = image_size
        self.sd_model_id = sd_model_id
        self.sketch_encoder_path = sketch_encoder_path
        self.backbone = backbone
        self.finetune_layers = finetune_layers
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        self.use_torch_compile = use_torch_compile
        self.use_fused_adamw = use_fused_adamw
        self.gradient_checkpointing = gradient_checkpointing
        self.lambda_0 = lambda_0
        self.lambda_0_freehand = lambda_0_freehand
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.lambda_reg = lambda_reg
        self.timestep_min_ratio = timestep_min_ratio
        self.num_train_timesteps = num_train_timesteps
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.val_interval = val_interval
        self.num_val_samples = num_val_samples
        self.save_interval = save_interval
        self.output_dir = output_dir
        self.wandb_project = wandb_project
        self.wandb_run_name = wandb_run_name
        self.report_to = report_to
        self.mixed_precision = mixed_precision
        self.seed = seed
        self.allow_tf32 = allow_tf32
        self.memory_efficient_attention = memory_efficient_attention
        self.attention_supervision = attention_supervision
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        
        # Computed values
        self.timestep_min = int(timestep_min_ratio * num_train_timesteps)
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary for logging."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}


class SketchingRealityTrainer:
    """
    Main trainer for SketchingReality with multi-GPU support via Accelerate.
    
    Implements the full training pipeline including:
    - Model setup (SD2.1 + sketch encoder + modulation network)
    - Mixed freehand/synthetic training with appropriate losses
    - Cross-attention extraction and supervision
    - WandB logging with validation image generation
    - Multi-GPU distributed training
    """
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.global_step = 0
        self.epoch = 0
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup Accelerator for multi-GPU
        self._setup_accelerator()
        
        # Set random seed (after accelerator setup for proper distributed seeding)
        set_seed(config.seed)
        
        # Setup models
        self._setup_models()
        
        # Setup data
        self._setup_data()
        
        # Setup optimizer
        self._setup_optimizer()
        
        # Prepare for distributed training
        self._prepare_for_training()
    
    def _setup_accelerator(self):
        """Setup HuggingFace Accelerator for multi-GPU training."""
        if not ACCELERATE_AVAILABLE:
            raise RuntimeError("accelerate is required for training. Install with: pip install accelerate")
        
        # Initialize distributed training if running with SLURM
        # This ensures torch.distributed is initialized before Accelerator
        import torch.distributed as dist
        if not dist.is_initialized():
            # Check for SLURM environment variables
            rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
            world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
            local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
            master_addr = os.environ.get("MASTER_ADDR", "localhost")
            master_port = os.environ.get("MASTER_PORT", "29500")
            
            if world_size > 1:
                # Set environment variables that PyTorch expects
                os.environ["RANK"] = str(rank)
                os.environ["WORLD_SIZE"] = str(world_size)
                os.environ["LOCAL_RANK"] = str(local_rank)
                os.environ["MASTER_ADDR"] = master_addr
                os.environ["MASTER_PORT"] = master_port
                
                print(f"[Rank {rank}] Initializing distributed: world_size={world_size}, "
                      f"local_rank={local_rank}, master={master_addr}:{master_port}")
                
                # Initialize process group
                dist.init_process_group(
                    backend="nccl",
                    init_method=f"tcp://{master_addr}:{master_port}",
                    world_size=world_size,
                    rank=rank,
                )
                
                # Set CUDA device
                torch.cuda.set_device(local_rank)
                print(f"[Rank {rank}] Distributed initialized, using GPU {local_rank}")
        
        # Project configuration for checkpointing
        project_config = ProjectConfiguration(
            project_dir=str(self.output_dir),
            logging_dir=str(self.output_dir / "logs"),
        )
        
        # Determine tracker
        trackers = []
        if self.config.report_to == "wandb" and WANDB_AVAILABLE:
            trackers.append("wandb")
        elif self.config.report_to == "tensorboard":
            trackers.append("tensorboard")
        
        # DDP kwargs for handling models with:
        # 1. Dynamic architecture (CLIP Surgery replaces attention modules in first forward)
        # 2. Dual-path architecture where some params may not receive gradients every iteration
        # NOTE: find_unused_parameters=True is REQUIRED - sketch_encoder has frozen backbone
        # parameters (ViT layers) that don't receive gradients but are part of the module
        from accelerate import DistributedDataParallelKwargs
        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=True,  # REQUIRED - frozen backbone params exist
            broadcast_buffers=False,  # Avoid broadcasting buffers that change per-sample
        )
        
        # Initialize accelerator
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            mixed_precision=self.config.mixed_precision,
            log_with=trackers if trackers else None,
            project_config=project_config,
            kwargs_handlers=[ddp_kwargs],
        )
        
        # Get device from accelerator
        self.device = self.accelerator.device
        
        # Enable TF32 for faster training on Ampere GPUs
        if self.config.allow_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        
        # Enable cuDNN autotuning for H200 (finds fastest conv algorithms)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False  # Allow non-deterministic for speed
        
        # Print info
        if self.accelerator.is_main_process:
            print(f"\n{'='*60}")
            print("Accelerator Configuration:")
            print(f"  Device: {self.device}")
            print(f"  Num processes: {self.accelerator.num_processes}")
            print(f"  Mixed precision: {self.config.mixed_precision}")
            print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
            print(f"  cuDNN benchmark: enabled")
            print(f"  TF32: {'enabled' if self.config.allow_tf32 else 'disabled'}")
            print(f"{'='*60}\n")
    
    def _init_trackers(self):
        """Initialize experiment trackers (WandB, TensorBoard)."""
        if self.accelerator.is_main_process:
            run_name = self.config.wandb_run_name or f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            tracker_config = self.config.to_dict()
            tracker_config["num_gpus"] = self.accelerator.num_processes
            
            self.accelerator.init_trackers(
                project_name=self.config.wandb_project,
                config=tracker_config,
                init_kwargs={"wandb": {"name": run_name}} if self.config.report_to == "wandb" else {},
            )
    
    def _setup_models(self):
        """Setup all models (SDXL or SD2.1)."""
        if self.accelerator.is_main_process:
            print("Setting up models...")
        
        if not DIFFUSERS_AVAILABLE:
            raise RuntimeError("diffusers is required for training")
        
        if self.accelerator.is_main_process:
            print(f"  Loading model: {self.config.sd_model_id}")
            print(f"  Backbone: {self.config.backbone}")
        
        # Determine weight dtype based on mixed precision
        weight_dtype = torch.float32
        if self.config.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif self.config.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16
        self.weight_dtype = weight_dtype
        
        # Check if using SDXL
        self.is_sdxl = self.config.backbone == "sdxl" or "xl" in self.config.sd_model_id.lower()
        
        if self.is_sdxl:
            self._setup_sdxl_models(weight_dtype)
        else:
            self._setup_sd21_models(weight_dtype)
        
        # Load sketch encoder (trainable)
        if self.accelerator.is_main_process:
            print(f"  Loading sketch encoder from: {self.config.sketch_encoder_path}")
        self.sketch_encoder = create_sketch_encoder(
            checkpoint_path=self.config.sketch_encoder_path,
            device="cpu",  # Will be moved by accelerator
            finetune_layers=self.config.finetune_layers,
        )
        
        # Initialize modulation network (trainable)
        if self.accelerator.is_main_process:
            print(f"  Creating modulation network for {self.config.backbone}")
        self.modulation_net = create_modulation_network(
            backbone=self.config.backbone,
            device="cpu",  # Will be moved by accelerator
        )
        
        # Setup attention extractor (will be done after prepare)
        self.attention_extractor = None
        
        # Attention loss will be initialized in _prepare_for_training with correct resolutions
        self.attention_loss_fn = None
        
        # Print parameter counts
        if self.accelerator.is_main_process:
            total_trainable = 0
            print("\n  Trainable parameters:")
            
            sketch_trainable = sum(p.numel() for p in self.sketch_encoder.parameters() if p.requires_grad)
            print(f"    Sketch encoder: {sketch_trainable:,}")
            total_trainable += sketch_trainable
            
            mod_trainable = sum(p.numel() for p in self.modulation_net.parameters() if p.requires_grad)
            print(f"    Modulation network: {mod_trainable:,}")
            total_trainable += mod_trainable
            
            print(f"    Total: {total_trainable:,} ({total_trainable / 1e6:.2f}M)")
    
    def _setup_sdxl_models(self, weight_dtype):
        """Setup SDXL-specific models."""
        if self.accelerator.is_main_process:
            print("  Loading SDXL components...")
        
        # Load VAE
        self.vae = AutoencoderKL.from_pretrained(
            self.config.sd_model_id,
            subfolder="vae",
            torch_dtype=weight_dtype,
        )
        self.vae.requires_grad_(False)
        
        # Load U-Net
        self.unet = UNet2DConditionModel.from_pretrained(
            self.config.sd_model_id,
            subfolder="unet",
            torch_dtype=weight_dtype,
        )
        self.unet.requires_grad_(False)
        
        # =====================================================================
        # Optional LoRA configuration for appendix-style backbone fine-tuning.
        # The main paper model keeps the diffusion backbone frozen.
        # =====================================================================
        if self.config.use_lora:
            if self.accelerator.is_main_process:
                print(f"  Configuring LoRA for U-Net cross-attention...")
                print(f"    Rank: {self.config.lora_rank}, Alpha: {self.config.lora_alpha}")
            
            try:
                from peft import LoraConfig, get_peft_model
                from peft.utils import get_peft_model_state_dict
                
                # Target cross-attention Q and output projections only
                # SDXL U-Net naming: *.attn2.* for cross-attention (attn1 is self-attention)
                # We want: to_q (query from latent path) and to_out.0 (output projection)
                lora_config = LoraConfig(
                    r=self.config.lora_rank,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    target_modules=[
                        "attn2.to_q",      # Cross-attention query (latent → attention)
                        "attn2.to_out.0",  # Cross-attention output projection
                    ],
                    # Only adapt linear layers, not biases
                    bias="none",
                    # Initialize with small random values (not zeros) for immediate gradient flow
                    # Default "True" uses B=0 init which delays gradient flow by 1 step
                    init_lora_weights="gaussian",
                )
                
                # Apply LoRA to U-Net
                self.unet = get_peft_model(self.unet, lora_config)
                
                # Count LoRA parameters
                lora_params = sum(p.numel() for p in self.unet.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in self.unet.parameters())
                
                if self.accelerator.is_main_process:
                    print(f"    LoRA params: {lora_params:,} ({lora_params / 1e6:.2f}M)")
                    print(f"    Total U-Net params: {total_params:,} ({total_params / 1e9:.2f}B)")
                    print(f"    Trainable ratio: {100 * lora_params / total_params:.4f}%")
                    print(f"    ✓ LoRA applied to cross-attention layers")
                
                # Store flag for later use
                self.has_lora = True
                
            except ImportError as e:
                if self.accelerator.is_main_process:
                    print(f"  WARNING: peft not installed, cannot use LoRA!")
                    print(f"    Install with: pip install peft")
                    print(f"    Continuing without LoRA (main paper path keeps the backbone frozen)")
                self.has_lora = False
            except Exception as e:
                if self.accelerator.is_main_process:
                    print(f"  WARNING: LoRA setup failed: {e}")
                    print(f"    Continuing without LoRA (main paper path keeps the backbone frozen)")
                self.has_lora = False
        else:
            self.has_lora = False
        
        # Enable gradient checkpointing to save memory during attention extraction forward pass
        # This trades compute for memory by recomputing activations during backward
        self.unet.enable_gradient_checkpointing()
        
        # Try to enable memory-efficient attention (xformers or SDPA)
        try:
            self.unet.enable_xformers_memory_efficient_attention()
            if self.accelerator.is_main_process:
                print("    Enabled xformers memory-efficient attention")
        except Exception:
            # Fall back to PyTorch SDPA if available
            try:
                from diffusers.models.attention_processor import AttnProcessor2_0
                self.unet.set_attn_processor(AttnProcessor2_0())
                if self.accelerator.is_main_process:
                    print("    Enabled PyTorch 2.0 SDPA attention")
            except Exception:
                if self.accelerator.is_main_process:
                    print("    Using default attention (no memory optimization)")
        
        # SDXL uses two text encoders
        # Text encoder 1: CLIP ViT-L/14
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.config.sd_model_id,
            subfolder="text_encoder",
            torch_dtype=weight_dtype,
        )
        self.text_encoder.requires_grad_(False)
        
        # Text encoder 2: OpenCLIP ViT-bigG/14
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            self.config.sd_model_id,
            subfolder="text_encoder_2",
            torch_dtype=weight_dtype,
        )
        self.text_encoder_2.requires_grad_(False)
        
        # Load tokenizers
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.config.sd_model_id,
            subfolder="tokenizer",
        )
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(
            self.config.sd_model_id,
            subfolder="tokenizer_2",
        )
        
        # Load noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.config.sd_model_id,
            subfolder="scheduler",
        )
        
        # Inference scheduler (Euler for SDXL)
        self.inference_scheduler = EulerDiscreteScheduler.from_pretrained(
            self.config.sd_model_id,
            subfolder="scheduler",
        )
        
        # SDXL-specific: latent spatial size
        self.latent_size = self.config.image_size // 8  # 128 for 1024x1024
        
        if self.accelerator.is_main_process:
            print(f"    VAE loaded")
            print(f"    U-Net loaded (SDXL)")
            print(f"    Text encoders loaded (2x for SDXL)")
            print(f"    Latent size: {self.latent_size}x{self.latent_size}")
    
    def _setup_sd21_models(self, weight_dtype):
        """Setup SD2.1-specific models."""
        if self.accelerator.is_main_process:
            print("  Loading SD2.1 components...")
        
        # Load VAE
        self.vae = AutoencoderKL.from_pretrained(
            self.config.sd_model_id,
            subfolder="vae",
            torch_dtype=weight_dtype,
        )
        self.vae.requires_grad_(False)
        
        # Load U-Net
        self.unet = UNet2DConditionModel.from_pretrained(
            self.config.sd_model_id,
            subfolder="unet",
            torch_dtype=weight_dtype,
        )
        self.unet.requires_grad_(False)
        
        # Enable gradient checkpointing for memory efficiency
        self.unet.enable_gradient_checkpointing()
        
        # Load text encoder
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.config.sd_model_id,
            subfolder="text_encoder",
            torch_dtype=weight_dtype,
        )
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2 = None  # SD2.1 has only one text encoder
        
        # Load tokenizer
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.config.sd_model_id,
            subfolder="tokenizer",
        )
        self.tokenizer_2 = None
        
        # Load noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.config.sd_model_id,
            subfolder="scheduler",
        )
        
        # Inference scheduler (DDIM for SD2.1)
        self.inference_scheduler = DDIMScheduler.from_pretrained(
            self.config.sd_model_id,
            subfolder="scheduler",
        )
        
        # SD2.1-specific: latent spatial size
        self.latent_size = 64  # 512x512 images -> 64x64 latents
        
        if self.accelerator.is_main_process:
            print(f"    VAE loaded")
            print(f"    U-Net loaded (SD2.1)")
            print(f"    Text encoder loaded")
            print(f"    Latent size: {self.latent_size}x{self.latent_size}")
    
    def _setup_data(self):
        """Setup data loaders."""
        if self.accelerator.is_main_process:
            print("\nSetting up data...")
        
        # Training dataset
        self.train_dataset = SketchRealityDataset(
            data_root=self.config.data_root,
            split='train',
            freehand_ratio=0.5,
            seed=self.config.seed,
            image_size=self.config.image_size,  # 1024 for SDXL, 512 for SD2.1
        )
        
        if self.config.batch_size % 2 == 0:
            batch_sampler = BalancedBatchSampler(
                num_samples=len(self.train_dataset.sample_ids),
                batch_size=self.config.batch_size,
                seed=self.config.seed,
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_sampler=batch_sampler,
                num_workers=self.config.num_workers,
                pin_memory=True,
                collate_fn=self._collate_fn,
                persistent_workers=True if self.config.num_workers > 0 else False,
                prefetch_factor=self.config.prefetch_factor if self.config.num_workers > 0 else None,
            )
        else:
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=self.config.num_workers,
                pin_memory=True,
                drop_last=True,
                collate_fn=self._collate_fn,
                persistent_workers=True if self.config.num_workers > 0 else False,
                prefetch_factor=self.config.prefetch_factor if self.config.num_workers > 0 else None,
            )
        
        # Load validation samples (first N from test set)
        self._load_val_samples()
        
        if self.accelerator.is_main_process:
            print(f"  Train samples: {len(self.train_dataset)}")
            print(f"  Val freehand samples: {len(self.val_freehand_samples)}")
            print(f"  Val synthetic samples: {len(self.val_synthetic_samples)}")
    
    def _load_val_samples(self):
        """Load validation samples for image generation."""
        data_root = Path(self.config.data_root)
        test_dir = data_root / 'test'
        
        # Get first N freehand sketches
        freehand_dir = test_dir / 'sketches' / 'freehand'
        freehand_files = sorted(freehand_dir.glob('*.png'))[:self.config.num_val_samples]
        
        self.val_freehand_samples = []
        for sketch_path in freehand_files:
            sample_id = sketch_path.stem
            caption_path = test_dir / 'captions' / f'{sample_id}.txt'
            
            if caption_path.exists():
                with open(caption_path, 'r') as f:
                    caption = f.read().strip()
                
                self.val_freehand_samples.append({
                    'sample_id': sample_id,
                    'sketch_path': str(sketch_path),
                    'caption': caption,
                    'type': 'freehand',
                })
        
        # Get first N synthetic sketches
        synthetic_dir = test_dir / 'sketches' / 'synthetic'
        synthetic_files = sorted(synthetic_dir.glob('*.png'))[:self.config.num_val_samples]
        
        self.val_synthetic_samples = []
        for sketch_path in synthetic_files:
            sample_id = sketch_path.stem
            caption_path = test_dir / 'captions' / f'{sample_id}.txt'
            
            if caption_path.exists():
                with open(caption_path, 'r') as f:
                    caption = f.read().strip()
                
                self.val_synthetic_samples.append({
                    'sample_id': sample_id,
                    'sketch_path': str(sketch_path),
                    'caption': caption,
                    'type': 'synthetic',
                })
    
    def _collate_fn(self, batch: List[Dict]) -> Dict:
        """Custom collate function for batching."""
        # Stack tensors
        images = torch.stack([b['image'] for b in batch])
        sketches = torch.stack([b['sketch'] for b in batch])
        
        # Collect other data
        captions = [b['caption'] for b in batch]
        is_freehand = [b['is_freehand'] for b in batch]
        sample_ids = [b['sample_id'] for b in batch]
        
        # Process attention masks and token indices
        # This is complex because each sample may have different classes
        attention_masks_list = [b['attention_masks'] for b in batch]
        token_indices_list = [b['token_indices'] for b in batch]
        classes_list = [b['classes'] for b in batch]
        
        return {
            'image': images,
            'sketch': sketches,
            'caption': captions,
            'is_freehand': is_freehand,
            'sample_id': sample_ids,
            'attention_masks': attention_masks_list,
            'token_indices': token_indices_list,
            'classes': classes_list,
        }
    
    def _setup_optimizer(self):
        """Setup optimizer and scheduler."""
        # Collect trainable parameters
        trainable_params = []
        
        # Modulation network (all params)
        trainable_params.extend(self.modulation_net.parameters())
        
        # Sketch encoder (only fine-tunable params)
        for param in self.sketch_encoder.parameters():
            if param.requires_grad:
                trainable_params.append(param)
        
        # =====================================================================
        # LoRA parameters (if enabled for non-main-path backbone fine-tuning)
        # =====================================================================
        if hasattr(self, 'has_lora') and self.has_lora:
            lora_params = []
            for name, param in self.unet.named_parameters():
                if param.requires_grad:
                    lora_params.append(param)
            trainable_params.extend(lora_params)
            
            if self.accelerator.is_main_process:
                lora_count = len(lora_params)
                lora_numel = sum(p.numel() for p in lora_params)
                print(f"  Adding {lora_count} LoRA parameter groups ({lora_numel / 1e6:.2f}M params)")
        
        # Create optimizer - use fused AdamW on H200 for ~15% speedup
        if self.config.use_fused_adamw and torch.cuda.is_available():
            try:
                self.optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=self.config.learning_rate,
                    weight_decay=self.config.weight_decay,
                    fused=True,  # Fused CUDA kernel
                )
                if self.accelerator.is_main_process:
                    print("  Using fused AdamW optimizer")
            except Exception as e:
                if self.accelerator.is_main_process:
                    print(f"  Fused AdamW not available ({e}), using standard")
                self.optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=self.config.learning_rate,
                    weight_decay=self.config.weight_decay,
                )
        else:
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
        
        # Learning rate scheduler: linear warmup then constant
        # NOTE: Cosine decay was causing LR to hit near-zero around step 1500,
        # which prevented the modulation network from learning.
        # Using constant LR after warmup for stable training.
        from torch.optim.lr_scheduler import LambdaLR
        
        def lr_lambda(step):
            if step < self.config.warmup_steps:
                # Linear warmup
                return step / max(1, self.config.warmup_steps)
            else:
                # Constant LR after warmup (no decay)
                return 1.0
        
        self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda)
    
    def _prepare_for_training(self):
        """Prepare models, optimizer, and dataloader for distributed training."""
        # =====================================================================
        # Move frozen models to device
        # IMPORTANT: Keep VAE in float32 to avoid NaN during encoding
        # U-Net and text encoders can use fp16 since they're more stable
        # =====================================================================
        self.vae.to(self.device, dtype=torch.float32)  # VAE in float32 for stability
        self.unet.to(self.device, dtype=self.weight_dtype)
        self.text_encoder.to(self.device, dtype=self.weight_dtype)
        
        # SDXL has a second text encoder
        if self.is_sdxl and self.text_encoder_2 is not None:
            self.text_encoder_2.to(self.device, dtype=self.weight_dtype)
        
        if self.accelerator.is_main_process:
            print(f"  VAE dtype: float32 (for numerical stability)")
            print(f"  U-Net dtype: {self.weight_dtype}")
        
        # =====================================================================
        # IMPORTANT: Keep trainable models in float32 for numerical stability
        # The CLIP-based sketch encoder and modulation network have precision
        # issues in fp16 that cause NaN. We run them in float32 and disable
        # autocast for their forward passes.
        # =====================================================================
        self.sketch_encoder.float()
        self.modulation_net.float()
        if self.accelerator.is_main_process:
            print("  Keeping sketch_encoder and modulation_net in float32 for stability")
        
        # =====================================================================
        # torch.compile() optimization for H200 (20-40% speedup)
        # Compile trainable models for faster forward/backward
        # =====================================================================
        if self.config.use_torch_compile:
            try:
                if self.accelerator.is_main_process:
                    print("  Applying torch.compile() to trainable models...")
                # Use reduce-overhead mode for repeated execution patterns
                self.sketch_encoder = torch.compile(
                    self.sketch_encoder,
                    mode="reduce-overhead",
                    fullgraph=False,  # Allow graph breaks for dynamic shapes
                )
                self.modulation_net = torch.compile(
                    self.modulation_net,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
                if self.accelerator.is_main_process:
                    print("  ✓ torch.compile() applied successfully")
            except Exception as e:
                if self.accelerator.is_main_process:
                    print(f"  torch.compile() failed ({e}), continuing without compilation")
        
        # Enable gradient checkpointing on U-Net if requested (saves memory)
        if self.config.gradient_checkpointing:
            # For PEFT models, need to access base model
            if hasattr(self, 'has_lora') and self.has_lora:
                self.unet.base_model.enable_gradient_checkpointing()
            else:
                self.unet.enable_gradient_checkpointing()
            if self.accelerator.is_main_process:
                print("  Gradient checkpointing enabled on U-Net")
        
        # =====================================================================
        # Prepare trainable models with accelerator
        # =====================================================================
        # If LoRA is enabled, we need to prepare the U-Net as well since it has
        # trainable parameters now. This is important for DDP synchronization.
        if hasattr(self, 'has_lora') and self.has_lora:
            (
                self.sketch_encoder,
                self.modulation_net,
                self.unet,  # U-Net with LoRA needs DDP wrapping
                self.optimizer,
                self.train_loader,
                self.lr_scheduler,
            ) = self.accelerator.prepare(
                self.sketch_encoder,
                self.modulation_net,
                self.unet,
                self.optimizer,
                self.train_loader,
                self.lr_scheduler,
            )
            if self.accelerator.is_main_process:
                print("  U-Net with LoRA prepared for distributed training")
        else:
            # No LoRA - U-Net stays frozen and doesn't need DDP
            (
                self.sketch_encoder,
                self.modulation_net,
                self.optimizer,
                self.train_loader,
                self.lr_scheduler,
            ) = self.accelerator.prepare(
                self.sketch_encoder,
                self.modulation_net,
                self.optimizer,
                self.train_loader,
                self.lr_scheduler,
            )
        
        # Setup attention extractor AFTER unet is on device
        # MEMORY OPTIMIZATION: Only use LOWEST resolution to drastically reduce memory
        # Higher resolutions (64 for SDXL) store huge attention maps that cause OOM
        # For SDXL: attention is at heights 64 and 32 (from 128x128 latents)
        # For SD2.1: attention is at heights 32, 16, 8 (from 64x64 latents)
        if self.config.memory_efficient_attention:
            if self.is_sdxl:
                attn_resolutions = [32]  # Lowest actual SDXL attention resolution
            else:
                attn_resolutions = [8]   # Lowest SD2.1 resolution
            if self.accelerator.is_main_process:
                print(f"  Memory-efficient mode: using only resolution {attn_resolutions}")
        else:
            if self.is_sdxl:
                attn_resolutions = [32, 64]  # SDXL: attention at 32 and 64 (not 16!)
            else:
                attn_resolutions = [8, 16, 32]   # SD2.1: 64x64 latents
        
        # Update loss function to use same resolutions
        self.attention_loss_fn = AttentionSupervisionLoss(
            lambda_reg=self.config.lambda_reg,
            target_resolutions=attn_resolutions,
        )
        
        # Get the base U-Net model for attention extraction
        # Need to unwrap through accelerator DDP and PEFT layers
        # IMPORTANT: We store this unwrapped model to use for attention extraction
        # forward pass. Using the DDP-wrapped model causes issues when LoRA is
        # enabled because DDP expects all params to receive gradients, but the
        # attention extraction forward doesn't use all LoRA layer outputs.
        self.unet_unwrapped = self.accelerator.unwrap_model(self.unet)
        if hasattr(self.unet_unwrapped, 'base_model'):
            # PEFT model - get the underlying UNet (but keep LoRA active for forward pass)
            # Note: We DON'T go to base_model.model because we want LoRA to be active!
            # The hooks are registered on the base UNet, but forward uses LoRA.
            pass  # Keep unet_unwrapped as the PEFT model
        
        # Get the actual base UNet for hook registration (without PEFT wrapper)
        unet_for_hooks = self.unet_unwrapped
        if hasattr(unet_for_hooks, 'base_model'):
            unet_for_hooks = unet_for_hooks.base_model.model
        
        self.attention_extractor = CrossAttentionExtractorV2(
            unet_for_hooks, 
            target_resolutions=attn_resolutions
        )
        self.attention_extractor.register_hooks()
        
        if self.accelerator.is_main_process:
            print(f"  Attention extractor configured for resolutions: {attn_resolutions}")
            # Log that we're using unwrapped model to avoid DDP issues
            print(f"  U-Net forward calls will use unwrapped model (avoids DDP unused param errors)")
            if hasattr(self.unet_unwrapped, 'base_model'):
                print(f"    Using PEFT model with LoRA (not base_model.model)")
        
        # Initialize trackers
        self._init_trackers()
    
    def _encode_text(self, captions: List[str]) -> torch.Tensor:
        """Encode text captions to embeddings (handles both SD2.1 and SDXL)."""
        if self.is_sdxl:
            return self._encode_text_sdxl(captions)
        else:
            return self._encode_text_sd21(captions)
    
    def _encode_text_sd21(self, captions: List[str]) -> torch.Tensor:
        """Encode text for SD2.1 (single text encoder)."""
        text_inputs = self.tokenizer(
            captions,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        text_input_ids = text_inputs.input_ids.to(self.device)
        
        with torch.no_grad():
            text_embeddings = self.text_encoder(text_input_ids)[0]
        
        return text_embeddings.to(self.weight_dtype)
    
    def _encode_text_sdxl(self, captions: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text for SDXL (two text encoders).
        
        Returns:
            prompt_embeds: Combined text embeddings for U-Net
            pooled_prompt_embeds: Pooled embeddings for additional conditioning
        """
        # Tokenize for both encoders
        text_inputs_1 = self.tokenizer(
            captions,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs_2 = self.tokenizer_2(
            captions,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        
        text_input_ids_1 = text_inputs_1.input_ids.to(self.device)
        text_input_ids_2 = text_inputs_2.input_ids.to(self.device)
        
        with torch.no_grad():
            # Text encoder 1 (CLIP ViT-L)
            prompt_embeds_1 = self.text_encoder(
                text_input_ids_1,
                output_hidden_states=True,
            )
            prompt_embeds_1 = prompt_embeds_1.hidden_states[-2]  # Use penultimate layer
            
            # Text encoder 2 (OpenCLIP ViT-bigG)
            prompt_embeds_2 = self.text_encoder_2(
                text_input_ids_2,
                output_hidden_states=True,
            )
            pooled_prompt_embeds = prompt_embeds_2[0]  # Pooled output
            prompt_embeds_2 = prompt_embeds_2.hidden_states[-2]  # Use penultimate layer
            
            # Concatenate embeddings along feature dimension
            prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
        
        return prompt_embeds.to(self.weight_dtype), pooled_prompt_embeds.to(self.weight_dtype)
    
    def _get_add_time_ids(self, batch_size: int) -> torch.Tensor:
        """
        Get SDXL additional time embeddings (original_size, crop_coords, target_size).
        
        These are required for SDXL's micro-conditioning.
        """
        # For training, we assume images are already at target resolution
        original_size = (self.config.image_size, self.config.image_size)
        target_size = (self.config.image_size, self.config.image_size)
        crop_coords = (0, 0)  # No cropping
        
        add_time_ids = list(original_size + crop_coords + target_size)
        add_time_ids = torch.tensor([add_time_ids], device=self.device)
        add_time_ids = add_time_ids.repeat(batch_size, 1)
        
        return add_time_ids.to(self.weight_dtype)
    
    def _encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to latent space."""
        # Keep images in float32 for VAE encoding to avoid fp16 precision issues
        # The VAE can produce NaN in fp16 with certain input values
        images = images.to(self.device, dtype=torch.float32)
        
        with torch.no_grad():
            # Run VAE in float32 for numerical stability
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        # Check for NaN (should not happen with float32)
        if torch.isnan(latents).any():
            if self.accelerator.is_main_process:
                print(f"WARNING: NaN in VAE latents! Input range: [{images.min():.3f}, {images.max():.3f}]")
        
        return latents
    
    def _prepare_attention_masks(
        self,
        attention_masks_list: List[Dict],
        token_indices_list: List[Dict],
        classes_list: List[List[str]],
        batch_size: int,
    ) -> Tuple[torch.Tensor, List[int], torch.Tensor]:
        """
        Prepare attention masks for loss computation.
        
        For SDXL with 128x128 latents, we resize to the attention resolution (16).
        For SD2.1 with 64x64 latents, we resize to the attention resolution (8).
        
        Returns:
            gt_masks: [B, max_objects, attn_res, attn_res] ground truth masks
            token_indices: List of token indices (flattened)
            valid_mask: [B, max_objects] validity mask
        """
        # Find max number of objects in batch
        max_objects = max(len(classes) for classes in classes_list)
        
        if max_objects == 0:
            return None, [], None
        
        # Get attention resolution from the loss function's target resolutions
        # Use the first (lowest) resolution for consistency
        if hasattr(self, 'attention_loss_fn') and self.attention_loss_fn is not None:
            attn_res = self.attention_loss_fn.target_resolutions[0]
        else:
            attn_res = 16 if self.is_sdxl else 8
        
        # Initialize tensors at attention resolution
        gt_masks = torch.zeros(batch_size, max_objects, attn_res, attn_res, device=self.device)
        valid_mask = torch.zeros(batch_size, max_objects, device=self.device)
        all_token_indices = []
        
        for b_idx in range(batch_size):
            classes = classes_list[b_idx]
            masks = attention_masks_list[b_idx]
            token_indices = token_indices_list[b_idx]
            
            # Get masks - prefer resolution closest to attn_res
            available_res = list(masks.keys()) if masks else []
            if not available_res:
                continue
            
            # Pick best available resolution (closest to attn_res)
            res_key = min(available_res, key=lambda r: abs(r - attn_res))
            
            for obj_idx, class_name in enumerate(classes):
                if obj_idx >= max_objects:
                    break
                
                if class_name in masks.get(res_key, {}):
                    mask = masks[res_key][class_name]
                    
                    # Convert to tensor if needed
                    if not isinstance(mask, torch.Tensor):
                        mask = torch.tensor(mask, dtype=torch.float32)
                    
                    # Resize to attention resolution
                    if mask.shape[-1] != attn_res or mask.shape[-2] != attn_res:
                        mask = F.interpolate(
                            mask.unsqueeze(0).unsqueeze(0).float(),
                            size=(attn_res, attn_res),
                            mode='nearest'
                        ).squeeze()
                    
                    gt_masks[b_idx, obj_idx] = mask.to(self.device)
                    valid_mask[b_idx, obj_idx] = 1.0
                
                # Get token index for this class
                if class_name in token_indices:
                    # Use first token index for this class
                    tok_idx = token_indices[class_name][0] if token_indices[class_name] else 0
                else:
                    tok_idx = 0
                
                if b_idx == 0:  # Only collect once (same for whole batch ideally)
                    all_token_indices.append(tok_idx)
        
        # Pad token_indices to max_objects
        while len(all_token_indices) < max_objects:
            all_token_indices.append(0)
        
        return gt_masks, all_token_indices[:max_objects], valid_mask
    
    def compute_loss(self, batch: Dict) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total training loss for a batch.
        
        Training procedure (following the paper):
        1. Forward U-Net to get noise prediction (frozen, no_grad)
        2. Modulate noise with scale/shift from modulation network
        3. Compute denoised latent ẑ₀ from modulated noise
        4. Pass ẑ₀ through U-Net again to extract cross-attention maps
        5. Supervise attention maps with ground truth
        
        Gradient flow:
        - attention_loss → attention_maps → ẑ₀ → modulated_noise → scale/shift 
          → modulation_net → sketch_features → sketch_encoder
        
        Returns:
            total_loss: Scalar loss tensor
            metrics: Dictionary of individual loss components
        """
        # Use non_blocking=True for async GPU transfers (overlaps with compute)
        images = batch['image'].to(self.device, non_blocking=True)
        sketches = batch['sketch'].to(self.device, non_blocking=True)
        captions = batch['caption']
        is_freehand = batch['is_freehand']
        
        B = images.shape[0]
        
        # Encode images to latent space (frozen VAE, no_grad)
        latents = self._encode_images(images)
        
        # Encode text (frozen text encoder(s), no_grad)
        if self.is_sdxl:
            text_embeddings, pooled_embeddings = self._encode_text(captions)
            # SDXL additional conditioning
            add_time_ids = self._get_add_time_ids(B)
            added_cond_kwargs = {
                "text_embeds": pooled_embeddings,
                "time_ids": add_time_ids,
            }
        else:
            text_embeddings = self._encode_text(captions)
            added_cond_kwargs = None
        
        # Sample noise
        noise = torch.randn_like(latents)
        
        # Sample timesteps (only top 10%)
        timesteps = torch.randint(
            self.config.timestep_min,
            self.config.num_train_timesteps,
            (B,),
            device=self.device,
            dtype=torch.long,
        )
        
        # Add noise to latents
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        # Debug: Check intermediate values for NaN
        if torch.isnan(latents).any():
            if self.accelerator.is_main_process:
                print(f"WARNING: NaN in latents after VAE encoding!")
        if torch.isnan(noisy_latents).any():
            if self.accelerator.is_main_process:
                print(f"WARNING: NaN in noisy_latents after noise addition!")
                print(f"  latents range: [{latents.min():.3f}, {latents.max():.3f}]")
                print(f"  noise range: [{noise.min():.3f}, {noise.max():.3f}]")
                print(f"  timesteps: {timesteps.tolist()}")
        
        # =====================================================================
        # Step 1: Get sketch features (WITH gradients - trainable encoder layers)
        # IMPORTANT: Run in float32 to avoid fp16 precision issues with CLIP
        # =====================================================================
        # Disable autocast to ensure float32 computation
        # (sketch_encoder is kept in float32 during _prepare_for_training)
        with torch.amp.autocast('cuda', enabled=False):
            sketch_features = self.sketch_encoder(
                sketches.float(),
                classes=batch['classes'],
            )  # [B, 512, 14, 14]
        
        # Check for NaN in sketch features (debug)
        if torch.isnan(sketch_features).any():
            if self.accelerator.is_main_process:
                print("WARNING: NaN detected in sketch_features!")
        
        # =====================================================================
        # Step 2: Initial U-Net forward to get noise prediction (frozen, no_grad)
        # Use unwrapped model to avoid DDP tracking issues with LoRA params
        # =====================================================================
        with torch.no_grad():
            unet_kwargs = {
                "sample": noisy_latents.to(self.weight_dtype),
                "timestep": timesteps,
                "encoder_hidden_states": text_embeddings,
            }
            if added_cond_kwargs is not None:
                unet_kwargs["added_cond_kwargs"] = added_cond_kwargs
            
            noise_pred_original = self.unet_unwrapped(**unet_kwargs).sample
        
        # Debug: Check U-Net output for NaN
        if torch.isnan(noise_pred_original).any():
            if self.accelerator.is_main_process:
                print(f"WARNING: NaN in U-Net output (noise_pred_original)!")
                print(f"  Input noisy_latents range: [{noisy_latents.min():.3f}, {noisy_latents.max():.3f}]")
                print(f"  timesteps: {timesteps.tolist()}")
        
        # =====================================================================
        # Step 3: Modulate noise prediction (WITH gradients)
        # IMPORTANT: Run modulation in float32 to avoid fp16 precision issues
        # =====================================================================
        # Disable autocast to ensure float32 computation
        # (modulation_net is kept in float32 during _prepare_for_training)
        with torch.amp.autocast('cuda', enabled=False):
            scale, shift = self.modulation_net(
                sketch_features.float(),
                noise_pred_original.float(),
                noisy_latents.float(),
                timesteps,
            )
        
        # Debug: Check for NaN in scale/shift
        if torch.isnan(scale).any() or torch.isnan(shift).any():
            if self.accelerator.is_main_process:
                print(f"WARNING: NaN detected in scale/shift!")
                print(f"  sketch_features has NaN: {torch.isnan(sketch_features).any()}")
                print(f"  noise_pred_original has NaN: {torch.isnan(noise_pred_original).any()}")
                print(f"  noisy_latents has NaN: {torch.isnan(noisy_latents).any()}")
        
        modulated_noise = noise_pred_original.float() * (1 + scale) + shift
        
        # =====================================================================
        # Step 4: Compute denoised latent ẑ₀ from modulated noise
        # Using the DDPM formula: ẑ₀ = (z_t - sqrt(1-α̅_t) * ε'_θ) / sqrt(α̅_t)
        # 
        # NUMERICAL STABILITY: At high timesteps (t≈1000), sqrt_alpha_prod is 
        # very small (~0.01), causing z0_pred to explode. We clamp to prevent inf.
        # =====================================================================
        # Get alpha values for the timesteps
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
        sqrt_alpha_prod = alphas_cumprod[timesteps] ** 0.5
        sqrt_one_minus_alpha_prod = (1 - alphas_cumprod[timesteps]) ** 0.5
        
        # Clamp sqrt_alpha_prod to prevent division by near-zero
        # At t=1000, alpha_cumprod ≈ 0.0001, sqrt ≈ 0.01
        # Clamp to minimum 0.01 to prevent z0_pred explosion
        sqrt_alpha_prod = sqrt_alpha_prod.clamp(min=0.01)
        
        # Reshape for broadcasting [B] -> [B, 1, 1, 1]
        sqrt_alpha_prod = sqrt_alpha_prod.view(B, 1, 1, 1).float()
        sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.view(B, 1, 1, 1).float()
        
        # Compute denoised latent (WITH gradients through modulated_noise)
        z0_pred = (noisy_latents.float() - sqrt_one_minus_alpha_prod * modulated_noise) / sqrt_alpha_prod
        
        # Clamp z0_pred to reasonable range to prevent numerical instability
        # Typical VAE latents are in range [-4, 4] approximately
        z0_pred = z0_pred.clamp(-10, 10)
        
        # =====================================================================
        # Step 5: Pass ẑ₀ through U-Net to extract cross-attention maps
        # 
        # MEMORY OPTIMIZATION: 
        # 1. Clear CUDA cache before this memory-intensive operation
        # 2. Use autocast for reduced precision
        # 3. Only extract attention at lowest resolution (configured above)
        # =====================================================================
        
        # Skip attention extraction if disabled (saves ~30GB memory)
        if not self.config.attention_supervision:
            attention_maps = {}
        else:
            # Clear memory before the expensive forward pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            self.attention_extractor.clear()
            self.attention_extractor.enable()  # Make sure it's enabled
            
            # Forward through U-Net with denoised latent at t=0 (low noise)
            # We use timestep 0 to get attention maps for the "clean" prediction
            t_zero = torch.zeros(B, device=self.device, dtype=torch.long)
            
            unet_kwargs_attn = {
                "sample": z0_pred.to(self.weight_dtype),
                "timestep": t_zero,
                "encoder_hidden_states": text_embeddings,
            }
            if added_cond_kwargs is not None:
                unet_kwargs_attn["added_cond_kwargs"] = added_cond_kwargs
            
            # Use autocast to reduce memory during the attention extraction forward
            # IMPORTANT: Use unwrapped U-Net to avoid DDP issues with unused params
            # The DDP wrapper expects ALL trainable params to receive gradients, but
            # during attention extraction we only need attention outputs (from hooks).
            # Using the unwrapped model avoids the "parameters did not receive grad" error.
            with torch.amp.autocast('cuda', enabled=self.config.mixed_precision in ["fp16", "bf16"]):
                _ = self.unet_unwrapped(**unet_kwargs_attn).sample
            
            # Get attention maps immediately and clear extractor storage
            attention_maps = self.attention_extractor.get_attention_maps()
            
            # Log brief info on first step only
            if self.global_step == 0 and self.accelerator.is_main_process:
                print(f"[Step 0] Attention maps captured at resolutions: {list(attention_maps.keys())}")
            
            self.attention_extractor.clear()  # Free memory
        
        # =====================================================================
        # Compute losses
        # =====================================================================
        losses = {}
        
        # Denoising loss (MSE) - only for synthetic sketches
        noise_loss = F.mse_loss(modulated_noise, noise.float(), reduction='none')
        noise_loss = noise_loss.mean(dim=[1, 2, 3])  # [B]
        
        # Apply lambda_0 based on freehand/synthetic
        freehand_mask = torch.tensor(is_freehand, device=self.device, dtype=torch.float32)
        # lambda_0 for synthetic, lambda_0_freehand for freehand
        noise_weights = (1 - freehand_mask) * self.config.lambda_0 + freehand_mask * self.config.lambda_0_freehand
        losses['noise'] = (noise_loss * noise_weights).mean()
        
        # Attention supervision loss (GT masks from sketch encoder / segmentation)
        # Only compute if attention supervision is enabled and we have attention maps
        if self.config.attention_supervision and attention_maps:
            gt_masks, token_indices, valid_mask = self._prepare_attention_masks(
                batch['attention_masks'],
                batch['token_indices'],
                batch['classes'],
                B,
            )
            
            if gt_masks is not None and len(token_indices) > 0:
                attn_loss, attn_metrics = self.attention_loss_fn(
                    attention_maps,
                    gt_masks,
                    token_indices,
                    valid_mask,
                )
                losses['attention'] = attn_loss * self.config.lambda_1
            else:
                # Return zero loss connected to z0_pred for gradient flow
                losses['attention'] = z0_pred.sum() * 0.0
        else:
            # Return zero loss connected to z0_pred for gradient flow
            losses['attention'] = z0_pred.sum() * 0.0
            if self.global_step < 10 and self.accelerator.is_main_process:
                print(f"\n[DEBUG Step {self.global_step}] Attention loss SKIPPED:")
                print(f"  attention_supervision={self.config.attention_supervision}")
                print(f"  attention_maps empty: {not attention_maps}")
        
        # Regularization losses (unwrap model to access custom method through DDP)
        unwrapped_modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        reg_losses = unwrapped_modulation_net.compute_regularization_loss(scale, shift)
        losses['scale_l1'] = reg_losses['l1_scale']
        losses['shift_l1'] = reg_losses['l1_shift']
        losses['variance'] = reg_losses['variance']
        
        # Total regularization
        losses['reg'] = self.config.lambda_2 * (
            losses['scale_l1'] + losses['shift_l1'] + losses['variance']
        )
        
        # Total loss
        total_loss = losses['noise'] + losses['attention'] + losses['reg']
        
        # =====================================================================
        # NaN/Inf safety check - set flag for training loop to handle
        # =====================================================================
        nan_detected = torch.isnan(total_loss) or torch.isinf(total_loss)
        
        if nan_detected and self.accelerator.is_main_process:
            print(f"\nWarning: NaN/Inf loss detected!")
            print(f"  noise_loss: {losses['noise'].item() if isinstance(losses['noise'], torch.Tensor) and not torch.isnan(losses['noise']) else 'NaN'}")
            print(f"  attn_loss: {losses['attention'].item() if isinstance(losses['attention'], torch.Tensor) and not torch.isnan(losses['attention']) else 'NaN'}")
            try:
                print(f"  scale mean/std: {scale.mean().item():.4f} / {scale.std().item():.4f}")
                print(f"  shift mean/std: {shift.mean().item():.4f} / {shift.std().item():.4f}")
            except:
                print(f"  scale/shift: contains NaN")
        
        # Collect metrics (use safe defaults for NaN values)
        # OPTIMIZATION: Only call .item() when we actually need to log (every N steps)
        # This avoids GPU-CPU sync on every iteration
        def safe_item(t, default=0.0):
            if isinstance(t, torch.Tensor):
                val = t.item()
                return default if (val != val or abs(val) == float('inf')) else val  # NaN check
            return t
        
        # Only collect full metrics periodically to avoid GPU-CPU sync overhead
        # During gradient accumulation, just return the loss tensor
        collect_full_metrics = (self.global_step % 10 == 0) or (self.global_step < 100)
        
        if collect_full_metrics:
            metrics = {
                'loss/total': safe_item(total_loss),
                'loss/noise': safe_item(losses['noise']),
                'loss/attention': safe_item(losses['attention']),
                'loss/reg': safe_item(losses['reg']),
                'loss/scale_l1': safe_item(losses['scale_l1']),
                'loss/shift_l1': safe_item(losses['shift_l1']),
                'loss/variance': safe_item(losses['variance']),
                'scale/mean': safe_item(scale.mean()),
                'scale/std': safe_item(scale.std()),
                'shift/mean': safe_item(shift.mean()),
                'shift/std': safe_item(shift.std()),
                'freehand_ratio': freehand_mask.mean().item(),
                'nan_detected': 1.0 if nan_detected else 0.0,
            }
        else:
            # Minimal metrics - avoid .item() calls to keep GPU busy
            metrics = {
                'loss/total': total_loss.detach(),  # Keep as tensor, convert later
                'nan_detected': 1.0 if nan_detected else 0.0,
            }
        
        return total_loss, metrics
    
    def _verify_gradients(self):
        """Verify gradients are flowing correctly to trainable parameters."""
        if not self.accelerator.is_main_process:
            return
        
        # Check sketch encoder gradients
        sketch_encoder = self.accelerator.unwrap_model(self.sketch_encoder)
        modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        
        encoder_has_grad = False
        encoder_grad_norm = 0.0
        encoder_nan_count = 0
        for name, param in sketch_encoder.named_parameters():
            if param.requires_grad and param.grad is not None:
                encoder_has_grad = True
                grad_val = param.grad.norm()
                if torch.isnan(grad_val) or torch.isinf(grad_val):
                    encoder_nan_count += 1
                else:
                    encoder_grad_norm += grad_val.item() ** 2
        encoder_grad_norm = encoder_grad_norm ** 0.5
        
        modnet_has_grad = False
        modnet_grad_norm = 0.0
        modnet_nan_count = 0
        for name, param in modulation_net.named_parameters():
            if param.requires_grad and param.grad is not None:
                modnet_has_grad = True
                grad_val = param.grad.norm()
                if torch.isnan(grad_val) or torch.isinf(grad_val):
                    modnet_nan_count += 1
                else:
                    modnet_grad_norm += grad_val.item() ** 2
        modnet_grad_norm = modnet_grad_norm ** 0.5
        
        print(f"\n[Step {self.global_step}] Gradient Verification:")
        print(f"  sketch_encoder has gradients: {encoder_has_grad} (norm: {encoder_grad_norm:.6f}, nan_params: {encoder_nan_count})")
        print(f"  modulation_net has gradients: {modnet_has_grad} (norm: {modnet_grad_norm:.6f}, nan_params: {modnet_nan_count})")
        
        # Check LoRA gradients if enabled
        if hasattr(self, 'has_lora') and self.has_lora:
            unet = self.accelerator.unwrap_model(self.unet)
            lora_has_grad = False
            lora_grad_norm = 0.0
            lora_nan_count = 0
            for name, param in unet.named_parameters():
                if param.requires_grad and param.grad is not None:
                    lora_has_grad = True
                    grad_val = param.grad.norm()
                    if torch.isnan(grad_val) or torch.isinf(grad_val):
                        lora_nan_count += 1
                    else:
                        lora_grad_norm += grad_val.item() ** 2
            lora_grad_norm = lora_grad_norm ** 0.5
            print(f"  LoRA params has gradients: {lora_has_grad} (norm: {lora_grad_norm:.6f}, nan_params: {lora_nan_count})")
            
            if not lora_has_grad:
                print("  ⚠️  WARNING: LoRA params have no gradients - attention loss path is broken!")
            elif lora_grad_norm > 0:
                print("  ✅ LoRA gradients flowing - attention supervision is working!")
        
        if not encoder_has_grad or not modnet_has_grad:
            print("  ⚠️  WARNING: Some trainable modules have no gradients!")
        elif encoder_nan_count > 0 or modnet_nan_count > 0:
            print("  ⚠️  WARNING: Some parameters have NaN/Inf gradients!")
        else:
            print("  ✅ Gradients flowing correctly to all trainable modules")
    
    @torch.no_grad()
    def generate_image(
        self,
        sketch: torch.Tensor,
        prompt: str,
        seed: int = 42,
    ) -> Image.Image:
        """
        Generate an image from a sketch and prompt.
        
        Args:
            sketch: [1, 3, 224, 224] preprocessed sketch tensor
            prompt: Text prompt
            seed: Random seed
        
        Returns:
            Generated PIL Image
        """
        # Get unwrapped models
        sketch_encoder = self.accelerator.unwrap_model(self.sketch_encoder)
        modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        
        sketch_encoder.eval()
        modulation_net.eval()
        
        # Set seed
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Encode text
        if self.is_sdxl:
            text_embeddings, pooled_embeddings = self._encode_text([prompt])
            uncond_embeddings, uncond_pooled = self._encode_text([""])
            # CFG concatenation
            text_embeddings_cfg = torch.cat([uncond_embeddings, text_embeddings])
            pooled_embeddings_cfg = torch.cat([uncond_pooled, pooled_embeddings])
            # Time IDs for CFG (need to double for uncond/cond)
            add_time_ids = self._get_add_time_ids(1)
            add_time_ids_cfg = torch.cat([add_time_ids, add_time_ids])
        else:
            text_embeddings = self._encode_text([prompt])
            uncond_embeddings = self._encode_text([""])
            text_embeddings_cfg = torch.cat([uncond_embeddings, text_embeddings])
        
        # Get sketch features
        sketch = sketch.to(self.device)
        sketch_features = sketch_encoder(sketch.float(), prompt=prompt)  # [1, 512, 14, 14]
        
        # Initialize latents (128x128 for SDXL, 64x64 for SD2.1)
        latents = torch.randn(
            1, 4, self.latent_size, self.latent_size,
            device=self.device,
            dtype=self.weight_dtype,
            generator=generator,
        )
        
        # Set scheduler
        self.inference_scheduler.set_timesteps(self.config.num_inference_steps)
        
        # Scale initial latents for some schedulers
        latents = latents * self.inference_scheduler.init_noise_sigma
        
        # Determine which timesteps to modulate (top 10%)
        modulate_threshold = int(self.config.timestep_min_ratio * self.config.num_train_timesteps)
        
        # Denoising loop
        for t in self.inference_scheduler.timesteps:
            # Expand latents for CFG
            latent_model_input = torch.cat([latents, latents])
            latent_model_input = self.inference_scheduler.scale_model_input(latent_model_input, t)
            
            # Prepare U-Net kwargs
            unet_kwargs = {
                "sample": latent_model_input,
                "timestep": t,
                "encoder_hidden_states": text_embeddings_cfg,
            }
            if self.is_sdxl:
                unet_kwargs["added_cond_kwargs"] = {
                    "text_embeds": pooled_embeddings_cfg,
                    "time_ids": add_time_ids_cfg,
                }
            
            # Predict noise (use unwrapped model for consistency)
            noise_pred = self.unet_unwrapped(**unet_kwargs).sample
            
            # Split predictions
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            
            # Apply CFG
            noise_pred = noise_pred_uncond + self.config.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )
            
            # Apply modulation only for high-noise timesteps
            if t >= modulate_threshold:
                scale, shift = modulation_net(
                    sketch_features.float(),
                    noise_pred.float(),
                    latents.float(),
                    torch.tensor([t], device=self.device),
                )
                noise_pred = noise_pred.float() * (1 + scale) + shift
                noise_pred = noise_pred.to(self.weight_dtype)
            
            # Step
            latents = self.inference_scheduler.step(
                noise_pred, t, latents, generator=generator
            ).prev_sample
        
        # Decode latents
        latents = latents / self.vae.config.scaling_factor
        image = self.vae.decode(latents).sample
        
        # Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)
        
        return Image.fromarray(image)
    
    def _log_to_csv(self, metrics: dict):
        """Log metrics to local CSV file for easy access."""
        csv_path = self.output_dir / 'training_log.csv'
        file_exists = csv_path.exists()
        
        # Select key metrics to log
        row = {
            'step': metrics.get('step', 0),
            'epoch': metrics.get('epoch', 0),
            'loss_avg': metrics.get('loss/avg', 0),
            'loss_total': metrics.get('loss/total', 0),
            'loss_noise': metrics.get('loss/noise', 0),
            'loss_attention': metrics.get('loss/attention', 0),
            'loss_reg': metrics.get('loss/reg', 0),
            'lr': metrics.get('lr', 0),
            'nan_detected': metrics.get('nan_detected', 0),
        }
        
        with open(csv_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    
    def validate(self):
        """
        Run validation: generate images for test sketches and log to tracker.
        RUNS ON ALL GPUs IN PARALLEL - each GPU generates a subset of samples.
        
        MEMORY MANAGEMENT: SDXL inference needs significant GPU memory.
        We properly offload optimizer state to CPU, run validation, then restore.
        """
        import sys
        
        rank = self.accelerator.process_index
        world_size = self.accelerator.num_processes
        is_main = self.accelerator.is_main_process
        
        # Print BEFORE any synchronization to see which GPUs reach here
        print(f"    [GPU {rank}] Entering validate() at step {self.global_step}...", flush=True)
        sys.stdout.flush()
        
        # Use accelerator's wait_for_everyone instead of raw barrier
        # This is more robust and handles edge cases better
        self.accelerator.wait_for_everyone()
        
        print(f"    [GPU {rank}] Passed initial sync, starting validation...", flush=True)
        sys.stdout.flush()
        
        if is_main:
            print(f"\n  Running validation at step {self.global_step} on {world_size} GPUs...", flush=True)
        
        # Flag to control debug printing (only print once per validation)
        self._first_val_sample = True
        
        import gc
        
        # =========================================================================
        # STEP 1: AGGRESSIVELY FREE ALL GPU MEMORY
        # =========================================================================
        
        # 1a. Zero gradients (frees gradient tensors)
        self.optimizer.zero_grad(set_to_none=True)
        
        # 1b. CRITICAL: Clear attention maps from training - these are HUGE!
        self.attention_extractor.clear()
        
        # 1c. Move optimizer state to CPU
        optimizer_params_to_restore = []
        
        for param_group in self.optimizer.param_groups:
            for p in param_group['params']:
                if p in self.optimizer.state:
                    state = self.optimizer.state[p]
                    for key in list(state.keys()):
                        val = state[key]
                        if isinstance(val, torch.Tensor) and val.device.type == 'cuda':
                            state[key] = val.cpu()
                            optimizer_params_to_restore.append((p, key))
        
        # 1d. Force full synchronization and memory release
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        
        # Debug: ALL GPUs report memory status
        allocated_before = torch.cuda.memory_allocated() / 1e9
        reserved_before = torch.cuda.memory_reserved() / 1e9
        print(f"    [GPU {rank}] Memory after cleanup: {allocated_before:.1f}GB allocated, {reserved_before:.1f}GB reserved", flush=True)
        sys.stdout.flush()
        
        # =========================================================================
        # STEP 2: RUN VALIDATION (single image at a time, with cleanup between)
        # =========================================================================
        
        # Get unwrapped models for inference
        sketch_encoder = self.accelerator.unwrap_model(self.sketch_encoder)
        modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        
        sketch_encoder.eval()
        modulation_net.eval()
        
        # Sketch preprocessing
        from torchvision import transforms as T
        sketch_transform = T.Compose([
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]
            ),
        ])
        
        logged_images = []
        
        # Validate over 10 freehand and 10 synthetic samples TOTAL (split across GPUs)
        max_val_samples = 10
        
        # Distribute samples across GPUs
        freehand_samples = self.val_freehand_samples[:max_val_samples]
        synthetic_samples = self.val_synthetic_samples[:max_val_samples]
        
        # Each GPU takes a subset: rank 0 gets [0, world_size, 2*world_size, ...]
        my_freehand = [s for i, s in enumerate(freehand_samples) if i % world_size == rank]
        my_synthetic = [s for i, s in enumerate(synthetic_samples) if i % world_size == rank]
        
        # Debug: ALL GPUs report their sample counts
        print(f"    [GPU {rank}] Assigned {len(my_freehand)} freehand + {len(my_synthetic)} synthetic samples", flush=True)
        sys.stdout.flush()
        
        # Debug: Verify we're using trained models (only main process)
        if is_main:
            with torch.no_grad():
                sample_param = next(modulation_net.parameters())
                param_norm = sample_param.norm().item()
                print(f"    Modulation net param norm: {param_norm:.4f} (should change with training)", flush=True)
        
        # Track sketch feature norms to verify differences between freehand/synthetic
        freehand_feature_norms = []
        synthetic_feature_norms = []
        
        for i, sample in enumerate(my_freehand):
            try:
                # Debug: Print before loading to track which GPU hangs
                print(f"    [GPU {rank}] Starting freehand {i+1}: {sample['sample_id']}...", flush=True)
                sys.stdout.flush()
                
                # Load and preprocess sketch
                sketch_img = Image.open(sample['sketch_path']).convert('RGB')
                sketch_tensor = sketch_transform(sketch_img).unsqueeze(0)
                
                # Generate image
                generated, feat_info = self._generate_image_for_validation(
                    sketch_tensor,
                    sample['caption'],
                    sketch_encoder,
                    modulation_net,
                    seed=self.config.seed + i,
                )
                feat_norm, feat_mean, feat_std, feat_fp = feat_info
                freehand_feature_norms.append((feat_norm, feat_mean, feat_std, feat_fp))
                
                # Create comparison image (all on CPU/PIL - no GPU tensors)
                # Generated is 1024x1024, resize sketch to match
                sketch_resized = sketch_img.resize((1024, 1024))
                comparison = Image.new('RGB', (2048, 1024))
                comparison.paste(sketch_resized, (0, 0))
                comparison.paste(generated, (1024, 0))
                
                if WANDB_AVAILABLE and self.config.report_to == "wandb":
                    logged_images.append(wandb.Image(
                        comparison,
                        caption=f"Freehand {sample['sample_id']}: {sample['caption'][:50]}..."
                    ))
                
                # CRITICAL: Aggressively free ALL GPU memory after each sample
                del generated, sketch_tensor, sketch_img, sketch_resized, comparison
                gc.collect()
                torch.cuda.empty_cache()
                
                print(f"    [GPU {rank}] Freehand {i+1}: {sample['sample_id']} feat(norm={feat_norm:.2f}, mean={feat_mean:.4f}, std={feat_std:.4f})", flush=True)
                print(f"             fingerprint: {feat_fp[:5]}...", flush=True)
                sys.stdout.flush()
                
            except Exception as e:
                print(f"    [GPU {rank}] Error generating freehand {sample['sample_id']}: {e}", flush=True)
                sys.stdout.flush()
        
        # Generate for synthetic samples (distributed)
        for i, sample in enumerate(my_synthetic):
            try:
                # Debug: Print before loading to track which GPU hangs
                print(f"    [GPU {rank}] Starting synthetic {i+1}: {sample['sample_id']}...", flush=True)
                sys.stdout.flush()
                
                # Load and preprocess sketch
                sketch_img = Image.open(sample['sketch_path']).convert('RGB')
                sketch_tensor = sketch_transform(sketch_img).unsqueeze(0)
                
                # Generate image
                generated, feat_info = self._generate_image_for_validation(
                    sketch_tensor,
                    sample['caption'],
                    sketch_encoder,
                    modulation_net,
                    seed=self.config.seed + i,
                )
                feat_norm, feat_mean, feat_std, feat_fp = feat_info
                synthetic_feature_norms.append((feat_norm, feat_mean, feat_std, feat_fp))
                
                # Create comparison image (all on CPU/PIL)
                # Generated is 1024x1024, resize sketch to match
                sketch_resized = sketch_img.resize((1024, 1024))
                comparison = Image.new('RGB', (2048, 1024))
                comparison.paste(sketch_resized, (0, 0))
                comparison.paste(generated, (1024, 0))
                
                if WANDB_AVAILABLE and self.config.report_to == "wandb":
                    logged_images.append(wandb.Image(
                        comparison,
                        caption=f"Synthetic {sample['sample_id']}: {sample['caption'][:50]}..."
                    ))
                
                # CRITICAL: Aggressively free ALL GPU memory after each sample
                del generated, sketch_tensor, sketch_img, sketch_resized, comparison
                gc.collect()
                torch.cuda.empty_cache()
                
                print(f"    [GPU {rank}] Synthetic {i+1}: {sample['sample_id']} feat(norm={feat_norm:.2f}, mean={feat_mean:.4f}, std={feat_std:.4f})", flush=True)
                print(f"             fingerprint: {feat_fp[:5]}...", flush=True)
                sys.stdout.flush()
                
            except Exception as e:
                print(f"    [GPU {rank}] Error generating synthetic {sample['sample_id']}: {e}", flush=True)
                sys.stdout.flush()
        
        # Debug: Print feature norm differences between freehand and synthetic
        if freehand_feature_norms and synthetic_feature_norms:
            # Extract just the norms for summary
            fh_norms = [f[0] for f in freehand_feature_norms]
            syn_norms = [f[0] for f in synthetic_feature_norms]
            fh_mean = sum(fh_norms) / len(fh_norms)
            syn_mean = sum(syn_norms) / len(syn_norms)
            print(f"    [GPU {rank}] Summary - Freehand avg norm: {fh_mean:.2f}, Synthetic avg norm: {syn_mean:.2f}", flush=True)
        
        # CRITICAL: Synchronize ALL GPUs before gather to prevent timeout
        # Use accelerator.wait_for_everyone() instead of raw barrier for robustness
        print(f"    [GPU {rank}] Waiting for all GPUs before gather...", flush=True)
        sys.stdout.flush()
        self.accelerator.wait_for_everyone()
        print(f"    [GPU {rank}] All GPUs synced, starting gather...", flush=True)
        sys.stdout.flush()
        
        # Gather images from all processes to main process
        # Each process has its own logged_images list
        all_logged_images = [None] * world_size
        torch.distributed.all_gather_object(all_logged_images, logged_images)
        
        # Only main process does the logging
        if is_main:
            # Flatten the gathered lists
            combined_images = []
            for gpu_images in all_logged_images:
                if gpu_images:
                    combined_images.extend(gpu_images)
            
            # Log to tracker
            if combined_images and self.config.report_to == "wandb":
                self.accelerator.log({
                    'validation/images': combined_images,
                }, step=self.global_step)
                print(f"    Logged {len(combined_images)} validation images from {world_size} GPUs")
            
            logged_images = combined_images  # For local saving
        
            # Save locally as well (only main process)
            val_dir = self.output_dir / 'validation' / f'step_{self.global_step:06d}'
            val_dir.mkdir(parents=True, exist_ok=True)
            
            for i, img in enumerate(logged_images):
                img_path = val_dir / f'{i:03d}.png'
                if hasattr(img, '_image'):
                    img._image.save(img_path)
        
        # =========================================================================
        # STEP 3: CLEAN UP AND RESTORE
        # =========================================================================
        sketch_encoder.train()
        modulation_net.train()
        
        # CRITICAL: Clear any attention maps that accumulated during validation inference
        self.attention_extractor.clear()
        
        # Clear validation intermediates
        del logged_images
        gc.collect()
        torch.cuda.empty_cache()
        
        # Debug: memory before restore (only main process prints)
        mem_before_restore = torch.cuda.memory_allocated() / 1e9
        if is_main:
            print(f"    Memory before optimizer restore: {mem_before_restore:.1f}GB")
        
        # Restore optimizer state to GPU
        for p, key in optimizer_params_to_restore:
            if p in self.optimizer.state and key in self.optimizer.state[p]:
                self.optimizer.state[p][key] = self.optimizer.state[p][key].to(self.device)
        
        # CRITICAL: Re-register attention hooks for training
        self.attention_extractor.register_hooks()
        
        gc.collect()
        torch.cuda.empty_cache()
        
        allocated_after = torch.cuda.memory_allocated() / 1e9
        if is_main:
            print(f"    Validation complete. Final memory: {allocated_after:.1f}GB (started at {allocated_before:.1f}GB)")
    
    @torch.no_grad()
    def _generate_image_for_validation(
        self,
        sketch: torch.Tensor,
        prompt: str,
        sketch_encoder,
        modulation_net,
        seed: int = 42,
        num_inference_steps: int = 20,  # Reduced from 50 for memory
    ) -> Image.Image:
        """
        Generate an image from a sketch and prompt using provided models.
        This is used internally for validation. Handles both SD2.1 and SDXL.
        
        Uses fewer inference steps (20 vs 50) to reduce memory pressure during training.
        """
        # CRITICAL: Disable attention hooks during validation to prevent memory leak
        # The attention_extractor hooks capture attention maps which accumulate ~80GB!
        self.attention_extractor.remove_hooks()
        
        # Set seed
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Encode text (handles SDXL vs SD2.1) - use autocast for BF16
        with torch.autocast(device_type='cuda', dtype=self.weight_dtype):
            if self.is_sdxl:
                text_embeddings, pooled_embeddings = self._encode_text([prompt])
                uncond_embeddings, uncond_pooled = self._encode_text([""])
                text_embeddings_cfg = torch.cat([uncond_embeddings, text_embeddings])
                pooled_embeddings_cfg = torch.cat([uncond_pooled, pooled_embeddings])
                add_time_ids = self._get_add_time_ids(1)
                add_time_ids_cfg = torch.cat([add_time_ids, add_time_ids])
            else:
                text_embeddings = self._encode_text([prompt])
                uncond_embeddings = self._encode_text([""])
                text_embeddings_cfg = torch.cat([uncond_embeddings, text_embeddings])
            
            # Get sketch features - ensure correct dtype for BF16 inference
            sketch = sketch.to(device=self.device, dtype=torch.float32)
            sketch_features = sketch_encoder(sketch, prompt=prompt)  # [1, 512, 14, 14]
            
            # Store feature stats for debugging - norm alone is misleading due to L2 normalization
            feature_norm = sketch_features.norm().item()
            feature_mean = sketch_features.mean().item()
            feature_std = sketch_features.std().item()
            # Hash first 10 values as a "fingerprint" to check if features differ
            feature_fingerprint = sketch_features.flatten()[:10].cpu().tolist()
            feature_fingerprint = [round(v, 4) for v in feature_fingerprint]
        
        # Initialize latents (128x128 for SDXL, 64x64 for SD2.1)
        latents = torch.randn(
            1, 4, self.latent_size, self.latent_size,
            device=self.device,
            dtype=self.weight_dtype,
            generator=generator,
        )
        
        # Set scheduler - use reduced steps for validation to save memory
        self.inference_scheduler.set_timesteps(num_inference_steps)
        
        # Scale initial latents for some schedulers
        latents = latents * self.inference_scheduler.init_noise_sigma
        
        # Determine which timesteps to modulate (top 10% = timesteps >= 900)
        modulate_threshold = int(self.config.timestep_min_ratio * self.config.num_train_timesteps)
        
        # Debug: count how many timesteps get modulated
        modulated_count = 0
        total_steps = len(self.inference_scheduler.timesteps)
        
        # Denoising loop - use autocast for BF16 to avoid dtype mismatch
        for t in self.inference_scheduler.timesteps:
            with torch.autocast(device_type='cuda', dtype=self.weight_dtype):
                # Expand latents for CFG
                latent_model_input = torch.cat([latents, latents])
                latent_model_input = self.inference_scheduler.scale_model_input(latent_model_input, t)
                
                # Prepare U-Net kwargs
                unet_kwargs = {
                    "sample": latent_model_input,
                    "timestep": t,
                    "encoder_hidden_states": text_embeddings_cfg,
                }
                if self.is_sdxl:
                    unet_kwargs["added_cond_kwargs"] = {
                        "text_embeds": pooled_embeddings_cfg,
                        "time_ids": add_time_ids_cfg,
                    }
                
                # Predict noise (use unwrapped model for consistency)
                noise_pred = self.unet_unwrapped(**unet_kwargs).sample
                
                # Split predictions
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                
                # Apply CFG
                noise_pred = noise_pred_uncond + self.config.guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )
                
                # Apply modulation only for high-noise timesteps (t >= 900 for 0.9 ratio)
                if t >= modulate_threshold:
                    modulated_count += 1
                    scale, shift = modulation_net(
                        sketch_features.float(),
                        noise_pred.float(),
                        latents.float(),
                        torch.tensor([t], device=self.device),
                    )
                    # Debug: show scale/shift magnitude on first modulated step
                    if modulated_count == 1:
                        scale_mag = scale.abs().mean().item()
                        shift_mag = shift.abs().mean().item()
                        # Only print for first sample of validation
                        if hasattr(self, '_first_val_sample'):
                            print(f"      Modulation applied: scale_mag={scale_mag:.4f}, shift_mag={shift_mag:.4f}")
                    
                    noise_pred = noise_pred.float() * (1 + scale) + shift
                    noise_pred = noise_pred.to(self.weight_dtype)
            
            # Step (outside autocast for scheduler precision)
            latents = self.inference_scheduler.step(
                noise_pred, t, latents, generator=generator
            ).prev_sample
        
        # Debug: Report modulation coverage (only once per validation)
        if hasattr(self, '_first_val_sample') and self._first_val_sample:
            print(f"      Modulation applied to {modulated_count}/{total_steps} timesteps (threshold={modulate_threshold})")
            self._first_val_sample = False
        
        # Decode latents - use autocast for VAE
        with torch.autocast(device_type='cuda', dtype=self.weight_dtype):
            latents = latents / self.vae.config.scaling_factor
            image = self.vae.decode(latents).sample
        
        # Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
        image = (image * 255).astype(np.uint8)
        
        # Return both norm and fingerprint for debugging
        return Image.fromarray(image), (feature_norm, feature_mean, feature_std, feature_fingerprint)
    
    def save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint. Only saves on main process."""
        # Wait for all processes
        self.accelerator.wait_for_everyone()
        
        if not self.accelerator.is_main_process:
            return
        
        # Get unwrapped models
        sketch_encoder = self.accelerator.unwrap_model(self.sketch_encoder)
        modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        
        checkpoint = {
            'global_step': self.global_step,
            'epoch': self.epoch,
            'sketch_encoder_state_dict': sketch_encoder.state_dict(),
            'modulation_net_state_dict': modulation_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'lr_scheduler_state_dict': self.lr_scheduler.state_dict(),
            'config': self.config.to_dict(),
        }
        
        # Save LoRA weights if enabled
        if hasattr(self, 'has_lora') and self.has_lora:
            unet = self.accelerator.unwrap_model(self.unet)
            # Only save LoRA adapter weights (not full U-Net)
            lora_state_dict = {}
            for name, param in unet.named_parameters():
                if param.requires_grad:
                    lora_state_dict[name] = param.data.cpu()
            checkpoint['lora_state_dict'] = lora_state_dict
            checkpoint['lora_config'] = {
                'rank': self.config.lora_rank,
                'alpha': self.config.lora_alpha,
            }
        
        # Save latest
        checkpoint_path = self.output_dir / 'checkpoint_latest.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save numbered checkpoint
        numbered_path = self.output_dir / f'checkpoint_{self.global_step:06d}.pt'
        torch.save(checkpoint, numbered_path)
        
        if is_best:
            best_path = self.output_dir / 'checkpoint_best.pt'
            torch.save(checkpoint, best_path)
        
        print(f"  Saved checkpoint: {numbered_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint. All processes load to ensure sync."""
        if self.accelerator.is_main_process:
            print(f"Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint.get('epoch', 0)
        
        # Get unwrapped models
        sketch_encoder = self.accelerator.unwrap_model(self.sketch_encoder)
        modulation_net = self.accelerator.unwrap_model(self.modulation_net)
        
        # Load state dicts - use strict=False to handle potential architecture differences
        # (e.g., fused QKV attention vs separate in_proj/out_proj)
        try:
            sketch_encoder.load_state_dict(checkpoint['sketch_encoder_state_dict'], strict=True)
        except RuntimeError as e:
            if self.accelerator.is_main_process:
                print(f"  Warning: Strict loading failed for sketch_encoder: {e}")
                print(f"  Attempting non-strict loading...")
            missing, unexpected = sketch_encoder.load_state_dict(
                checkpoint['sketch_encoder_state_dict'], strict=False
            )
            if self.accelerator.is_main_process:
                if missing:
                    print(f"  Missing keys: {len(missing)}")
                if unexpected:
                    print(f"  Unexpected keys: {len(unexpected)}")
        
        modulation_net.load_state_dict(checkpoint['modulation_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
        
        # Load LoRA weights if they exist and LoRA is enabled
        if hasattr(self, 'has_lora') and self.has_lora and 'lora_state_dict' in checkpoint:
            unet = self.accelerator.unwrap_model(self.unet)
            lora_state_dict = checkpoint['lora_state_dict']
            
            # Load each LoRA parameter
            current_state = dict(unet.named_parameters())
            loaded_count = 0
            for name, param_data in lora_state_dict.items():
                if name in current_state:
                    current_state[name].data.copy_(param_data)
                    loaded_count += 1
            
            if self.accelerator.is_main_process:
                print(f"  Loaded {loaded_count} LoRA parameter tensors")
        
        # Ensure all processes are synchronized after loading
        self.accelerator.wait_for_everyone()
        
        if self.accelerator.is_main_process:
            print(f"  Resumed from step {self.global_step}, epoch {self.epoch}")
    
    def train(self):
        """Main training loop with multi-GPU support via Accelerate."""
        if self.accelerator.is_main_process:
            print("\n" + "=" * 60)
            print("Starting training...")
            print(f"  Num GPUs: {self.accelerator.num_processes}")
            print(f"  Batch size per GPU: {self.config.batch_size}")
            print(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
            print(f"  Effective batch size: {self.config.batch_size * self.accelerator.num_processes * self.config.gradient_accumulation_steps}")
            print("=" * 60)
        
        self.sketch_encoder.train()
        self.modulation_net.train()
        
        # Training loop
        running_loss = 0.0
        log_steps = 0
        nan_count = 0  # Track NaN occurrences
        
        # Progress bar (only on main process)
        progress_bar = tqdm(
            total=self.config.num_iterations,
            initial=self.global_step,
            desc="Training",
            disable=not self.accelerator.is_main_process,
        )
        
        while self.global_step < self.config.num_iterations:
            for batch in self.train_loader:
                if self.global_step >= self.config.num_iterations:
                    break
                
                # Forward pass with gradient accumulation context
                with self.accelerator.accumulate(self.sketch_encoder, self.modulation_net):
                    loss, metrics = self.compute_loss(batch)
                    
                    # Check for NaN loss - DO NOT SKIP! This desynchronizes GPUs!
                    # Instead, just zero the loss and continue
                    if torch.isnan(loss) or torch.isinf(loss) or metrics.get('nan_detected', False):
                        nan_count += 1
                        if self.accelerator.is_main_process and nan_count <= 10:
                            print(f"\nNaN loss detected (count: {nan_count}) - using zero loss", flush=True)
                        loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype, requires_grad=True)
                    
                    # Backward pass (accelerator handles mixed precision and scaling)
                    self.accelerator.backward(loss)
                    
                    # Check for NaN gradients after backward (before clipping)
                    has_nan_grad = False
                    if self.accelerator.sync_gradients:
                        for name, param in self.modulation_net.named_parameters():
                            if param.grad is not None and (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                                has_nan_grad = True
                                break
                        if not has_nan_grad:
                            for name, param in self.sketch_encoder.named_parameters():
                                if param.requires_grad and param.grad is not None:
                                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                        has_nan_grad = True
                                        break
                    
                    if has_nan_grad:
                        nan_count += 1
                        if self.accelerator.is_main_process and nan_count <= 10:
                            print(f"\nNaN gradient detected (count: {nan_count}) - zeroing grads but continuing", flush=True)
                        # Don't skip/continue - just zero grads and continue the iteration
                        for param in self.modulation_net.parameters():
                            if param.grad is not None:
                                param.grad.zero_()
                        for param in self.sketch_encoder.parameters():
                            if param.requires_grad and param.grad is not None:
                                param.grad.zero_()
                    
                    # Gradient verification (every 100 steps in the first 1000 steps)
                    if self.global_step < 1000 and self.global_step % 100 == 0:
                        self._verify_gradients()
                    
                    # Gradient clipping
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            list(self.modulation_net.parameters()) + 
                            [p for p in self.sketch_encoder.parameters() if p.requires_grad],
                            max_norm=self.config.max_grad_norm,
                        )
                    
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                # Handle loss accumulation - convert tensor to float if needed
                loss_val = metrics.get('loss/total', 0.0)
                if isinstance(loss_val, torch.Tensor):
                    loss_val = loss_val.item()  # Only sync here when we actually need it
                running_loss += loss_val
                log_steps += 1
                
                # Update global step when gradients are synced
                if self.accelerator.sync_gradients:
                    self.global_step += 1
                    
                    # Compute average loss
                    avg_loss = running_loss / log_steps
                    running_loss = 0.0
                    log_steps = 0
                    
                    # Ensure all metrics are floats for logging
                    log_metrics = {}
                    for k, v in metrics.items():
                        if isinstance(v, torch.Tensor):
                            log_metrics[k] = v.item()
                        else:
                            log_metrics[k] = v
                    
                    # Add extra metrics
                    log_metrics['lr'] = self.lr_scheduler.get_last_lr()[0]
                    log_metrics['epoch'] = self.epoch
                    log_metrics['step'] = self.global_step
                    log_metrics['loss/avg'] = avg_loss
                    
                    # Log to tracker (SKIP - this can cause hangs in multi-GPU)
                    # self.accelerator.log(log_metrics, step=self.global_step)
                    # Only main process logs to wandb
                    if self.accelerator.is_main_process:
                        self.accelerator.log(log_metrics, step=self.global_step)
                    
                    # LOCAL CSV LOGGING - Always accessible!
                    if self.accelerator.is_main_process:
                        self._log_to_csv(log_metrics)
                    
                    # Update progress bar (only main process to avoid interleaved output)
                    if self.accelerator.is_main_process:
                        progress_bar.set_postfix({
                            'loss': f"{avg_loss:.4f}",
                            'lr': f"{log_metrics['lr']:.2e}",
                            'epoch': self.epoch,
                        })
                        progress_bar.update(1)
                    
                    # Checkpointing (save BEFORE validation so checkpoint exists)
                    if self.global_step % self.config.save_interval == 0:
                        self.save_checkpoint()
                    
                    # Validation - ALL processes must call this
                    if self.global_step % self.config.val_interval == 0:
                        self.validate()
                        # CRITICAL: All processes must wait for validation to complete
                        self.accelerator.wait_for_everyone()
                        self.sketch_encoder.train()
                        self.modulation_net.train()
            
            # End of epoch
            self.epoch += 1
        
        progress_bar.close()
        
        # Final save
        self.save_checkpoint()
        
        # Final validation (skipped - run offline)
        # Final validation - all processes must wait
        self.validate()
        self.accelerator.wait_for_everyone()
        
        if self.accelerator.is_main_process:
            print("\n" + "=" * 60)
            print("Training complete!")
            print("=" * 60)
        
        self.accelerator.end_training()


def main():
    """Main entry point for training. Use with accelerate launch for multi-GPU."""
    parser = argparse.ArgumentParser(description="Train SketchingReality")
    
    # Data arguments
    parser.add_argument('--data_root', type=str, default='data/organized',
                       help='Path to organized data directory')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of dataloader workers per GPU')
    parser.add_argument('--prefetch_factor', type=int, default=2,
                       help='Number of batches to prefetch per worker')
    parser.add_argument('--image_size', type=int, default=512,
                       help='Image size (paper default: 512 for SD2.1; use 1024 for SDXL appendix experiments)')
    
    # Model arguments
    parser.add_argument('--sd_model_id', type=str, default='stabilityai/stable-diffusion-2-1-base',
                       help='Stable Diffusion model ID')
    parser.add_argument('--sketch_encoder_path', type=str,
                       default='Scene-Sketch-Segmentation/sketch_seg_best_miou.pth',
                       help='Path to sketch encoder checkpoint')
    parser.add_argument('--backbone', type=str, default='sd21', choices=['sd21', 'sdxl'],
                       help='Diffusion backbone (paper default: sd21)')
    parser.add_argument('--finetune_layers', type=int, default=3,
                       help='Number of sketch encoder layers to finetune')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=2,
                       help='Batch size per GPU')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=16,
                       help='Gradient accumulation steps')
    parser.add_argument('--num_iterations', type=int, default=5000,
                       help='Total training iterations')
    parser.add_argument('--learning_rate', type=float, default=1e-5,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                       help='Weight decay')
    parser.add_argument('--warmup_steps', type=int, default=100,
                       help='Warmup steps')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                       help='Max gradient norm for clipping')
    
    # Loss arguments
    parser.add_argument('--lambda_0', type=float, default=1.0,
                       help='Denoising loss weight for synthetic sketches')
    parser.add_argument('--lambda_0_freehand', type=float, default=0.0,
                       help='Denoising loss weight for freehand sketches (0=ignore, try 0.1-0.5)')
    parser.add_argument('--lambda_1', type=float, default=1.0,
                       help='Attention loss weight')
    parser.add_argument('--lambda_2', type=float, default=0.1,
                       help='Regularization weight')
    parser.add_argument('--lambda_reg', type=float, default=0.1,
                       help='Attention loss regularization term')
    
    # Diffusion arguments
    parser.add_argument('--timestep_min_ratio', type=float, default=0.9,
                       help='Only train on top X%% timesteps (default 0.9 = top 10%%)')
    parser.add_argument('--num_inference_steps', type=int, default=50,
                       help='Number of inference steps for validation')
    parser.add_argument('--guidance_scale', type=float, default=7.5,
                       help='CFG guidance scale')
    
    # Validation arguments
    parser.add_argument('--val_interval', type=int, default=500,
                       help='Validation interval (iterations)')
    parser.add_argument('--num_val_samples', type=int, default=20,
                       help='Number of validation samples per type')
    
    # Checkpointing
    parser.add_argument('--save_interval', type=int, default=1000,
                       help='Checkpoint save interval')
    parser.add_argument('--output_dir', type=str, default='outputs/training',
                       help='Output directory')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    
    # Logging arguments
    parser.add_argument('--wandb_project', type=str, default='sketching-reality',
                       help='WandB project name')
    parser.add_argument('--wandb_run_name', type=str, default=None,
                       help='WandB run name')
    parser.add_argument('--report_to', type=str, default='wandb',
                       choices=['wandb', 'tensorboard', 'none'],
                       help='Where to report training metrics')
    
    # Hardware arguments
    parser.add_argument('--mixed_precision', type=str, default='fp16',
                       choices=['no', 'fp16', 'bf16'],
                       help='Mixed precision mode')
    parser.add_argument('--allow_tf32', action='store_true', default=True,
                       help='Allow TF32 on Ampere GPUs')
    parser.add_argument('--no_tf32', action='store_true',
                       help='Disable TF32')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    # Performance optimization arguments
    parser.add_argument('--use_torch_compile', action='store_true', default=False,
                       help='Use torch.compile() for faster training')
    parser.add_argument('--use_fused_adamw', action='store_true', default=False,
                       help='Use fused AdamW optimizer (CUDA)')
    parser.add_argument('--gradient_checkpointing', action='store_true', default=True,
                       help='Enable gradient checkpointing on U-Net')
    parser.add_argument('--no_gradient_checkpointing', action='store_true',
                       help='Disable gradient checkpointing')
    
    # Memory optimization arguments
    parser.add_argument('--memory_efficient_attention', action='store_true', default=False,
                       help='Use memory-efficient attention (only lowest resolution; deviates from paper defaults)')
    parser.add_argument('--no_memory_efficient_attention', action='store_true',
                       help='Disable memory-efficient attention')
    parser.add_argument('--attention_supervision', action='store_true', default=True,
                       help='Enable attention supervision loss')
    parser.add_argument('--no_attention_supervision', action='store_true',
                       help='Disable attention supervision to save memory')
    
    # LoRA arguments (optional appendix-style backbone fine-tuning)
    parser.add_argument('--use_lora', action='store_true', default=False,
                       help='Enable optional LoRA on U-Net cross-attention layers')
    parser.add_argument('--lora_rank', type=int, default=8,
                       help='LoRA rank (lower = fewer params)')
    parser.add_argument('--lora_alpha', type=int, default=8,
                       help='LoRA alpha (scaling = alpha/rank)')
    parser.add_argument('--lora_dropout', type=float, default=0.0,
                       help='LoRA dropout rate')
    
    args = parser.parse_args()
    
    # Handle TF32
    allow_tf32 = args.allow_tf32 and not args.no_tf32
    
    # Handle memory optimization flags
    memory_efficient_attention = args.memory_efficient_attention and not args.no_memory_efficient_attention
    attention_supervision = args.attention_supervision and not args.no_attention_supervision
    
    # Handle performance optimization flags
    gradient_checkpointing = args.gradient_checkpointing and not args.no_gradient_checkpointing
    
    # Handle report_to
    report_to = args.report_to if args.report_to != 'none' else None
    
    # Create config
    config = TrainingConfig(
        # Data
        data_root=args.data_root,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        image_size=args.image_size,
        # Model
        sd_model_id=args.sd_model_id,
        sketch_encoder_path=args.sketch_encoder_path,
        backbone=args.backbone,
        finetune_layers=args.finetune_layers,
        # Training
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_iterations=args.num_iterations,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        # Performance optimization
        use_torch_compile=args.use_torch_compile,
        use_fused_adamw=args.use_fused_adamw,
        gradient_checkpointing=gradient_checkpointing,
        # Loss
        lambda_0=args.lambda_0,
        lambda_0_freehand=args.lambda_0_freehand,
        lambda_1=args.lambda_1,
        lambda_2=args.lambda_2,
        lambda_reg=args.lambda_reg,
        # Diffusion
        timestep_min_ratio=args.timestep_min_ratio,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        # Validation
        val_interval=args.val_interval,
        num_val_samples=args.num_val_samples,
        # Checkpointing
        save_interval=args.save_interval,
        output_dir=args.output_dir,
        # Logging
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        report_to=report_to if report_to else 'none',
        # Hardware
        mixed_precision=args.mixed_precision,
        allow_tf32=allow_tf32,
        seed=args.seed,
        # Memory optimization
        memory_efficient_attention=memory_efficient_attention,
        attention_supervision=attention_supervision,
        # LoRA configuration
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    
    # Create trainer
    trainer = SketchingRealityTrainer(config)
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()