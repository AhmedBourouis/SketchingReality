#!/usr/bin/env python3
"""Paper-faithful inference entry point for SketchingReality.

This script exposes the main-method inference path described in the paper:
- Stable Diffusion 2.1 backbone
- Semantic sketch encoder + modulation network from a training checkpoint
- DDIM sampling with modulation applied only on the top 10% timesteps

It supports both single-image inference and batch generation over an organized
dataset split using the paired caption files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (  # noqa: E402
    create_modulation_network,
    create_sketch_encoder,
    resolve_sketch_encoder_checkpoint_path,
)

try:
    from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
except ImportError as exc:  # pragma: no cover - surfaced at runtime for users
    raise RuntimeError(
        "Inference requires diffusers and transformers. "
        "Install the paper dependencies before running this script."
    ) from exc


def resolve_device(device: str) -> torch.device:
    """Resolve a requested device string to a torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def resolve_weight_dtype(mixed_precision: str, device: torch.device) -> torch.dtype:
    """Map mixed-precision mode to a safe torch dtype."""
    if device.type != "cuda":
        return torch.float32
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    return torch.float32


def read_prompt(prompt: Optional[str], prompt_file: Optional[str]) -> str:
    """Resolve a prompt from CLI text or a file path."""
    if prompt is not None:
        return prompt.strip()
    if prompt_file is not None:
        return Path(prompt_file).read_text().strip()
    raise ValueError("A prompt is required for single-image inference.")


def collect_dataset_jobs(
    data_root: Path,
    split: str,
    sketch_type: str,
) -> List[Tuple[str, Path, str]]:
    """Collect `(sample_id, sketch_path, prompt)` tuples from organized data."""
    sketch_root = data_root / split / "sketches" / sketch_type
    caption_root = data_root / split / "captions"

    if not sketch_root.exists():
        raise FileNotFoundError(f"Sketch directory not found: {sketch_root}")
    if not caption_root.exists():
        raise FileNotFoundError(f"Caption directory not found: {caption_root}")

    jobs: List[Tuple[str, Path, str]] = []
    for sketch_path in sorted(sketch_root.rglob("*.png")):
        relative_id = sketch_path.relative_to(sketch_root).with_suffix("")
        caption_path = caption_root / relative_id.with_suffix(".txt")
        if not caption_path.exists():
            raise FileNotFoundError(
                f"Missing caption for sketch {sketch_path}: expected {caption_path}"
            )
        prompt = caption_path.read_text().strip()
        jobs.append((str(relative_id), sketch_path, prompt))

    return jobs


class SketchingRealityInference:
    """Inference wrapper for the paper's SD2.1 model."""

    def __init__(
        self,
        checkpoint_path: str,
        sketch_encoder_path: Optional[str],
        sd_model_id: Optional[str],
        device: torch.device,
        mixed_precision: str,
        num_inference_steps: Optional[int],
        guidance_scale: Optional[float],
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint_config = checkpoint.get("config", {})

        backbone = checkpoint_config.get("backbone", "sd21")
        if backbone != "sd21":
            raise ValueError(
                "This inference entry point targets the paper's SD2.1 model. "
                f"The checkpoint declares backbone='{backbone}'."
            )

        if checkpoint_config.get("use_lora", False):
            raise ValueError(
                "This checkpoint was trained with LoRA adapters enabled. "
                "The paper inference entry point only supports the main SD2.1 checkpoint path."
            )

        self.weight_dtype = resolve_weight_dtype(mixed_precision, device)
        self.sd_model_id = sd_model_id or checkpoint_config.get(
            "sd_model_id", "stabilityai/stable-diffusion-2-1-base"
        )
        self.num_inference_steps = num_inference_steps or checkpoint_config.get(
            "num_inference_steps", 50
        )
        self.guidance_scale = guidance_scale
        if self.guidance_scale is None:
            self.guidance_scale = checkpoint_config.get("guidance_scale", 7.5)
        self.timestep_min_ratio = checkpoint_config.get("timestep_min_ratio", 0.9)
        self.num_train_timesteps = checkpoint_config.get("num_train_timesteps", 1000)
        self.finetune_layers = checkpoint_config.get("finetune_layers", 3)
        self.latent_size = 64

        resolved_sketch_encoder_path = resolve_sketch_encoder_checkpoint_path(sketch_encoder_path)
        if not resolved_sketch_encoder_path.exists():
            raise FileNotFoundError(
                "Semantic sketch encoder checkpoint not found. "
                f"Looked for: {resolved_sketch_encoder_path}"
            )

        self.sketch_transform = Compose([
            Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
            ToTensor(),
            Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ])

        self.vae = AutoencoderKL.from_pretrained(
            self.sd_model_id,
            subfolder="vae",
            torch_dtype=torch.float32,
        ).to(self.device, dtype=torch.float32)
        self.vae.eval()

        self.unet = UNet2DConditionModel.from_pretrained(
            self.sd_model_id,
            subfolder="unet",
            torch_dtype=self.weight_dtype,
        ).to(self.device, dtype=self.weight_dtype)
        self.unet.eval()

        self.text_encoder = CLIPTextModel.from_pretrained(
            self.sd_model_id,
            subfolder="text_encoder",
            torch_dtype=self.weight_dtype,
        ).to(self.device, dtype=self.weight_dtype)
        self.text_encoder.eval()

        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.sd_model_id,
            subfolder="tokenizer",
        )
        self.scheduler = DDIMScheduler.from_pretrained(
            self.sd_model_id,
            subfolder="scheduler",
        )

        self.sketch_encoder = create_sketch_encoder(
            checkpoint_path=str(resolved_sketch_encoder_path),
            device=str(self.device),
            finetune_layers=self.finetune_layers,
        )
        self.sketch_encoder = self.sketch_encoder.to(self.device, dtype=torch.float32)
        self.sketch_encoder.eval()

        self.modulation_net = create_modulation_network(backbone="sd21", device=str(self.device))
        self.modulation_net = self.modulation_net.to(self.device, dtype=torch.float32)
        self.modulation_net.eval()

        self._load_trainable_weights(checkpoint)

        for module in (self.vae, self.unet, self.text_encoder, self.sketch_encoder, self.modulation_net):
            for param in module.parameters():
                param.requires_grad = False

    def _load_trainable_weights(self, checkpoint: dict) -> None:
        """Load the trainable modules saved by training."""
        try:
            self.sketch_encoder.load_state_dict(checkpoint["sketch_encoder_state_dict"], strict=True)
        except RuntimeError:
            self.sketch_encoder.load_state_dict(
                checkpoint["sketch_encoder_state_dict"],
                strict=False,
            )

        self.modulation_net.load_state_dict(checkpoint["modulation_net_state_dict"], strict=True)

    def _encode_text(self, captions: Sequence[str]) -> torch.Tensor:
        """Encode text prompts with the SD2.1 text encoder."""
        text_inputs = self.tokenizer(
            list(captions),
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(self.device)
        text_embeddings = self.text_encoder(text_input_ids)[0]
        return text_embeddings.to(self.weight_dtype)

    @torch.no_grad()
    def generate_image(self, sketch_image: Image.Image, prompt: str, seed: int) -> Image.Image:
        """Generate a photorealistic image from a sketch and prompt."""
        generator = torch.Generator(device=self.device).manual_seed(seed)

        sketch_tensor = self.sketch_transform(sketch_image.convert("RGB")).unsqueeze(0)
        sketch_tensor = sketch_tensor.to(self.device, dtype=torch.float32)
        sketch_features = self.sketch_encoder(sketch_tensor, prompt=prompt)

        text_embeddings = self._encode_text([prompt])
        uncond_embeddings = self._encode_text([""])
        text_embeddings_cfg = torch.cat([uncond_embeddings, text_embeddings])

        latents = torch.randn(
            1,
            4,
            self.latent_size,
            self.latent_size,
            device=self.device,
            dtype=self.weight_dtype,
            generator=generator,
        )

        self.scheduler.set_timesteps(self.num_inference_steps)
        latents = latents * self.scheduler.init_noise_sigma
        modulate_threshold = int(self.timestep_min_ratio * self.num_train_timesteps)

        for timestep in self.scheduler.timesteps:
            latent_model_input = torch.cat([latents, latents])
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, timestep)

            noise_pred = self.unet(
                sample=latent_model_input,
                timestep=timestep,
                encoder_hidden_states=text_embeddings_cfg,
            ).sample

            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            if int(timestep) >= modulate_threshold:
                scale, shift = self.modulation_net(
                    sketch_features.float(),
                    noise_pred.float(),
                    latents.float(),
                    torch.tensor([int(timestep)], device=self.device),
                )
                noise_pred = noise_pred.float() * (1 + scale) + shift
                noise_pred = noise_pred.to(self.weight_dtype)

            latents = self.scheduler.step(
                noise_pred,
                timestep,
                latents,
                generator=generator,
            ).prev_sample

        latents = latents.float() / self.vae.config.scaling_factor
        image = self.vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).astype(np.uint8)
        return Image.fromarray(image)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(description="SketchingReality paper-method inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Training checkpoint to load")
    parser.add_argument(
        "--sketch_encoder_path",
        type=str,
        default=None,
        help="Optional semantic sketch encoder checkpoint path",
    )
    parser.add_argument(
        "--sd_model_id",
        type=str,
        default=None,
        help="Optional Stable Diffusion 2.1 model ID override",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to run on (default: auto)",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode for CUDA inference",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=None,
        help="Override the number of DDIM inference steps",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="Override classifier-free guidance scale",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")

    parser.add_argument("--sketch", type=str, default=None, help="Single sketch image path")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt for single-image inference")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help="Optional text file containing the single-image prompt",
    )
    parser.add_argument("--output", type=str, default=None, help="Output path for single-image inference")

    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Root of organized data for batch inference",
    )
    parser.add_argument("--split", type=str, default="test", help="Dataset split for batch inference")
    parser.add_argument(
        "--sketch_type",
        type=str,
        default="freehand",
        choices=["freehand", "synthetic"],
        help="Sketch type for batch inference",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for batch inference",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for the number of batch samples",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs in batch mode",
    )
    return parser


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate CLI mode selection."""
    single_mode = args.sketch is not None
    batch_mode = args.data_root is not None

    if single_mode == batch_mode:
        parser.error("Choose exactly one mode: single-image (--sketch) or batch (--data_root).")

    if single_mode:
        if args.output is None:
            parser.error("Single-image mode requires --output.")
        if args.prompt is None and args.prompt_file is None:
            parser.error("Single-image mode requires --prompt or --prompt_file.")
        if args.prompt is not None and args.prompt_file is not None:
            parser.error("Use only one of --prompt or --prompt_file.")
    else:
        if args.output_dir is None:
            parser.error("Batch mode requires --output_dir.")


def main() -> None:
    """Run the inference CLI."""
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args, parser)

    device = resolve_device(args.device)
    inference = SketchingRealityInference(
        checkpoint_path=args.checkpoint,
        sketch_encoder_path=args.sketch_encoder_path,
        sd_model_id=args.sd_model_id,
        device=device,
        mixed_precision=args.mixed_precision,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
    )

    if args.sketch is not None:
        prompt = read_prompt(args.prompt, args.prompt_file)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image = Image.open(args.sketch).convert("RGB")
        generated = inference.generate_image(image, prompt, seed=args.seed)
        generated.save(output_path)
        print(f"Saved generated image to {output_path}")
        return

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs = collect_dataset_jobs(data_root, args.split, args.sketch_type)
    if args.limit is not None:
        jobs = jobs[: args.limit]

    print(
        f"Running batch inference for {len(jobs)} samples "
        f"from {data_root / args.split / 'sketches' / args.sketch_type}"
    )

    for index, (sample_id, sketch_path, prompt) in enumerate(jobs):
        destination = output_dir / Path(sample_id).with_suffix(".png")
        destination.parent.mkdir(parents=True, exist_ok=True)

        if destination.exists() and not args.overwrite:
            continue

        image = Image.open(sketch_path).convert("RGB")
        generated = inference.generate_image(image, prompt, seed=args.seed + index)
        generated.save(destination)

    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()