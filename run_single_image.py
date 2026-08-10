#!/usr/bin/env python3
"""Minimal single-image FlowEdit inference with optional SPE forward noise."""

import argparse
import gc
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from FlowEdit_utils import FlowEditFLUX, FlowEditSD3, filter_segmentations


MODEL_DEFAULTS = {
    "FLUX": {
        "model_path": "black-forest-labs/FLUX.1-dev",
        "T_steps": 28,
        "n_avg": 1,
        "src_guidance_scale": 1.5,
        "tar_guidance_scale": 5.5,
        "n_min": 0,
        "n_max": 24,
        "seed": 10,
        "size_divisor": 32,
    },
    "SD3": {
        "model_path": "stabilityai/stable-diffusion-3-medium-diffusers",
        "T_steps": 50,
        "n_avg": 1,
        "src_guidance_scale": 3.5,
        "tar_guidance_scale": 13.5,
        "n_min": 0,
        "n_max": 33,
        "seed": 42,
        "size_divisor": 16,
    },
}


def build_rope_2d(height: int, width: int, channels: int, device: torch.device) -> torch.Tensor:
    if channels % 4 != 0:
        raise ValueError("SPE channels must be divisible by 4.")

    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dim_each = channels // 4
    inv_freq = 1.0 / (
        10000
        ** (torch.arange(dim_each, device=device, dtype=torch.float32) / dim_each)
    )
    x_emb = x[..., None] * inv_freq
    y_emb = y[..., None] * inv_freq
    rope = torch.cat(
        [torch.sin(x_emb), torch.cos(x_emb), torch.sin(y_emb), torch.cos(y_emb)],
        dim=-1,
    )
    return rope.permute(2, 0, 1).contiguous()


class SPE(nn.Module):
    def __init__(self, channels: int = 16):
        super().__init__()
        self.channels = channels
        self.proj = nn.Linear(channels, 1)

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        _, height, width = masks.shape
        rope = build_rope_2d(height, width, self.channels, masks.device)
        spe_map = torch.zeros(1, height, width, device=masks.device, dtype=masks.dtype)

        for mask in masks:
            area = mask.sum()
            if area.item() < 1:
                continue
            value = (rope * mask.unsqueeze(0)).sum(dim=(1, 2)) / area
            region_code = self.proj(value.unsqueeze(0))[0, 0].to(spe_map.dtype)
            spe_map[0][mask.bool()] = region_code

        return spe_map


class SPEExtractor:
    def __init__(self, checkpoint_path: str, config_name: str, device: torch.device):
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            from sam2.build_sam import build_sam2
        except ImportError as exc:
            raise ImportError(
                "SAM2 is required for automatic SPE extraction. Follow the SAM2 installation "
                "section in README.md, or provide an existing --spe_map_path."
            ) from exc

        checkpoint = Path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {checkpoint}")

        self.device = device
        sam_model = build_sam2(
            config_name,
            str(checkpoint),
            device=str(device),
            apply_postprocessing=False,
        )
        self.mask_generator = SAM2AutomaticMaskGenerator(sam_model)
        self.spe = SPE(channels=16).to(device).eval()

    def generate(self, image: Image.Image) -> np.ndarray:
        image_np = np.asarray(image.convert("RGB"))
        raw_masks = self.mask_generator.generate(image_np)
        masks = filter_segmentations(raw_masks, image_np.shape[0], image_np.shape[1])
        segmentations = [
            torch.from_numpy(mask["segmentation"].astype(np.float32))
            for mask in masks
            if mask.get("segmentation") is not None
        ]
        if not segmentations:
            raise RuntimeError("SAM2 did not produce a usable segmentation mask.")

        masks_tensor = torch.stack(segmentations).to(self.device)
        with torch.inference_mode():
            spe_map = self.spe(masks_tensor)
        return spe_map.cpu().numpy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edit one image with FlowEdit using SD3 or FLUX, optionally with SPE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input_image", required=True, help="Path to the source image.")
    parser.add_argument("--source_prompt", required=True, help="Prompt describing the source image.")
    parser.add_argument("--target_prompt", required=True, help="Prompt describing the desired image.")
    parser.add_argument("--output_path", default="outputs/edited.png", help="Output image path.")
    parser.add_argument("--model_type", choices=["SD3", "FLUX"], default="FLUX")
    parser.add_argument(
        "--model_path",
        default=None,
        help="Local Diffusers checkpoint directory or Hugging Face model ID.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda or cuda:0.")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--max_dimension", type=int, default=1024)
    parser.add_argument("--local_files_only", action="store_true")

    parser.add_argument("--T_steps", type=int, default=None)
    parser.add_argument("--n_avg", type=int, default=None)
    parser.add_argument("--src_guidance_scale", type=float, default=None)
    parser.add_argument("--tar_guidance_scale", type=float, default=None)
    parser.add_argument("--n_min", type=int, default=None)
    parser.add_argument("--n_max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--use_spe", action="store_true", help="Enable SPE structured forward noise.")
    parser.add_argument(
        "--spe_map_path",
        default=None,
        help="Load an existing .npy map, or save the generated map here if the file is absent.",
    )
    parser.add_argument("--spe_noise_scale", type=float, default=0.9)
    parser.add_argument("--spe_scale", type=float, default=0.1)
    parser.add_argument(
        "--sam2_checkpoint",
        default="checkpoints/sam2_hiera_large.pt",
        help="SAM2 checkpoint used when an SPE map must be generated.",
    )
    parser.add_argument(
        "--sam2_config",
        default="configs/sam2/sam2_hiera_l.yaml",
        help="SAM2 Hydra config name matching the checkpoint.",
    )
    parser.add_argument(
        "--spe_device",
        default=None,
        help="Device for SAM2/SPE extraction; defaults to --device.",
    )
    return parser.parse_args()


def resolve_parameters(args: argparse.Namespace) -> dict:
    defaults = MODEL_DEFAULTS[args.model_type]
    names = (
        "T_steps",
        "n_avg",
        "src_guidance_scale",
        "tar_guidance_scale",
        "n_min",
        "n_max",
        "seed",
    )
    params = {
        name: getattr(args, name) if getattr(args, name) is not None else defaults[name]
        for name in names
    }
    if params["T_steps"] < 1 or params["n_avg"] < 1:
        raise ValueError("T_steps and n_avg must be positive.")
    if not 0 <= params["n_min"] <= params["n_max"] <= params["T_steps"]:
        raise ValueError("Expected 0 <= n_min <= n_max <= T_steps.")
    if args.model_type == "SD3" and (
        params["src_guidance_scale"] <= 1 or params["tar_guidance_scale"] <= 1
    ):
        raise ValueError("SD3 requires both guidance scales to be greater than 1.")
    if args.max_dimension < defaults["size_divisor"]:
        raise ValueError(
            f"max_dimension must be at least {defaults['size_divisor']} for {args.model_type}."
        )
    if args.spe_noise_scale < 0 or args.spe_scale < 0:
        raise ValueError("SPE scales must be non-negative.")
    if not args.source_prompt.strip() or not args.target_prompt.strip():
        raise ValueError("source_prompt and target_prompt must not be empty.")
    if args.spe_map_path and Path(args.spe_map_path).suffix.lower() != ".npy":
        raise ValueError("spe_map_path must end with .npy.")
    return params


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_image(path: str, max_dimension: int, divisor: int) -> Image.Image:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    original_size = image.size
    if max(image.size) > max_dimension:
        scale = max_dimension / max(image.size)
        resized = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(resized, Image.Resampling.LANCZOS)

    width = image.width - image.width % divisor
    height = image.height - image.height % divisor
    if width < divisor or height < divisor:
        raise ValueError(f"The aligned image size would be too small: {width}x{height}.")
    image = image.crop((0, 0, width, height))
    print(f"[SPE-FlowEdit] Image size: {original_size[0]}x{original_size[1]} -> {width}x{height}")
    return image


def load_pipeline(model_type: str, model_path: str, dtype: torch.dtype, local_only: bool):
    from diffusers import FluxPipeline, StableDiffusion3Pipeline

    pipeline_class = FluxPipeline if model_type == "FLUX" else StableDiffusion3Pipeline
    print(f"[SPE-FlowEdit] Loading {model_type} from {model_path}")
    pipe = pipeline_class.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=local_only,
    )
    return pipe, pipe.scheduler


def prepare_spe_map(args: argparse.Namespace, image: Image.Image, device: torch.device):
    if not args.use_spe:
        return None

    map_path = Path(args.spe_map_path) if args.spe_map_path else None
    if map_path and map_path.is_file():
        print(f"[SPE-FlowEdit] Loading SPE map from {map_path}")
        return np.load(map_path, allow_pickle=False)

    spe_device = torch.device(args.spe_device) if args.spe_device else device
    print(f"[SPE-FlowEdit] Generating SPE map on {spe_device}")
    extractor = SPEExtractor(args.sam2_checkpoint, args.sam2_config, spe_device)
    spe_map = extractor.generate(image)
    del extractor
    gc.collect()
    if spe_device.type == "cuda":
        torch.cuda.empty_cache()

    if map_path:
        map_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(map_path, spe_map)
        print(f"[SPE-FlowEdit] Saved SPE map to {map_path}")
    return spe_map


def autocast_context(device: torch.device, dtype: torch.dtype):
    enabled = device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}
    if enabled:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def main() -> None:
    args = parse_args()
    params = resolve_parameters(args)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU inference requires --dtype float32.")

    defaults = MODEL_DEFAULTS[args.model_type]
    model_path = args.model_path or defaults["model_path"]
    input_path = Path(args.input_image).resolve()
    output_path = Path(args.output_path).resolve()
    if input_path == output_path:
        raise ValueError("output_path must not overwrite input_image.")
    image = prepare_image(args.input_image, args.max_dimension, defaults["size_divisor"])

    seed_everything(params["seed"])
    spe_map = prepare_spe_map(args, image, device)
    # Release SAM2 before loading the diffusion model to reduce peak CPU/GPU memory.
    pipe, scheduler = load_pipeline(args.model_type, model_path, dtype, args.local_files_only)
    # SPE and model initialization use random numbers; isolate them from editing noise.
    seed_everything(params["seed"])
    pipe = pipe.to(device)

    print(
        "[SPE-FlowEdit] "
        f"T={params['T_steps']}, n_avg={params['n_avg']}, "
        f"CFG={params['src_guidance_scale']}->{params['tar_guidance_scale']}, "
        f"n={params['n_min']}..{params['n_max']}, seed={params['seed']}, "
        f"SPE={'on' if args.use_spe else 'off'}"
    )

    image_tensor = pipe.image_processor.preprocess(image).to(device=device, dtype=dtype)
    with torch.inference_mode(), autocast_context(device, dtype):
        source_denorm = pipe.vae.encode(image_tensor).latent_dist.mode()
    source_latent = (
        source_denorm - pipe.vae.config.shift_factor
    ) * pipe.vae.config.scaling_factor

    edit_function = FlowEditFLUX if args.model_type == "FLUX" else FlowEditSD3
    target_latent = edit_function(
        pipe,
        scheduler,
        source_latent,
        args.source_prompt,
        args.target_prompt,
        "",
        params["T_steps"],
        params["n_avg"],
        params["src_guidance_scale"],
        params["tar_guidance_scale"],
        params["n_min"],
        params["n_max"],
        use_spe_fwd_noise=args.use_spe,
        spe_map=spe_map,
        spe_noise_scale=args.spe_noise_scale,
        spe_scale=args.spe_scale,
    )

    target_denorm = (
        target_latent / pipe.vae.config.scaling_factor
    ) + pipe.vae.config.shift_factor
    with torch.inference_mode(), autocast_context(device, dtype):
        decoded = pipe.vae.decode(target_denorm, return_dict=False)[0]
    result = pipe.image_processor.postprocess(decoded)[0]

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"[SPE-FlowEdit] Saved edited image to {output_path}")


if __name__ == "__main__":
    main()
