"""SAM 3 model load, autocast inference, and per-prompt panorama masks."""

from contextlib import nullcontext
import gc
import os
import re
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import PanoMaskConfig
from .geometry import prepare_pano_for_sam, restore_mask_to_original
from .paths import JobPaths


def sanitize_prompt_filename(prompt: str) -> str:
    """Sanitize a prompt into a filename, e.g. 'coffee table' -> 'coffee_table'."""
    clean = prompt.strip().lower()
    clean = re.sub(r"\s+", "_", clean)
    clean = re.sub(r"[^\w\-]", "", clean)
    return clean or "unnamed_mask"


def extract_binary_mask_from_state(state: dict, height: int, width: int) -> np.ndarray:
    """Extract a union binary mask (H, W) uint8 {0, 255} from processor state."""
    combined = np.zeros((height, width), dtype=np.uint8)
    if "masks" not in state or state["masks"] is None:
        return combined

    masks_tensor = state["masks"]
    if hasattr(masks_tensor, "numel") and masks_tensor.numel() == 0:
        return combined

    try:
        if hasattr(masks_tensor, "detach"):
            masks_np = masks_tensor.detach().cpu().numpy()
        else:
            masks_np = np.asarray(masks_tensor)

        if masks_np.ndim == 4:
            masks_np = np.squeeze(masks_np, axis=1)
        if masks_np.ndim == 2:
            masks_np = masks_np[np.newaxis, ...]

        for mask in masks_np:
            binary_mask = (mask > 0).astype(np.uint8) * 255
            combined = cv2.bitwise_or(combined, binary_mask)
    except Exception:
        return combined

    return combined


def dilate_mask(mask: np.ndarray, dilate_pixels: int = 15) -> np.ndarray:
    """Dilate a binary mask with an elliptical kernel."""
    if dilate_pixels <= 0:
        return mask.copy()

    kernel_size = 2 * dilate_pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.dilate(mask, kernel, iterations=1)


def get_autocast_dtype(dtype_str: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    key = dtype_str.lower()
    if key not in mapping:
        raise ValueError(
            f"Unsupported dtype '{dtype_str}'. Use bfloat16, float16, or float32."
        )
    return mapping[key]


def inference_autocast(device: str, dtype_str: str):
    """Return the SAM 3 autocast context. float32 and CPU skip autocast."""
    import torch

    if device != "cuda" or dtype_str.lower() == "float32":
        return nullcontext()
    return torch.autocast("cuda", dtype=get_autocast_dtype(dtype_str))


def load_sam_model(config: PanoMaskConfig) -> Tuple[Any, Any]:
    """Load the native SAM 3 image model and processor."""
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    hf_token = (
        config.hf_key
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token

    device = "cuda" if (torch.cuda.is_available() and config.device != "cpu") else "cpu"
    print(f"Using torch {torch.__version__} on {device}")
    model = build_sam3_image_model(
        device=device,
        eval_mode=True,
        load_from_HF=True,
        version=config.version,
    )
    processor = Sam3Processor(
        model=model,
        device=device,
        confidence_threshold=config.threshold,
    )
    return model, processor


def unload_sam_model(model: Any, processor: Any) -> None:
    """Drop SAM references and free CUDA cache."""
    import torch

    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_multi_prompt_segmentation(
    processor: Any,
    image_rgb: np.ndarray,
    config: PanoMaskConfig,
    restore_meta: Optional[Dict[str, int]] = None,
    masks_output_dir=None,
) -> np.ndarray:
    """
    Run text prompts on one prepared panorama.

    Each prompt mask is restored to original coordinates when restore_meta is
    given, saved individually, and unioned unless listed in skip_prompts.
    """
    height, width = image_rgb.shape[:2]
    orig_h = restore_meta["orig_height"] if restore_meta else height
    orig_w = restore_meta["orig_width"] if restore_meta else width
    union_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    skip_set = {prompt.strip().lower() for prompt in (config.skip_prompts or [])}
    skip_set.update(sanitize_prompt_filename(prompt) for prompt in (config.skip_prompts or []))

    image_pil = Image.fromarray(image_rgb)
    state = processor.set_image(image_pil)
    if hasattr(processor, "set_confidence_threshold"):
        processor.set_confidence_threshold(config.threshold, state)

    unique_prompts = list(dict.fromkeys(config.prompts))

    try:
        for prompt in unique_prompts:
            clean_name = sanitize_prompt_filename(prompt)
            prompt_mask = np.zeros((height, width), dtype=np.uint8)

            try:
                state = processor.set_text_prompt(prompt, state)
                prompt_mask = extract_binary_mask_from_state(state, height, width)
                processor.reset_all_prompts(state)
            except Exception:
                prompt_mask = np.zeros((height, width), dtype=np.uint8)

            if restore_meta is not None:
                prompt_mask = restore_mask_to_original(prompt_mask, restore_meta)

            if masks_output_dir is not None:
                cv2.imwrite(str(masks_output_dir / f"{clean_name}.png"), prompt_mask)

            prompt_norm = prompt.strip().lower()
            if prompt_norm in skip_set or clean_name in skip_set:
                continue
            union_mask = cv2.bitwise_or(union_mask, prompt_mask)
    finally:
        if hasattr(processor, "reset_all_prompts"):
            processor.reset_all_prompts(state)
        del state

    return union_mask


def run_pano_mask_job(
    processor: Any,
    job: JobPaths,
    config: PanoMaskConfig,
) -> np.ndarray:
    """Prepare one panorama, run SAM, save per-prompt and combined masks."""
    image_bgr = cv2.imread(str(job.image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {job.image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    prepared, meta = prepare_pano_for_sam(image_rgb, pad_ratio=config.pad_ratio)
    cv2.imwrite(
        str(job.intermediate_dir / "rolled_padded_image.png"),
        cv2.cvtColor(prepared, cv2.COLOR_RGB2BGR),
    )

    device = getattr(processor, "device", config.device)
    with inference_autocast(device, config.dtype):
        union_mask = run_multi_prompt_segmentation(
            processor=processor,
            image_rgb=prepared,
            config=config,
            restore_meta=meta,
            masks_output_dir=job.masks_dir,
        )

    final_mask = dilate_mask(union_mask, dilate_pixels=config.mask_dilate)
    cv2.imwrite(str(job.masks_dir / "final_mask.png"), final_mask)
    return final_mask
