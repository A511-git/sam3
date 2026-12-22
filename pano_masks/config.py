"""YAML and CLI configuration for panorama mask generation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

DEFAULT_PROMPTS = [
    "floor",
    "walls",
    "ceilings",
]


@dataclass
class PanoMaskConfig:
    input: str = ""
    output: str = "./output"
    config_path: str = "configs/pano_masks.yaml"
    recursive: bool = False
    overwrite: bool = False
    hf_key: str = ""
    version: str = "sam3.1"
    device: str = "cuda"
    dtype: str = "bfloat16"
    threshold: float = 0.40
    mask_dilate: int = 0
    pad_ratio: float = 0.20
    prompts: List[str] = field(default_factory=lambda: list(DEFAULT_PROMPTS))
    skip_prompts: List[str] = field(default_factory=list)


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        return {}
    with open(config_path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data or {}


def apply_yaml(config: PanoMaskConfig, data: Dict[str, Any]) -> PanoMaskConfig:
    pipeline = data.get("pipeline", {})
    sam = data.get("sam", {})
    geometry = data.get("geometry", {})

    if "hf_key" in pipeline:
        config.hf_key = str(pipeline["hf_key"] or "")
    if "recursive" in pipeline:
        config.recursive = bool(pipeline["recursive"])
    if "overwrite" in pipeline:
        config.overwrite = bool(pipeline["overwrite"])

    if "version" in sam:
        config.version = str(sam["version"])
    if "device" in sam:
        config.device = str(sam["device"])
    if "dtype" in sam:
        config.dtype = str(sam["dtype"])
    if "threshold" in sam:
        config.threshold = float(sam["threshold"])
    if "mask_dilate" in sam:
        config.mask_dilate = int(sam["mask_dilate"])
    if "prompts" in sam and sam["prompts"] is not None:
        config.prompts = [str(prompt) for prompt in sam["prompts"]]
    if "skip_prompts" in sam and sam["skip_prompts"] is not None:
        config.skip_prompts = [str(prompt) for prompt in sam["skip_prompts"]]

    if "pad_ratio" in geometry:
        config.pad_ratio = float(geometry["pad_ratio"])

    return config


def default_config_path() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    return repo_root / "configs" / "pano_masks.yaml"


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> PanoMaskConfig:
    config = PanoMaskConfig()
    path = Path(config_path) if config_path else default_config_path()
    config.config_path = str(path)
    apply_yaml(config, load_yaml_config(path))

    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if hasattr(config, key):
                setattr(config, key, value)
    return config
