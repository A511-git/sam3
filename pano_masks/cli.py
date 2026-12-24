"""CLI for panorama SAM 3 mask generation."""

import argparse
import sys
from typing import List, Optional, Sequence

from .config import load_config
from .paths import discover_jobs
from .sam_runner import load_sam_model, run_pano_mask_job, unload_sam_model


def split_prompt_values(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Flatten repeated and comma-separated prompt flags into a list."""
    if not values:
        return None
    prompts: List[str] = []
    for value in values:
        prompts.extend(part.strip() for part in value.split(",") if part.strip())
    return prompts or None


def ask(label: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default else ""
    raw = input(f"{label}{suffix}: ").strip()
    if raw:
        return raw
    if default is not None:
        return default
    return ""


def prompt_for_missing_args(
    args: argparse.Namespace, default_prompts: Sequence[str]
) -> argparse.Namespace:
    """Ask for input, output, and prompts when --input was not passed."""
    if args.input:
        return args

    if not sys.stdin.isatty():
        raise SystemExit("error: --input is required when stdin is not a terminal.")

    print("Panorama mask CLI. Press Enter to keep a default.")
    while not args.input:
        args.input = ask("Input panorama file or directory")
        if not args.input:
            print("Input is required.")

    if args.output is None:
        args.output = ask("Output directory", "./output")

    if args.prompt is None:
        default_prompt_text = ", ".join(default_prompts)
        prompt_text = ask("Prompts (comma-separated)", default_prompt_text)
        args.prompt = [prompt_text] if prompt_text else None

    return args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate SAM 3 furniture masks for 360 panoramas."
    )
    parser.add_argument("--input", "-i", default=None, help="Panorama file or directory.")
    parser.add_argument("--output", "-o", default=None, help="Output root directory.")
    parser.add_argument(
        "--config",
        "-c",
        default=None,
        help="YAML config path. Defaults to configs/pano_masks.yaml.",
    )
    parser.add_argument("--recursive", action="store_true", default=None)
    parser.add_argument("--overwrite", action="store_true", default=None)
    parser.add_argument("--hf-key", default=None, help="Hugging Face token.")
    parser.add_argument("--version", choices=["sam3", "sam3.1"], default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help="Autocast dtype. float32 disables autocast.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mask-dilate", type=int, default=None)
    parser.add_argument("--pad-ratio", type=float, default=None)
    parser.add_argument(
        "--prompt",
        "-p",
        action="append",
        default=None,
        help="Text prompt. Repeat or pass comma-separated values. Overrides YAML prompts.",
    )
    parser.add_argument(
        "--skip-prompt",
        action="append",
        default=None,
        help="Save this prompt mask but exclude it from final_mask.png.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    yaml_config = load_config(config_path=args.config)
    args = prompt_for_missing_args(args, yaml_config.prompts)

    overrides = {
        "input": args.input,
        "output": args.output,
        "recursive": True if args.recursive else None,
        "overwrite": True if args.overwrite else None,
        "hf_key": args.hf_key,
        "version": args.version,
        "device": args.device,
        "dtype": args.dtype,
        "threshold": args.threshold,
        "mask_dilate": args.mask_dilate,
        "pad_ratio": args.pad_ratio,
        "prompts": split_prompt_values(args.prompt),
        "skip_prompts": split_prompt_values(args.skip_prompt),
    }
    config = load_config(config_path=args.config, overrides=overrides)

    jobs = discover_jobs(
        input_path_str=config.input,
        output_root_str=config.output,
        recursive=config.recursive,
    )
    if not jobs:
        print("No panorama jobs found.")
        return

    pending = []
    for job in jobs:
        final_mask_path = job.masks_dir / "final_mask.png"
        if final_mask_path.exists() and not config.overwrite:
            print(f"Skipping existing masks for {job.image_path.name}")
            continue
        pending.append(job)

    if not pending:
        print("All discovered jobs already have masks.")
        return

    model, processor = load_sam_model(config)
    try:
        for index, job in enumerate(pending, start=1):
            print(f"[{index}/{len(pending)}] Generating masks for {job.image_path.name}")
            run_pano_mask_job(processor=processor, job=job, config=config)
            print(f"Saved masks to {job.masks_dir}")
    finally:
        unload_sam_model(model, processor)


if __name__ == "__main__":
    main()
