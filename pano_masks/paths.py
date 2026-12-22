"""Job discovery and output directory layout for panorama mask runs."""

from dataclasses import dataclass
from pathlib import Path
from typing import List

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class JobPaths:
    """Input and output paths for a single panorama."""

    image_path: Path
    output_dir: Path
    masks_dir: Path
    intermediate_dir: Path

    def ensure_directories(self) -> None:
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        self.intermediate_dir.mkdir(parents=True, exist_ok=True)


def discover_jobs(
    input_path_str: str,
    output_root_str: str,
    recursive: bool = False,
) -> List[JobPaths]:
    """Discover panorama jobs from a file or directory input."""
    input_path = Path(input_path_str).resolve()
    output_root = Path(output_root_str).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    jobs: List[JobPaths] = []

    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension '{input_path.suffix}'. "
                f"Supported: {SUPPORTED_EXTENSIONS}"
            )
        job_dir = output_root / input_path.stem
        job = JobPaths(
            image_path=input_path,
            output_dir=job_dir,
            masks_dir=job_dir / "masks",
            intermediate_dir=job_dir / "intermediate_outputs",
        )
        job.ensure_directories()
        jobs.append(job)
        return jobs

    pattern = "**/*" if recursive else "*"
    image_files = [
        path
        for path in input_path.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    input_parent_name = input_path.name

    for img_path in sorted(image_files):
        rel_path = img_path.relative_to(input_path)
        if len(rel_path.parts) > 1:
            job_dir = output_root / input_parent_name / rel_path.parent / img_path.stem
        else:
            job_dir = output_root / input_parent_name / img_path.stem

        job = JobPaths(
            image_path=img_path,
            output_dir=job_dir,
            masks_dir=job_dir / "masks",
            intermediate_dir=job_dir / "intermediate_outputs",
        )
        job.ensure_directories()
        jobs.append(job)

    return jobs
