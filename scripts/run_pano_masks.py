"""Run panorama SAM 3 mask generation.

Usage:
    python scripts/run_pano_masks.py
    python scripts/run_pano_masks.py --input ./panos --output ./output
    python scripts/run_pano_masks.py --input ./room.png --output ./output --prompt floor --prompt walls
    python scripts/run_pano_masks.py --input ./room.png --prompt "floor,walls,ceiling" --dtype float16
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pano_masks.cli import main


if __name__ == "__main__":
    main()
