"""Tests for panorama roll/pad restore and Defurnisher-style mask saves."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pano_masks.cli import build_arg_parser, split_prompt_values
from pano_masks.config import PanoMaskConfig
from pano_masks.geometry import (
    compute_pad_width,
    prepare_pano_for_sam,
    restore_mask_to_original,
    roll_equirectangular,
    unroll_equirectangular,
    wrap_pad_equirectangular,
    wrap_union_unpad_mask,
)
from pano_masks.paths import JobPaths
from pano_masks.sam_runner import (
    extract_binary_mask_from_state,
    run_pano_mask_job,
    sanitize_prompt_filename,
)


class MockTensor:
    def __init__(self, arr: np.ndarray):
        self.arr = arr

    def squeeze(self, dim: int):
        return MockTensor(np.squeeze(self.arr, axis=dim))

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def numel(self):
        return self.arr.size


class MockSamProcessor:
    def __init__(self, prompt_mask_map=None):
        self.prompt_mask_map = prompt_mask_map or {}
        self.device = "cpu"
        self.confidence_threshold = 0.4
        self.image_size = None

    def set_image(self, image_pil):
        self.image_size = image_pil.size
        return {"image_size": image_pil.size, "backbone_out": {}}

    def set_confidence_threshold(self, threshold: float, state=None):
        self.confidence_threshold = threshold
        return state

    def set_text_prompt(self, prompt: str, state: dict):
        width, height = self.image_size
        if prompt in self.prompt_mask_map:
            mask_arr = self.prompt_mask_map[prompt]
        else:
            mask_arr = np.zeros((height, width), dtype=np.float32)
        state["masks"] = MockTensor(mask_arr[np.newaxis, np.newaxis, ...])
        return state

    def reset_all_prompts(self, state: dict):
        state.pop("masks", None)


class TestPanoCli(unittest.TestCase):
    def test_split_prompt_values_handles_repeat_and_commas(self):
        self.assertEqual(
            split_prompt_values(["floor, walls", "ceiling"]),
            ["floor", "walls", "ceiling"],
        )
        self.assertIsNone(split_prompt_values(None))

    def test_cli_accepts_runtime_prompts(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            ["--input", "./panos", "--prompt", "chair", "--prompt", "bed, table"]
        )
        self.assertEqual(args.input, "./panos")
        self.assertEqual(
            split_prompt_values(args.prompt),
            ["chair", "bed", "table"],
        )


class TestPanoGeometry(unittest.TestCase):
    def setUp(self):
        self.height = 32
        self.width = 64
        y, x = np.mgrid[0 : self.height, 0 : self.width]
        self.test_image = np.stack(
            [
                (x % 256).astype(np.uint8),
                (y % 256).astype(np.uint8),
                ((x + y) % 256).astype(np.uint8),
            ],
            axis=-1,
        )
        self.test_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        self.test_mask[8:20, 4:12] = 255

    def test_roll_unroll_roundtrip(self):
        shift = self.width // 2
        rolled = roll_equirectangular(self.test_image, shift)
        restored = unroll_equirectangular(rolled, shift)
        self.assertTrue(np.array_equal(self.test_image, restored))

    def test_wrap_union_unpad_restores_center_and_seam(self):
        pad_width = compute_pad_width(self.width, pad_ratio=0.20)
        padded = wrap_pad_equirectangular(self.test_mask, pad_width)
        restored = wrap_union_unpad_mask(padded, pad_width, self.width)
        self.assertTrue(np.array_equal(self.test_mask, restored))

        seam_mask = np.zeros((self.height, self.width + 2 * pad_width), dtype=np.uint8)
        seam_mask[10:14, :pad_width] = 255
        restored_seam = wrap_union_unpad_mask(seam_mask, pad_width, self.width)
        self.assertTrue(np.all(restored_seam[10:14, -pad_width:] == 255))

    def test_prepare_and_restore_mask_roundtrip(self):
        prepared, meta = prepare_pano_for_sam(self.test_image, pad_ratio=0.20)
        self.assertEqual(prepared.shape[1], self.width + 2 * meta["pad_width"])
        self.assertEqual(meta["shift_x"], self.width // 2)

        prepared_mask, _ = prepare_pano_for_sam(self.test_mask, pad_ratio=0.20)
        restored = restore_mask_to_original(prepared_mask, meta)
        self.assertTrue(np.array_equal(self.test_mask, restored))
        self.assertEqual(restored.shape, (self.height, self.width))

    def test_sanitize_and_extract_mask(self):
        self.assertEqual(sanitize_prompt_filename("coffee table"), "coffee_table")
        raw = np.zeros((1, 1, 10, 10), dtype=np.float32)
        raw[0, 0, 2:6, 2:6] = 1.0
        mask = extract_binary_mask_from_state({"masks": MockTensor(raw)}, 10, 10)
        self.assertEqual(int(np.count_nonzero(mask)), 16)
        self.assertEqual(mask[2, 2], 255)


class TestPanoMaskSaves(unittest.TestCase):
    def test_saves_per_prompt_and_combined_masks_in_original_coords(self):
        height, width = 32, 64
        pad_ratio = 0.20
        dummy = np.full((height, width, 3), 128, dtype=np.uint8)
        prepared, meta = prepare_pano_for_sam(dummy, pad_ratio=pad_ratio)
        prep_h, prep_w = prepared.shape[:2]

        chair_orig = np.zeros((height, width), dtype=np.uint8)
        chair_orig[6:12, 2:8] = 255
        bed_orig = np.zeros((height, width), dtype=np.uint8)
        bed_orig[18:24, 40:48] = 255
        table_orig = np.zeros((height, width), dtype=np.uint8)
        table_orig[10:16, 50:58] = 255

        def to_prepared(mask):
            prepared_mask, _ = prepare_pano_for_sam(mask, pad_ratio=pad_ratio)
            return (prepared_mask > 0).astype(np.float32)

        processor = MockSamProcessor(
            {
                "chair": to_prepared(chair_orig),
                "bed": to_prepared(bed_orig),
                "coffee table": to_prepared(table_orig),
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            image_path = tmp_path / "room.png"
            Image.fromarray(dummy).save(image_path)
            job = JobPaths(
                image_path=image_path,
                output_dir=tmp_path / "room",
                masks_dir=tmp_path / "room" / "masks",
            )
            job.ensure_directories()

            config = PanoMaskConfig(
                prompts=["chair", "bed", "coffee table"],
                skip_prompts=["bed"],
                mask_dilate=0,
                pad_ratio=pad_ratio,
                dtype="float32",
                device="cpu",
            )
            final_mask = run_pano_mask_job(processor, job, config)

            self.assertTrue((job.masks_dir / "chair.png").exists())
            self.assertTrue((job.masks_dir / "bed.png").exists())
            self.assertTrue((job.masks_dir / "coffee_table.png").exists())
            self.assertTrue((job.masks_dir / "final_mask.png").exists())
            self.assertFalse((job.output_dir / "intermediate_outputs").exists())

            saved_chair = cv2.imread(str(job.masks_dir / "chair.png"), cv2.IMREAD_GRAYSCALE)
            saved_bed = cv2.imread(str(job.masks_dir / "bed.png"), cv2.IMREAD_GRAYSCALE)
            saved_table = cv2.imread(
                str(job.masks_dir / "coffee_table.png"), cv2.IMREAD_GRAYSCALE
            )
            saved_final = cv2.imread(
                str(job.masks_dir / "final_mask.png"), cv2.IMREAD_GRAYSCALE
            )

            self.assertEqual(saved_chair.shape, (height, width))
            self.assertEqual(saved_final.shape, (height, width))
            self.assertEqual(saved_chair[8, 4], 255)
            self.assertEqual(saved_bed[20, 44], 255)
            self.assertEqual(saved_table[12, 54], 255)
            self.assertEqual(final_mask[8, 4], 255)
            self.assertEqual(saved_final[12, 54], 255)
            self.assertEqual(saved_final[20, 44], 0)
            self.assertEqual(prep_w, width + 2 * meta["pad_width"])
            self.assertEqual(prep_h, height)


if __name__ == "__main__":
    unittest.main()
