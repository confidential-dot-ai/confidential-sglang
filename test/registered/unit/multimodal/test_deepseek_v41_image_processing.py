"""DSV4.1's PIL image path resizes in Pillow 12.3's pass order under every Pillow
version, so its patches do not change with the installed Pillow."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageOps

from sglang.srt.multimodal.deepseek_v41_image_processing import (
    patchify_image,
    plan_image_grid,
    resize_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ARGS = SimpleNamespace(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
)
BICUBIC = Image.Resampling.BICUBIC
GRAY = (127, 127, 127)


def noise(width: int, height: int) -> Image.Image:
    rng = np.random.default_rng(width * height)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def two_pass(image: Image.Image, height_first: bool) -> Image.Image:
    plan, _, _ = resize_plan(image, ARGS)
    size = (plan["resize_w"], plan["resize_h"])
    first = (image.width, size[1]) if height_first else (size[0], image.height)
    canvas = Image.new("RGB", (plan["width"], plan["height"]), GRAY)
    canvas.paste(
        image.resize(first, BICUBIC).resize(size, BICUBIC), (plan["left"], plan["top"])
    )
    return canvas


def normalized(image: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    return ((x - 0.5) / 0.5).to(torch.bfloat16)


class TestPatchifyImage(CustomTestCase):
    def assert_patches(self, image: Image.Image, expected: Image.Image):
        patches, n_vit_h, n_vit_w, _, _ = patchify_image(image, ARGS)
        p = ARGS.vision_patch_size
        pixels = (
            patches.view(n_vit_h, n_vit_w, 3, p, p)
            .permute(2, 0, 3, 1, 4)
            .reshape(3, n_vit_h * p, n_vit_w * p)
        )
        self.assertTrue(torch.equal(pixels, normalized(expected)))

    def test_resizes_width_first(self):
        # Pillow 13 resizes these height first: the height shrinks more than
        # twice as much as the width.
        for size in [(1000, 4000), (900, 2000)]:
            with self.subTest(image=size):
                image = noise(*size)
                self.assert_patches(image, two_pass(image, height_first=False))

    def test_resizes_height_first_when_over_100_times_taller(self):
        image = noise(30, 40000)
        self.assert_patches(image, two_pass(image, height_first=True))

    def test_pads_like_imageops(self):
        # Every Pillow version resizes these width first.
        for width, height in [(800, 600), (333, 251), (4000, 1000), (37, 53)]:
            with self.subTest(image=(width, height)):
                image = noise(width, height)
                _, _, best_height, best_width = plan_image_grid(width, height, ARGS)
                expected = ImageOps.pad(image, (best_width, best_height), color=GRAY)
                self.assert_patches(image, expected)


if __name__ == "__main__":
    unittest.main()
