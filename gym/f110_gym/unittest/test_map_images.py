import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from f110_gym.envs.laser_models import ScanSimulator2D


class MapImageTest(unittest.TestCase):
    def test_color_modes_match_grayscale(self):
        pixels = np.array([[0, 255, 255], [0, 0, 255]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "track.yaml"
            path.write_text("resolution: 0.5\norigin: [0, 0, 0]\n")
            for mode in ("L", "RGB", "RGBA", "P"):
                with self.subTest(mode=mode):
                    image = Image.fromarray(pixels)
                    image = image.quantize(colors=2) if mode == "P" else image.convert(mode)
                    image.save(path.with_suffix(".png"))
                    scanner = ScanSimulator2D(3, np.pi)
                    scanner.set_map(str(path), ".png")
                    np.testing.assert_array_equal(scanner.map_img, pixels[::-1])
                    self.assertEqual(scanner.dt.shape, pixels.shape)
                    self.assertAlmostEqual(scanner.dt[0, 2], 0.5)
