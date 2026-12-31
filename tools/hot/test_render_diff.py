import struct
import tempfile
import unittest
from pathlib import Path

from render_diff import compare


class PixelTests(unittest.TestCase):
    def test_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, t, out = (Path(tmp) / name for name in ("ref", "test", "out"))
            r.write_bytes(bytes(8))
            t.write_bytes(bytes(8))
            black = compare(r, t, 1, 1, "rgba16f", "rgba16f", 1., out)
            self.assertEqual(black["PSNR"], "Infinity")
            self.assertEqual(out.with_suffix(".ppm").read_bytes(), b"P6\n1 1\n255\n\0\0\0")
            r.write_bytes(bytes([255, 1, 2, 255]))
            t.write_bytes(bytes([2, 1, 255, 255]))
            self.assertEqual(compare(r, t, 1, 1, "rgba8", "bgra8", 1., out)["MAE"], 0)
            t.write_bytes(bytes([2, 1, 0, 255]))
            delta = compare(r, t, 1, 1, "rgba8", "bgra8", 1., out)
            self.assertEqual((delta["MaxDiff"], delta["P99"], delta["MAE"]), (1, 1, .25))
            self.assertAlmostEqual(delta["PSNR"], 6.0206, 4)
            with self.assertRaises(ValueError):
                compare(r, t, 1, 1, "rgba16f", "rgba8", 1., out)
            r.write_bytes(struct.pack("<4e", float("nan"), 0, 0, float("inf")))
            t.write_bytes(struct.pack("<4e", 0, float("-inf"), float("nan"), float("inf")))
            bad = compare(r, t, 1, 1, "rgba16f", "rgba16f", 1., out)
            self.assertEqual([bad[k] for k in ("reference_nan", "reference_inf", "test_nan",
                                               "test_inf", "finite_channels")], [1, 1, 1, 2, 0])
            self.assertIsNone(bad["PSNR"])


if __name__ == "__main__":
    unittest.main()
