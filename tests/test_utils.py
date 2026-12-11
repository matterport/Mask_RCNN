import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

if importlib.util.find_spec("tensorflow") is None:
    with patch.dict(sys.modules, {"tensorflow": types.ModuleType("tensorflow")}):
        from mrcnn import utils
else:
    from mrcnn import utils


class ResizeImagePad64Test(unittest.TestCase):
    def test_pad64_without_min_dim(self):
        image = np.ones((65, 70, 3), dtype=np.uint8)
        resized, window, scale, padding, crop = utils.resize_image(
            image, mode="pad64")
        self.assertEqual(resized.shape, (128, 128, 3))
        self.assertEqual(window, (31, 29, 96, 99))
        self.assertEqual(scale, 1)
        self.assertEqual(padding, [(31, 32), (29, 29), (0, 0)])
        self.assertIsNone(crop)
        np.testing.assert_array_equal(resized[31:96, 29:99], image)
        explicit = utils.resize_image(image, min_dim=64, mode="pad64")
        np.testing.assert_array_equal(resized, explicit[0])
        self.assertEqual((window, scale, padding, crop), explicit[1:])

    def test_pad64_rejects_invalid_min_dim(self):
        image = np.ones((65, 70, 3), dtype=np.uint8)
        with self.assertRaisesRegex(AssertionError, "must be a multiple of 64"):
            utils.resize_image(image, min_dim=65, mode="pad64")
