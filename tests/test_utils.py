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


class ComputeAPRangeTest(unittest.TestCase):
    def setUp(self):
        boxes = np.array([[0, 0, 2, 3]])
        class_ids = np.array([1])
        gt_masks = np.ones((2, 3, 1), dtype=bool)
        pred_masks = gt_masks.copy()
        pred_masks[:, -1] = False
        self.args = (boxes, class_ids, gt_masks,
                     boxes, class_ids, np.array([0.9]), pred_masks)

    def compute_ap(self, thresholds):
        return utils.compute_ap_range(
            *self.args, iou_thresholds=thresholds, verbose=0)

    def test_numpy_thresholds_match_list(self):
        thresholds = [0.5, 0.75]
        self.assertEqual(self.compute_ap(np.array(thresholds)),
                         self.compute_ap(thresholds))

    def test_zero_numpy_threshold_is_respected(self):
        self.assertEqual(self.compute_ap(np.array([0.0])), 1.0)

    def test_none_uses_default_thresholds(self):
        thresholds = [value / 100 for value in range(50, 100, 5)]
        self.assertEqual(self.compute_ap(None), self.compute_ap(thresholds))
