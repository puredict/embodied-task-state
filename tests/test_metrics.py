import unittest

from cope_exp2.learning import window_iou
from cope_exp2.metrics import normalized_auc


class MetricTests(unittest.TestCase):
    def test_window_iou(self):
        self.assertEqual(window_iou((2, 4), (2, 4)), 1.0)
        self.assertAlmostEqual(window_iou((0, 2), (2, 4)), 1 / 5)
        self.assertEqual(window_iou(None, (2, 4)), 0.0)

    def test_auc_respects_irregular_checkpoints(self):
        rates = {0: 0.5, 1: 0.5, 2: 0.5, 4: 0.5, 6: 0.5}
        self.assertEqual(normalized_auc(rates), 0.5)


if __name__ == "__main__":
    unittest.main()
