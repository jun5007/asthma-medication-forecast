"""Synthetic checks for validation boundaries and aligned metric vectors."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from models.modeling_utils import fold_masks, regression_metrics

class ModelBoundaries(unittest.TestCase):
    def setUp(self):
        self.fold = {"fold":"synthetic","train_end":"2020-12","validation_year":2021}
        self.validation = pd.DataFrame({"target_month":np.repeat(pd.period_range("2021-01",periods=12,freq="M").astype(str),17),
                                        "target_R03AK_t1":1.0})

    def test_empty_training_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"no training"):
            fold_masks(self.validation,self.fold)

    def test_train_valid_disjoint_and_chronological(self):
        df = pd.concat([pd.DataFrame({"target_month":["2020-12"],"target_R03AK_t1":[1.]}),self.validation],ignore_index=True)
        train, valid = fold_masks(df,self.fold)
        self.assertFalse((train & valid).any())
        self.assertEqual(int(valid.sum()),204)

    def test_broadcastable_invalid_shapes_rejected(self):
        for prediction in ([1],[[1],[2]]):
            with self.subTest(prediction=prediction), self.assertRaises(ValueError):
                regression_metrics([1,2],prediction)

    def test_known_metric(self):
        score=regression_metrics([1,2],[2,2])
        self.assertAlmostEqual(score["RMSE"],np.sqrt(0.5))
        self.assertEqual(score["n"],2)
