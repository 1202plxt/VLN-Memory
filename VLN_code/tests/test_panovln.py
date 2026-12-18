import unittest
from types import SimpleNamespace

from src.eval.action_policy import select_uncertainty_horizon
from src.vln_config import configure_vln_model


class PanoTests(unittest.TestCase):
    def test_model(self):
        config = SimpleNamespace()
        configure_vln_model(config)
        self.assertEqual(config.view_mode, "panorama")
        self.assertEqual(config.action_sequence_length, 18)
        with self.assertRaises(ValueError):
            configure_vln_model(SimpleNamespace(view_mode="mono"))

    def test_budget(self):
        self.assertEqual(select_uncertainty_horizon([0.25] * 10, 1.5), 6)
        self.assertEqual(select_uncertainty_horizon([0.25] * 10, 0.5), 4)
        self.assertEqual(select_uncertainty_horizon([0.25] * 10, 3), 8)
