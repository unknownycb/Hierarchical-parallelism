import unittest

import numpy as np

from long_eval.hierarchical import perturb_subgoals


class PerturbTests(unittest.TestCase):
    def test_zero_radius_is_identity(self):
        x = np.random.default_rng(0).normal(size=(4, 3, 8)).astype(np.float32)
        y = perturb_subgoals(x, 0.0, seed=2026)
        self.assertTrue(np.array_equal(x, y))

    def test_radius_is_exact_l2_and_direction_reused(self):
        x = np.zeros((2, 3, 8), dtype=np.float32)
        y2 = perturb_subgoals(x, 2.0, seed=2026)
        y4 = perturb_subgoals(x, 4.0, seed=2026)
        d2 = np.linalg.norm(y2, axis=-1)
        d4 = np.linalg.norm(y4, axis=-1)
        self.assertTrue(np.allclose(d2, 2.0, atol=1e-5))
        self.assertTrue(np.allclose(d4, 4.0, atol=1e-5))
        # Same deterministic directions at different radii.
        self.assertTrue(np.allclose(y4, 2.0 * y2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
