import unittest

import numpy as np
import torch
from gymnasium import spaces
from stable_worldmodel import PlanConfig

from long_eval.hierarchical import HierarchicalPolicy, LatentStartSolver
from leap.models import ActionProposal


class FakeLeWM(torch.nn.Module):
    def __init__(self, dim=4):
        super().__init__()
        self.dim = dim
        self.frozen = torch.nn.Parameter(torch.zeros(1))

    def encode(self, info):
        return {"emb": torch.zeros(info["pixels"].shape[0], 1, self.dim)}

    def rollout(self, info, action_sequence):
        b, s, t, _ = action_sequence.shape
        z = torch.zeros(b, s, t + 1, self.dim)
        z[..., 1:, :] = action_sequence[..., : self.dim]
        return {"predicted_emb": z}


class EncoderModel(torch.nn.Module):
    def __init__(self, latent):
        super().__init__()
        self.latent = torch.as_tensor(latent, dtype=torch.float32)
        self.frozen = torch.nn.Parameter(torch.zeros(1))

    def encode(self, info):
        b = info["pixels"].shape[0]
        return {"emb": self.latent[None, None, :].expand(b, 1, -1)}


class FakeEnv:
    def __init__(self, n=1):
        self.num_envs = n


class SolverTests(unittest.TestCase):
    def test_solve_latents_shape_and_bounds(self):
        model = FakeLeWM(dim=4)
        proposal = ActionProposal(
            input_dim=8, hidden=16, action_dim=2,
            action_block=5, horizon=5, context_dim=0,
        )
        solver = LatentStartSolver(
            model=model,
            proposal=proposal,
            action_mean=np.zeros(2, dtype=np.float32),
            action_std=np.ones(2, dtype=np.float32),
            candidates=1,
            device="cpu",
            batch_size=2,
            seed=42,
        )
        solver.configure(
            action_space=spaces.Box(-1.0, 1.0, (2, 2), dtype=np.float32),
            n_envs=2,
            config=PlanConfig(horizon=5, receding_horizon=5, action_block=5),
        )
        out = solver.solve_latents(
            torch.zeros(2, 4), torch.ones(2, 4)
        )
        actions = out["actions"]
        self.assertEqual(actions.shape, (2, 5, 10))
        self.assertTrue(torch.isfinite(actions).all())
        self.assertLessEqual(float(actions.abs().max()), 1.0 + 1e-6)


class PolicyTests(unittest.TestCase):
    def make_policy(self, subgoals, threshold=8.0):
        model = EncoderModel([0.0, 0.0])
        plans = np.zeros((1, 4, 25, 2), dtype=np.float32)
        policy = HierarchicalPolicy(
            model=model,
            plans=plans,
            subgoals=np.asarray(subgoals, dtype=np.float32)[None],
            goal=np.asarray([[0.0, 0.0]], dtype=np.float32),
            threshold=threshold,
            device="cpu",
        )
        policy.set_env(FakeEnv(1))
        return policy

    def info(self):
        return {"pixels": np.zeros((1, 1, 4, 4, 3), dtype=np.float32)}

    def test_threshold_advances_without_consuming_action(self):
        policy = self.make_policy([[7.0, 0.0], [7.0, 0.0], [7.0, 0.0]])
        policy.get_action(self.info())
        self.assertEqual(int(policy.stage[0]), 3)
        self.assertTrue(policy.reached[0].all())
        self.assertEqual(int(policy.steps[0].sum()), 1)
        self.assertEqual(int(policy.steps[0, 0]), 0)

    def test_miss_after_25_advances_to_next_segment(self):
        policy = self.make_policy([[100.0, 0.0], [100.0, 0.0], [100.0, 0.0]])
        for _ in range(25):
            policy.get_action(self.info())
        self.assertEqual(int(policy.stage[0]), 0)
        policy.get_action(self.info())
        self.assertEqual(int(policy.stage[0]), 1)
        self.assertTrue(policy.miss[0, 0])
        self.assertEqual(int(policy.steps[0, 0]), 25)

    def test_four_segments_finish_after_100_actions(self):
        policy = self.make_policy([[100.0, 0.0], [100.0, 0.0], [100.0, 0.0]])
        for _ in range(100):
            policy.get_action(self.info())
        self.assertEqual(int(policy.total_steps[0]), 100)
        self.assertEqual(policy.steps[0].tolist(), [25, 25, 25, 25])
        policy.get_action(self.info())
        self.assertTrue(policy.finished[0])
        self.assertTrue(policy.miss[0].all())


if __name__ == "__main__":
    unittest.main()
