import unittest

import numpy as np

from env.steiner_env import SteinerEnv
from rl.ppo import GCNTerminalPolicy, train_simple_ppo
from utils.validation import greedy_a_star_baseline, greedy_policy_episode


class SmokeTrainEvalTest(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = {
            0: {"cost": 1.0, "forbidden": False},
            1: {"cost": 2.0, "forbidden": False},
            2: {"cost": 5.0, "forbidden": True},
        }
        self.mask = np.array(
            [
                [0, 0, 0],
                [0, 2, 0],
                [0, 0, 0],
            ],
            dtype=np.int32,
        )
        self.root = (0, 0)
        self.terminals = [(2, 0), (2, 2)]

    def test_smoke_train(self) -> None:
        env = SteinerEnv(self.mask, self.classes, root=self.root, terminals=self.terminals)
        policy = GCNTerminalPolicy(hidden_dim=8)
        result = train_simple_ppo(
            env,
            policy,
            episodes=2,
            steps_per_update=8,
            batch_size=4,
        )
        self.assertTrue(len(result.episode_returns) > 0)
        self.assertTrue(len(result.policy_losses) > 0)

    def test_smoke_eval_baseline(self) -> None:
        env = SteinerEnv(self.mask, self.classes, root=self.root, terminals=self.terminals)
        policy = GCNTerminalPolicy(hidden_dim=8)
        result = greedy_policy_episode(env, policy)
        self.assertIn("cost", result)

        baseline = greedy_a_star_baseline(
            self.mask,
            self.classes,
            self.root,
            list(self.terminals),
            connectivity=4,
        )
        self.assertTrue(baseline["done"])
        self.assertGreaterEqual(baseline["cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
