import unittest

import numpy as np

from env.steiner_env import SteinerEnv


class SteinerEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = {
            0: {"cost": 1.0, "forbidden": False},
            1: {"cost": 2.0, "forbidden": False},
            2: {"cost": 5.0, "forbidden": True},
        }

    def test_step_reward_and_completion(self) -> None:
        mask = np.array([[0, 1]], dtype=np.int32)

        env = SteinerEnv(mask, self.classes, root=(0, 0), terminals=[(1, 0)])
        obs, reward, done, info = env.step(0)

        self.assertTrue(done)
        self.assertLess(reward, 0.0)
        self.assertGreater(obs["cost"], 0.0)
        self.assertEqual(obs["remaining_terminals"], [])
        self.assertEqual(info, {})

    def test_terminal_on_forbidden_raises(self) -> None:
        mask = np.array([[0, 2]], dtype=np.int32)

        with self.assertRaises(ValueError):
            SteinerEnv(mask, self.classes, root=(0, 0), terminals=[(1, 0)])


if __name__ == "__main__":
    unittest.main()
