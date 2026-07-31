import unittest

import numpy as np

from graph.a_star import a_star_on_mask


class AStarTest(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = {
            0: {"cost": 1.0, "forbidden": False},
            1: {"cost": 3.0, "forbidden": False},
            2: {"cost": 5.0, "forbidden": True},
        }

    def test_path_and_cost(self) -> None:
        mask = np.array([[0, 1]], dtype=np.int32)

        path, cost = a_star_on_mask(mask, self.classes, (0, 0), (1, 0))

        self.assertEqual(path, [(0, 0), (1, 0)])
        self.assertAlmostEqual(cost, 2.0)

    def test_unreachable(self) -> None:
        mask = np.array(
            [
                [0, 2, 0],
                [0, 2, 0],
                [0, 2, 0],
            ],
            dtype=np.int32,
        )
        path, cost = a_star_on_mask(mask, self.classes, (0, 0), (2, 0), connectivity=4)
        self.assertIsNone(path)
        self.assertIsNone(cost)

    def test_forbidden_goal_raises(self) -> None:
        mask = np.array([[0, 2]], dtype=np.int32)

        with self.assertRaises(ValueError):
            a_star_on_mask(mask, self.classes, (0, 0), (1, 0))


if __name__ == "__main__":
    unittest.main()
