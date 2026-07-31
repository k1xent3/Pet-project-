import unittest

import numpy as np

from graph.mask_to_graph import mask_to_graph


class MaskToGraphTest(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = {
            0: {"cost": 1.0, "forbidden": False},
            1: {"cost": 2.0, "forbidden": False},
            2: {"cost": 5.0, "forbidden": True},
        }

    def test_edge_costs_use_class_costs(self) -> None:
        mask = np.array([[0, 1]], dtype=np.int32)

        graph = mask_to_graph(mask, self.classes, connectivity=4)

        self.assertEqual(graph.node_count, 2)
        self.assertListEqual(graph.edge_costs.tolist(), [1.5])

    def test_forbidden_cells_excluded_and_flags(self) -> None:
        mask = np.array([[0, 2], [1, 0]], dtype=np.int32)

        graph = mask_to_graph(mask, self.classes, connectivity=4, root=(0, 0), terminals=[(1, 1)])

        self.assertEqual(graph.index_grid[0, 1], -1)
        root_idx = graph.index_grid[0, 0]
        term_idx = graph.index_grid[1, 1]
        self.assertTrue(graph.nodes[root_idx]["is_root"])
        self.assertTrue(graph.nodes[term_idx]["is_terminal"])

    def test_terminal_on_forbidden_raises(self) -> None:
        mask = np.array([[0, 2]], dtype=np.int32)

        with self.assertRaises(ValueError):
            mask_to_graph(mask, self.classes, connectivity=4, root=(0, 0), terminals=[(1, 0)])


if __name__ == "__main__":
    unittest.main()
