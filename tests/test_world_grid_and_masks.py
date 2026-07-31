import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from env.steiner_env import SteinerEnv
from utils.data import load_payload_points


class WorldGridAndMasksTest(unittest.TestCase):
    def setUp(self) -> None:
        self.classes = {
            0: {"cost": 1.0, "forbidden": False},
        }

    def test_load_payload_points_world_to_grid(self) -> None:
        payload = {
            "dmap": {"extent": [0.0, 0.0, 10.0, 10.0]},
            "sink": 0,
            "terminal_nodes": [
                [0, {"x": 0.0, "y": 10.0}],
                [1, {"x": 10.0, "y": 0.0}],
            ],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            payload_path = Path(tmp_dir) / "payload.json"
            payload_path.write_text(json.dumps(payload), encoding="utf-8")
            root, terminals = load_payload_points(payload_path, mask_shape=(5, 5))

        self.assertEqual(root, (0, 0))
        self.assertEqual(terminals, [(4, 4)])

    def test_action_masks_match_state(self) -> None:
        mask = np.zeros((2, 2), dtype=np.int32)
        terminals = [(1, 0), (0, 1)]
        env = SteinerEnv(mask, self.classes, root=(0, 0), terminals=terminals)

        graph_obs = env.graph_obs()
        node_coords = graph_obs["node_coords"]
        term_mask = graph_obs["terminal_mask"].tolist()
        start_mask = graph_obs["start_mask"].tolist()

        connected_set = set(env._connected_coords())
        for coord, is_term, is_start in zip(node_coords, term_mask, start_mask):
            expected_term = coord in terminals and coord not in env.state.connected_terminals
            expected_start = coord in connected_set
            self.assertEqual(is_term, expected_term)
            self.assertEqual(is_start, expected_start)

        env.step(0)
        graph_obs = env.graph_obs()
        node_coords = graph_obs["node_coords"]
        term_mask = graph_obs["terminal_mask"].tolist()
        start_mask = graph_obs["start_mask"].tolist()

        connected_set = set(env._connected_coords())
        for coord, is_term, is_start in zip(node_coords, term_mask, start_mask):
            expected_term = coord in terminals and coord not in env.state.connected_terminals
            expected_start = coord in connected_set
            self.assertEqual(is_term, expected_term)
            self.assertEqual(is_start, expected_start)


if __name__ == "__main__":
    unittest.main()
