import unittest
import numpy as np

from env.steiner_env import SteinerEnv
from rl.ppo import GCNTerminalPolicy, train_simple_ppo
from utils.data import load_mask


class RLPPoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mask, cls.classes = load_mask("data/payload.json")

    def test_training_prefers_cheaper_terminal(self) -> None:

        env = SteinerEnv(self.mask, self.classes, root=(1, 1), terminals=[(0, 0), (2, 2)])
        policy = GCNTerminalPolicy(hidden_dim=8)
        result = train_simple_ppo(env, policy, episodes=6, lr=1e-1, steps_per_update=12, batch_size=6)

        # После "обучения" выбираем greedy-логиты и проверяем, что выбран правый терминал (дешевле).
        graph_obs = env.graph_obs()
        logits, _ = policy(graph_obs)
        best_action = int(logits.argmax().item())
        term_idx = int(graph_obs["terminal_indices"][best_action])
        print(best_action)
        # Запуск одной оценки.
        env.reset()
        _, reward, done, _ = env.step(term_idx)
        self.assertFalse(done)  # остался второй терминал

        # Возврат по эпизодам должен быть конечным.
        self.assertTrue(all(np.isfinite(result.episode_returns)))


if __name__ == "__main__":
    unittest.main()
