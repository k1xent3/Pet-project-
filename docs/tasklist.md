# Tasklist

1) Ensure episodes finish
- Set `steps_per_update >= 4 * len(terminals)` (start with 100 for 25 terminals).
- Verify `rollout_truncated` drops to near zero in `diagnostics.json`.

2) Add curriculum based on quality (not episode count)
- Add config option `train.max_terminals` and sample a subset of terminals per episode when it is set.
- Make sampling deterministic via seed so runs are comparable; log chosen terminal ids/coords in diagnostics.
- Train on 3-5 terminals and run eval; only move to 10 terminals if `done_rate == 1.0` and `mean_cost <= baseline`.
- Continue training from the previous checkpoint when increasing `max_terminals` (do not reset weights).

3) Add imitation learning warm-start (lightweight)
- Add config: `train.pretrain_episodes` (e.g., 20), `train.pretrain_epochs` (e.g., 1), `train.pretrain_lr` (e.g., 1e-3).
- Build a small dataset from greedy A* trajectories: for each step store `(graph_obs, target_terminal_idx)`.
- Pretrain only `terminal_head` with cross-entropy; keep `value_head` frozen.
- Run pretrain before PPO; skip if `pretrain_*` not set.
- Log pretrain loss and number of samples in `metrics.json`.

4) Enrich observations with distance features
- Precompute `dist_to_root` and `min_dist_to_terminals` on the walkable grid (A* cache or BFS).
- Add normalized distance features (`dist_to_root_norm`, `min_dist_to_terminals_norm`) to `graph_obs` node features.
- Increase GCN input dim from 7 to 9 in `GCNTerminalPolicy`.
- Re-train from scratch after this change (old checkpoints incompatible).

5) Reward shaping for completion and efficiency
- Add `completion_bonus` to reward: +1.0 when all terminals are connected.
- Add `step_penalty` to reward: -0.01 per action to discourage extra steps.
- Keep values small relative to cost deltas to avoid dominating path cost.
- Log shaped reward components in diagnostics to verify behavior.

6) Validate against baseline each run
- Run `scripts/eval.py` and check `passes_baseline`.
- Only increase episodes after metrics improve and baseline is close.
