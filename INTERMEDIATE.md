# Scoring intermediate moves in the double-ReLU planner

This experiment tests whether a good short plan gets overlooked when a planner scores only the state after 15 predicted moves. A second variant asks whether suppressing rewards on previously visited poses helps the controller escape loops. Both use the same frozen dynamics checkpoints as the [horizon comparison](HORIZONS.md). Neither changes the [direct policy](GATE_CONTROL.md).

## Scoring rules

- **terminal** uses the original cost at move 15.
- **best** uses the lowest predicted landmark cost at any move from 1 through 15. A plan that aligns the T at move 5 and overshoots by move 15 still gets credit for move 5.
- **revisit** adds 1,000 to the cost of each repeated pose before taking the minimum. This subtracts 1,000 from that move's score. A later new pose can still earn full credit. This is a local penalty, so it cannot guarantee a loop-free trajectory.

A pose counts as repeated if the dot is within 5 pixels, the pivot within 3 pixels and the angle within 3 degrees of the **same** earlier pose. The reference set includes every real control boundary through the current one plus the candidate's own earlier predicted poses. Position comparisons ignore velocity. A dot moving around a stationary T is free to explore new positions. The tolerance can also flag very small movements and holding still. We report repeats on all moves and separately on moves before the first solve.

Every planner optimizes 64 sequences for three rounds, executes the first action, and replans. The objective is the squared normalized pivot error plus half the squared top and tip errors. Evaluation uses true polygon overlap greater than 95% at control boundaries. Trajectories continue after success, so we can measure how often the T slips away. The 24-move measurement is a prefix of each 120-move episode.

## Run and audit

Start with the checkpoint, test and trajectory files from the [horizon experiment](HORIZONS.md). The first command checks the scoring and control code. The second runs both variants with seeds 7, 17 and 27 on CUDA. Pass `--eager` to skip CUDA graph capture.

```bash
work=runs/autonomous/contact
python -m unittest test_intermediate_control test_horizon_control test_gate_control
python intermediate_control.py "$work"
python analyze_intermediate.py "$work"
cat "$work/intermediate_control/summary.csv"
```

The audit checks the test and checkpoint digests, start and goal poses, command bounds and saved metrics. It recomputes overlap and revisits from physical traces for both new variants and the two archived controls. The `intermediate_control` directory holds trials.csv, summary.csv and comparisons.csv. Each solve count represents 100 ordinary tasks or 95 rotation tasks run with three training seeds.

In comparisons.csv, `h5_only` counts trials where the original five-move planner reached the target and the original 15-move planner missed it. At 120 moves this was 60 ordinary trials. The `recovered` column counts how many of those the named variant solved. Improved and worse count differences against the reference on all paired trials. The 95% intervals use 10,000 paired task resamples, with training seeds fixed. Score differences are in percentage points.
