# Does a longer planning horizon help the double-ReLU model?

The 15-move planner solved 147 of 300 ordinary trials in 120 moves. The original 5-move planner solved 144 with the same allowance. Both ended with 141 solves. The extra time helped both controllers. Looking farther ahead improved average overlap but offered little evidence of a higher solve rate.

## Results

Each row covers the same 100 ordinary tasks across three seeds. A solve requires more than 95% actual polygon overlap at a control boundary. Runs continue after success. The final count measures overlap at the indicated move.

| Horizon | Moves allowed | Solved | At last move | Mean peak overlap | Mean final overlap | Solves by seed 7 / 17 / 27 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 24 | 126 | 124 | 85.93% | 85.73% | 43 / 42 / 41 |
| 15 | 24 | 124 | 118 | 90.15% | 89.99% | 29 / 44 / 51 |
| 5 | 120 | 144 | 141 | 87.77% | 87.60% | 47 / 47 / 50 |
| 15 | 120 | 147 | 141 | 92.19% | 92.00% | 35 / 53 / 59 |

At 120 moves the longer horizon gained 63 solves and lost 60 on paired trials. Its solve-rate difference was +1.0 percentage point (paired 95% bootstrap interval −6.3 to +8.7). Mean peak overlap improved by 4.42 points (+2.33 to +6.77). The longer horizon reduced the number of trials that never reached 80% overlap from 48 to 19. It also produced more near misses, with 99 trials peaking between 90% and 95% inclusive, versus 73 for the shorter horizon.

At a fixed 15-move horizon, extending the episode added 23 solves. At a fixed 5-move horizon, it added 18. Most solves arrived early.

| Moves taken | 12 | 24 | 36 | 48 | 60 | 72 | 96 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5-move horizon | 105 | 126 | 132 | 138 | 139 | 140 | 143 | 144 |
| 15-move horizon | 54 | 124 | 137 | 139 | 141 | 144 | 146 | 147 |

## Rotation-only probe

Both horizons scored 0/285 at move 24 and 1/285 by move 120. The paired video shows the two trials in which either controller succeeded. These are exceptional cases.

- Seed 7, task 29. The 15-move planner solved a 60° turn at move 116 and ended at 96.63% overlap. The 5-move planner ended at 78.65%.
- Seed 17, task 18. The 5-move planner solved a 180° turn at move 96 and ended at 95.79% overlap. The 15-move planner left the T in its starting pose.

No run went under the bottom of the stem before the first significant T movement according to the original detour test. The two solves show that the task can be completed by other routes.

## Protocol and checks

Use the same frozen double-ReLU checkpoints as the [controller comparison](GATE_CONTROL.md). No new training. At each move, the cross-entropy method samples 64 sequences over three rounds, optimizing the same terminal landmark cost and executing just the first action. The world model simulates 960 transitions per decision for horizon 5 and 2,880 for horizon 15. A 15-move plan is three times as expensive in model transitions, and uses the same number of candidates to search a higher-dimensional action space. The comparison holds search settings fixed and allows prediction compute to vary.

The independent test sets are ordinary reachable goals and the synthetic rotation poses. Both horizons use the same three checkpoint seeds, simulator starts and goals. Random sampling uses the same seed schedule. The different sequence lengths change the actual sampled actions. The 24-move scores use the first 24 moves of the corresponding 120-move trajectories, with no near-end shortening of the lookahead. We verified all saved commands and simulator poses for the first 24 moves of the 5-move horizon against the previous run, bit for bit. All 1,170 trajectories were checked against the starts and goals. Overlap was recomputed from their physical poses. Bootstrap intervals use 10,000 paired task resamples averaged across the three fixed seeds.

## Reproduce

Start with the existing contact_layer and gate_control outputs. The default evaluation uses CUDA graphs for individual world-model calls. Pass --eager to disable capture. The movie requires the same local fonts, Pillow and ffmpeg as rotation_movies.py.

```bash
work=runs/autonomous/contact
python -m unittest test_gate_control test_horizon_control
python horizon_control.py "$work"
python analyze_horizons.py "$work"
python horizon_movies.py "$work/horizon_control"
```

The results archive contains per-seed metadata, per-trial and aggregate CSVs, per-move curves and the four 100 Hz traces used for the film. Replay arrays store the blue dot coordinates, top midpoint of the T and angle in radians. The audit used the full original precision. Only the video traces were rounded to float32 for transfer.
