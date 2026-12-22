# PushT rotations with the pusher above the crossbar

Can a policy walk around the T before trying to turn it? Every T starts upright with its physical rotation center at (256, 256). Each goal rotates about that point and has zero translation of the pivot. The target image hides the pusher. The initial pusher is above the crossbar, with a gap of 6, 30 or 60 px on the centerline. Two additional starts offset the pusher 36 px left or right of center at a 30 px gap. The signed angles are ±5°, ±10°, ±15°, ±30°, ±45°, ±60°, ±90°, ±120°, ±150° and 180°. Positive is clockwise on screen.

That gives 95 distinct tasks. Each controller gets 24 commands at 10 Hz in the standard simulator. The three trained seeds (7, 17, 27) face the same tasks. There are 285 trials per configuration, across 47 configurations including execution schedules. All use saved controllers from the 100,440-step experiments. Some configurations share weights. The task grid is synthetic, and these goals were chosen independently of policy performance. The geometry allows alternate approaches. A detour is measured separately from solving the task.

## What happened

| Configuration | Reached the lower half | Reached beneath the tip | Pushed from beneath the tip |
| --- | ---: | ---: | ---: |
| Wider T-relative RL hybrid with both auxiliary rewards | 66 | 34 | 13 |
| World model with a five-move planner | 54 | 25 | 14 |
| Original hybrid without the hold loss | 40 | 25 | 11 |
| T-relative RL hybrid with both auxiliary rewards | 57 | 25 | 7 |
| T-relative one-action MLP | 55 | 14 | 3 |
| Autoregressive policy with mixed labels, replanning each move | 35 | 14 | 4 |
| Ten-action parallel attention, replanning each move | 2 | 2 | 0 |

The world model made the most first pushes from beneath the tip, narrowly ahead of wider RL. Of its 14 such pushes, 12 came from seed 17. With only centered starts, the planner had 8 and wider RL had 5 in 171 trials each. No learned policy exceeded 95% coverage at a command boundary. The highest observed coverage was 94.76% on a 5° task, which already started at 90.14% overlap.

Task 25 is a useful feasibility check. A manually chosen route refined with simulator search ended at 98.32% overlap after the same 24 moves. It used 864 candidate simulations and privileged state. Its first push was under the crossbar after traversing the far side, so it is a detour without a first push directly beneath the stem. It is excluded from policy scores. Reachability within the move budget has not been established for the entire grid.

## Metric definitions

Pusher position is measured relative to the initial pivot, in fixed screen coordinates. The simulator supplies ten measurements per action. First push means the first tick with more than 2 px of pivot displacement or more than 2° of rotation. Small contacts below this threshold can occur earlier. All route gates must be reached before this tick. If the block never moves significantly, the full path is eligible.

- `side` requires the pusher center to clear a crossbar end horizontally (absolute x offset at least 72 px, allowing 3 px tolerance for a 60 px half-bar and a 15 px pusher) and subsequently reach the lower edge of the bar.
- `round` requires clearing the same horizontal gate and reaching the lower half, y at least 0. `push` additionally requires the first significant push while in that lower half.
- `under` requires clearing the gate and reaching y at least 75 px and absolute x at most 30 px. The pusher can still be some distance from the tip. `push_under` requires the first significant push to occur in this same region. This is the strictest push count.
- `ever` and `end` use strictly greater than 95% overlap, sampled at control boundaries. The videos display instantaneous values at the simulator frequency.

## Reproduce

Run the 5× random-pool controllers described in the [README](README.md) and [sequence experiments](CHUNKS.md). Then use the commands below. They reuse the saved checkpoints. The planner uses CUDA by default. CPU physics and the other small controllers run on one thread.

```bash
work=runs/autonomous/contact
python -m unittest test_rotation
python rotation.py "$work"
python rotation_reference.py "$work" --task 25
python rotation_movies.py "$work/rotation"
```

To render on another computer, pass the exported `replays.json` to `rotation_movies.py`. Rendering needs Pillow, ffmpeg with libx264, and Avenir Next and Menlo or DejaVu fonts. The five examples were selected to illustrate different routes, including failures. The reference needs the same simulator version and random seed to reproduce its search. Captions check recorded scores before rendering.
