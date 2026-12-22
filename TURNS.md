# What changes when the direct policy sees turns in place?

The exact T-relative policy learned to go under the T more often. At a 12.5% mix it did so 92 times, up from 22. It reached the target in three trials and still met the threshold on the last move in one. Ordinary successes dropped from 97 to 61. I would keep the original checkpoint as the general baseline.

## Data and training

We reused the [coordinate experiment](COORDINATES.md) and its original pool of 100,440 random actions. The additions are simulator-generated demonstrations. A hand-designed path goes around the tip, pushes up on the underside of the crossbar and travels over the top for a correcting push. Cross-entropy search adjusts its waypoints. The procedure uses the simulator's geometry and privileged access to replay. It uses no recorded human actions.

The training pivot is (232, 249). We excluded the five test offsets and all requested test angles. For each training angle we searched from a nominal offset (3, 35), mirrored the route, then simulated 40 new approaches in each direction with different offsets, gaps and waypoint perturbations. The two directions share a path template. From 720 replay attempts, 240 finished above 95% overlap. These represent only three viable turn magnitudes, 7°, 12° and 19°. All examples for 25°, 33°, 39°, 49°, 56° and 67° missed the retention threshold. This says nothing definitive about feasibility at those angles.

Each of the 24 actions gets the requested goal as its conditioning input. The original random data still uses its existing 1–12 step hindsight windows. These changes jointly introduce goal-directed synthetic labels and longer examples. Search cost 8,592 × 24 actions and replay cost 720 × 24, totaling **223,488 additional simulator actions** once for the shared pool. All variants train from scratch for 9,000 updates of 128 examples with the same seed-specific initialization, loss, optimizer and ordinary sample IDs in all unmodified slots. Only the number of optimizer updates and the batch size are matched across mixes. The augmented runs have more simulator data.

## Scores

Each model faces the same 95 rotation and 100 ordinary tasks for each of three seeds (7, 17 and 27). A solve means more than 95% overlap at a control boundary within 24 actions. The under column counts approaches passing below the stem before significant block motion. The T can be pushed from a different place later.

| Rotation samples per 128 | Under / 285 | Rotation solved / 285 | Still solved at 24 / 285 | Ordinary solved / 300 | Ordinary final overlap |
|---:|---:|---:|---:|---:|---:|
| 0 | 22 | 0 | 0 | 97 | 86.98% |
| 4 | 70 | 0 | 0 | 90 | 82.56% |
| 16 | 92 | 3 | 1 | 61 | 77.57% |
| 32 | 118 | 1 | 0 | 61 | 75.50% |
| 64 | 137 | 5 | 4 | 41 | 65.90% |

All rotation solves were at 5°, 10° or 15° in magnitude. The three solves at 16 slots came from seed 7. The video shows two selected cases from that seed, a 10° turn completed on the final move and a 15° turn that overshot after move 22. All 585 original-policy scores and flags matched the earlier run exactly.

## Reproduce

Start from the random pool, video weights, test data and baseline trials in the coordinate experiment. The training directory is rot_train. The optional last command requires Pillow, ffmpeg and the fonts used by movies.py.

```bash
work=runs/autonomous/contact
python -m unittest test_turns test_coordinates test_rotation
python turn_data.py "$work"
python train_turns.py "$work"
python analyze_turns.py "$work"
python turn_movies.py "$work/rot_train"
```

The result archive includes the per-seed metadata, per-trial CSVs, the generator log and the two selected pairs of recorded 100 Hz traces. The two NPY files have shape (241, 2, 5), with task 78 followed by task 62.
