# Can the ReLU models control the T?

The deeper [interaction model](CONTACT.md) with a five-move planner solved 126 of 300 ordinary trials. A direct policy trained from scratch with the deeper ReLU architecture solved 99. At the last move, 124 and 39 trials respectively were still above the 95% overlap threshold. None of the eight controllers solved a rotation-only trial.

## What changed?

All runs used the same 3,766 random training episodes, or 90,384 actions. The 419 episodes held out to measure the contact models' prediction accuracy stayed out of policy training too. This comparison uses no human demonstrations, searched examples or video encoder. It uses the exact simulator pose, the current blue-dot velocity and a target T pose. The goal never specifies where to put the blue dot.

We measured three ways of using one or two ReLU layers.

- **Direct from scratch** learns a map from the goal and recent states to one action. It multiplies a ReLU gate by a learned linear value, with 96 channels and a two-component output. These are new policies with their own parameters. The extra ReLU layer increases the trainable parameter count from 4,608 to 13,920.
- **Direct with frozen features** takes the 96 contact activations of the saved dynamics checkpoint at the current relative dot position and velocity. It passes them to a new policy head with the same relative inputs as above. The checkpoint gets no candidate action. There is no rollout or search. The plain control has the same head, zeroing these 96 features.
- **Planner** uses the full frozen checkpoint to simulate 64 candidate sequences of five actions for three rounds of cross-entropy optimization, then executes the first action and replans. This costs 960 predicted transitions per decision. It minimizes the final squared position error for the pivot plus half the errors for the top and tip landmarks. The geometry comparison uses the same planner with a known T outline and five learned response parameters.

Each direct head trained for 3,000 AdamW updates of 256 examples, sharing the exact same randomly sampled batches within each seed. The labels come from 307,209 hindsight windows of 1–12 actions with appreciable T motion. We use the existing motion filter on normalized exact centroids and stem axes. Each label has a companion zero-action example for a goal equal to the current pose. The dynamics models had their own 3,000 updates with 256 transitions each. Feature transfer thus adds head training to the pretraining cost. Compute differs across methods.

This differs from the older 97/300 coordinate result in data split, velocity inputs, motion filter, head and training schedule. The older direct policy used 100,440 actions, 9,000 updates of 128, and a video-based motion filter. Compare controllers within this experiment.

## Results

Seeds 7, 17 and 27 each face the same 100 ordinary tasks and 95 rotation-only probes, for 4,680 closed-loop evaluations. A solve requires strictly more than 95% true polygon overlap at any control boundary up to move 24. A final solve measures the same criterion at move 24. We continue after a solve. The last column counts routes going under the stem before appreciable T movement in the rotation probe.

| Controller | Ordinary solves by seed | Solved / 300 | Final / 300 | Mean best overlap | Mean final overlap | Under / 285 |
|---|---|---:|---:|---:|---:|---:|
| Plain direct head | 14 / 17 / 14 | 45 | 32 | 82.98% | 81.59% | 4 |
| Direct, one ReLU | 18 / 20 / 21 | 59 | 32 | 81.41% | 79.17% | 5 |
| Direct, two ReLUs | 39 / 33 / 27 | 99 | 39 | 88.29% | 78.49% | 13 |
| Frozen features, one ReLU | 28 / 19 / 18 | 65 | 31 | 84.94% | 82.98% | 18 |
| Frozen features, two ReLUs | 19 / 11 / 20 | 50 | 29 | 85.04% | 82.65% | 34 |
| Planner, one ReLU | 17 / 14 / 18 | 49 | 38 | 81.81% | 80.90% | 3 |
| Planner, two ReLUs | 43 / 42 / 41 | 126 | 124 | 85.93% | 85.73% | 0 |
| Planner, known outline | 67 / 50 / 57 | 174 | 173 | 89.32% | 89.27% | 0 |

The two-ReLU planner gained 9.0 percentage points over the corresponding direct actor on ordinary solves. A paired 95% bootstrap interval over tasks was +1.0 to +17.3 points. The one-ReLU difference was −3.3 points (−9.7 to +2.7). The deeper direct actor had a higher mean peak overlap even though it crossed 95% less often. Of its 99 solves, 60 ended below threshold, averaging 91.84% final overlap on those 60. Two of the deeper planner's 126 solves slipped below threshold. These intervals hold the three training seeds fixed and are exploratory.

On rotations, the deeper planner and geometry planner never traveled under the stem before moving the T. In the successful synthetic turns from the [rotation training experiment](TURNS.md), the first push could come well beyond the five-move planning horizon. The current experiment does not isolate whether horizon, candidate generation or the objective explains this failure.

## Reproduce

Start with the archived random pool, test200.npz, and replayed velocities from the [coordinate experiment](COORDINATES.md). The first loop is only needed if the contact checkpoints have not yet been trained.

```bash
work=runs/autonomous/contact
for seed in 7 17 27; do
  python compare_gates.py "$work" --seed "$seed"
done
python -m unittest test_gate_control
python gate_control.py "$work"
python audit_gate_control.py "$work"
```

The audit verifies the dataset and checkpoint digests, starting states, target poses and command limits. It recomputes success and overlap from the physical traces. The gate_control folder contains summary.csv, trials.csv and comparisons.csv. Within each suite, comparisons are paired by task, averaged across seeds and resampled over tasks 10,000 times. Values in comparisons.csv are percentage points.
