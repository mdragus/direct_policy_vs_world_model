# How much does the visual observation cost the policy?

We trained ten controller variants on identical replay within each comparison. On the rotation-only suite, the visual pipeline's mean absolute error in the requested turn was 2.14°. No learned controller solved a rotation even when we supplied the exact landmarks and velocities. In the ordinary suite, there was a measurable benefit to more accurate pose information in some direct policies.

## Reproduce

Start with the existing 5× random pool and three frozen video encoders from the [main experiment](README.md). The following commands create new outputs under `coordinates` and `coordinate_dynamics`. The models train on CUDA by default. Add `--device cpu` to each training command for a CPU run.

```bash
work=runs/autonomous/contact
python -m unittest test_coordinates test_rotation
python state_replay.py "$work"
python coordinate_train.py "$work"
python coordinate_train.py "$work" --dynamics
python analyze_coordinates.py "$work"
```

## Observations and controls

Each current observation contains the pusher center, T pivot, top edge midpoint and bottom tip midpoint. Each target supplies the same three T landmarks. The pusher goal and all future velocities are hidden. Subtract 256 from pixel coordinates and divide by 64. For a T whose top is at (x,y), the stem direction is (−sin θ, cos θ). The pivot and tip lie 45 and 120 pixels down that direction. The ordered landmarks determine the entire rigid pose. Motion runs also supply both linear velocities in pixels/s divided by 320 and the T angular velocity in radians/s divided by 5. No contact solver cache is exposed. The three-frame history is kept in every condition.

The video control derives the T axis from the frozen reconstruction and corrects the area centroid to the same physical pivot. The exact runs read coordinates directly from the simulator without rendering at inference. The visual encoder has an eight-dimensional shape code, while positions come from the 64×64 masks. The error measurements cover this entire pipeline. They do not single out the learned compression stage.

- `relative` reproduces the previous 20-input T-relative direct policy. It converts either set of landmarks to centroid and unit stem direction before computing the original features.
- `full` adds the current eight absolute coordinates, five velocity slots and six absolute target coordinates to the relative features. Velocity slots are zero except for `full_motion`. This directly tests the coordinate proposal without removing the original geometric prior.
- `world` retrains a 12-channel transition predictor on the original video representation or on landmarks with four zero padding channels. All planner runs sample 64 sequences with a five-move horizon and three CEM iterations. Changing the representation also changes the meaning of the distance function. The relative comparison of estimated and exact landmarks keeps the metric fixed.
- `dynamics` compares two 13-channel transition predictors with the same initialization and architecture. Only the motion version supplies and predicts nonzero velocities. The planner scores only the T pose in both cases.

All models use 100,440 archived random actions, no demonstrations and 9,000 AdamW updates of 128 samples per seed. The direct policies share the original video-based window selection and the same action/hold losses. The world models use the same random windows and three-step prediction loss. Their output spaces differ, so loss magnitudes are not comparable. Replaying the archived trajectories to recover missing velocities used an additional 100,440 simulator calls once. Every resulting float32 pose and command matched the archive exactly. There are no new training trajectories. Visual controls reuse encoders pretrained on 15,360 separate transitions per seed.

## Results

Each controller faces 100 ordinary tasks and 95 [rotation tasks](ROTATION.md), with seeds 7, 17 and 27, for 5,850 total evaluations. A solve requires more than 95% overlap at a control boundary within 24 moves. A push from beneath means the dot went around a crossbar end and reached the area under the stem before the first significant T motion, then initiated that motion there.

| Controller | Ordinary solved / 300 | Ordinary final overlap | Rotation pushes from beneath / 285 | Rotation final overlap |
| --- | ---: | ---: | ---: | ---: |
| relative_vision | 84 | 85.38% | 3 | 51.87% |
| relative_exact | 97 | 86.98% | 4 | 52.35% |
| full_vision | 68 | 85.76% | 0 | 41.12% |
| full_exact | 88 | 86.04% | 2 | 42.19% |
| full_motion | 84 | 85.47% | 0 | 41.06% |
| world_latent | 20 | 69.31% | 9 | 58.37% |
| world_vision | 44 | 76.92% | 36 | 58.85% |
| world_exact | 26 | 75.42% | 33 | 60.35% |
| dynamics_exact | 23 | 73.89% | 32 | 57.43% |
| dynamics_motion | 32 | 72.31% | 4 | 56.63% |

The planner baseline is retrained here. The previous rotation test evaluated saved CPU-trained world weights initialized after creating the direct network. Here all transition predictors are initialized independently with the same seed and trained on CUDA. Compare within each group.

On ordinary tasks the full direct policy's success rate rose 6.67 percentage points with exact coordinates (paired task bootstrap 95% interval +2.00 to +11.33). Its average final overlap changed by only +0.29 points (−0.69 to +1.29). For the relative policy, final overlap improved by 1.60 points (+0.75 to +2.52). Its solve-rate difference was +4.33 points (−0.33 to +9.33). These intervals condition on three trained seeds and are exploratory, with no multiple comparison correction.

The rotation set had mean absolute pivot, tip and orientation errors of 0.16 px, 1.97 px and 1.42° across start and target frames. For the requested change in angle, the mean error was 2.14° and the largest was 7.43°. The maximum observed overlap of any rotation rollout was 94.9587%.

Before visual motion filtering, 113,121 of 916,515 eligible 1–12 move hindsight intervals rotated the T at least 15°. None also had an endpoint pivot displacement of 5 pixels or less. This is a training coverage gap for direct imitation. The planner can compose transitions, so missing complete examples alone cannot explain all its failures. Only a subset of the synthetic task distribution has been checked for physical feasibility.
