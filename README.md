# Direct policy vs. world model

How much does a controller depend on human demonstrations? This PushT pilot varies the fraction of human trajectories while holding episode starts, training windows, encoder, and test goals fixed. It compares goal-conditioned behavioral cloning with planning through learned dynamics. Both learn offline. There is no reward-based policy update.

## Reproduce the pilot

Use Python 3.12. A CPU is sufficient for these small models. For a CUDA run, install a compatible PyTorch build before installing the remaining requirements and pass `--device cuda` to both training commands.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python -m unittest -v
python experiment.py --out runs/full --seeds 7 17 27
python experiment.py --out runs/block --seeds 7 17 27 --block-only
python analyze.py runs/full runs/block --controls data
python replay.py runs/full
python replay.py runs/block
```

Each run needs a fresh output directory. Open its `replays.html` in a browser to scrub both controllers through the same task. All frames come from recorded simulator poses. The dashed shapes mark the target.

For a quick pipeline check after preparing data, run

```bash
python experiment.py --out runs/check --steps 5 --pretrain 5 --tests 2 --budget 4 --samples 8
```

Add `--samples 16 64 256` to compare search budgets on the same checkpoints. Choose a corresponding budget with `python replay.py runs/check --samples 8`. The main pilot uses 64 candidates, three CEM iterations, and a five-step planning horizon.

## Data and controls

1. Download the [original PushT human demonstrations](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip) from the [Diffusion Policy project](https://github.com/real-stanford/diffusion_policy). The loader verifies the SHA-256 digest. The split is a fixed permutation of all 206 episodes.
2. For 160 episodes, generate a random partner in [gym-pusht](https://github.com/huggingface/gym-pusht) from the same initial pose, with exactly the same length. The random controller samples a new waypoint every eight steps and moves toward it at a random speed. It has no information about the goal. Both sources provide 20,088 transitions each.
3. Reserve the other 46 episodes. Use the first 40 with an eligible moving window. Reset to the window's start, execute 12 recorded commands and take the resulting frame as the target. Require initial overlap below 55%. The test suite replays the saved commands to confirm each target is reachable. These are short, contact-rich subgoals. They differ from the standard long-horizon PushT task.
4. Separately collect 240 random 64-step videos. Use their frames alone for pretraining, including at 0% human data. Each training seed produces one frozen encoder shared by both methods and all five mixtures.
5. Shuffle the 160 training pairs per seed. Replace a nested 0%, 25%, 50%, 75%, or 100% with the human member. Sample uniformly over episode IDs. Every batch has the exact target proportion. Both methods see the same history anchors. Randomness in the split, pretraining videos and evaluation tasks is held fixed across runs.
6. The full-image condition includes the goal pusher. The block-only condition removes it from policy input and planner scoring. Both still see the current pusher. The goal format is the only intentional change. The block-only control was added after inspecting early full-image results, so this comparison is exploratory.

Human and random data differ in motion, contact, and action distribution as well as intent. The movement diagnostic counts steps where the block translates over one workspace pixel or rotates enough for a point 60 pixels from the origin to move roughly one pixel. It is a motion proxy, not a contact sensor. The random partners start from the human reset distribution. They do not contain the human actions.

## Models and protocol

- **Vision.** Re-render simulator poses into two 64×64 color masks, one for the pusher and one for the T. This removes the fixed background marker and keeps both data sources visually identical. The camera provides object masks, an easier problem than learning segmentation from RGB. The encoder extracts image centroids, then embeds a centered 24×24 silhouette in eight dimensions. Video pretraining predicts the next centroids and silhouette from three frames and reconstructs the current silhouette. The frozen per-frame representation includes the two centroids and the learned shape code. Controllers receive no simulator angle, velocity, contact, or reward signal.
- **Direct policy.** Predict a relative two-dimensional pusher target from three frames and a future image sampled 1–12 steps ahead in the same episode. Minimize mean squared action error. No expert flags are supplied. This is hindsight goal relabeling, including for the random data.
- **World model.** Predict residual changes to the same latent features conditioned on a relative action. Train autoregressively over three recorded actions with a weighted squared prediction loss. At inference the cross-entropy method (CEM) samples continuous action sequences, scores the last predicted state, keeps the top eighth, and refits the sampling distribution. Execute only the first action, observe, and repeat. CEM uses no simulator queries for candidate plans.
- **Budget.** The two heads have 47,234 and 47,244 parameters. Both use 1,800 AdamW updates of 128 anchors per seed and mixture. Training FLOPs, number of supervised future transitions per anchor and inference cost differ. Both command the same relative servo with identical clipping. The world model gets more inference compute and faces compounding prediction error.
- **Outcomes.** Record the highest fraction of goal block area covered in 24 steps, final coverage at step 24, and success at any step above 95% coverage. The pusher is never part of the success metric. Episodes continue for the full horizon after success. `batch_ms` measures batched decision time after image encoding, excluding simulator stepping. The 40 tasks repeat across seeds. The analysis averages seeds per task, then resamples paired tasks for a 95% bootstrap interval conditional on those seeds. It also reports each seed's 100% vs. 0% difference and the difference in those changes between methods.
- **Sanity checks.** The optional controls are a straight-line servo aimed at the goal pusher and a random-direction controller. The straight-line control applies only to full-image goals. It tests whether goal pusher position alone is informative.

## Outputs

| File | Purpose |
| --- | --- |
| `data/summary.json`, `data/pairs.npz` | Data provenance, matched episodes, pretraining videos and test replays |
| `config.json` | Code revision, versions, dataset checksum, split IDs, run flags |
| `episodes.csv`, `summary.csv` | Per-task outcomes and aggregate scores, updated after each evaluation |
| `seed*/video.pt`, `seed*/windows.npy` | Frozen encoder checkpoint and exact training indices |
| `seed*/expert*/` | Selected human IDs, losses, weights, actions, poses and overlap traces |

Checkpoints, data, and generated reports stay outside version control. To run the simulator integration test with a nondefault data directory, set `PUSHT_PAIRS=/path/to/pairs.npz` before invoking unittest.

## Scope

These experiments test short-horizon control with structured visual inputs, a small MSE policy, and one particular latent planner. Low planning scores can reflect errors in either learned dynamics or the search objective. Different results are possible with longer tasks, a multimodal action policy, or a stronger planner. There is no claim about performance on a physical robot.

Further reading includes [Diffusion Policy](https://arxiv.org/abs/2303.04137), [LeWorldModel](https://arxiv.org/abs/2603.19312), and [Planning from Imitation](https://arxiv.org/abs/2612.22322).
