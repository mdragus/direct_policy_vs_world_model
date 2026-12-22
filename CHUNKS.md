# Ten-action policies and offline autoregressive training

After creating the 5× replay pool, the 200-task suite and the three frozen encoders described in the [README](README.md), run the following commands. The default training device is CUDA. Use `--device cpu` on the three training commands for a CPU run.

```bash
work=runs/autonomous/contact
python chunks.py "$work"
python autoregressive.py "$work"
python distill_chunks.py "$work"
python analyze_chunks.py "$work"
```

The optimizer never runs the physics simulator. Each seed reuses 100,440 random interactions, a video encoder pretrained on 15,360 separate interactions and the same 9,000 batches of 128 hindsight windows. The visual input is a sequence of three observations and a goal with its pusher hidden. The target is a later T configuration from the same episode. Windows can span 1–12 moves. The loss averages over valid moves before the target, up to ten, and adds the same 0.75-weighted zero-command loss for a goal equal to the current T. No human demonstrations are used.

Four tokens describe the current scene, two consecutive motion estimates and the target error in the initial T frame. Each action query gets the shared visual context, cross-attends to the tokens and then attends to other queries. A shared two-number head predicts a relative pusher command per slot. Commands rotate back into screen coordinates using the estimated T axes at planning time. At execution, clamp each component to ±2, scale by 48 pixels, add the current pusher position and clip the setpoint to the workspace. Commands are targets for a servo. A contact can prevent the pusher from reaching them.

| Run name | Training data and model |
| --- | --- |
| mlp1, mlp10 | One or ten commands from the same 20 features via a two-hidden-layer MLP |
| attn1, attn10 | One or ten learned queries with unrestricted attention, trained on recorded commands |
| ar10 | Causal attention with the previous action shifted right by one slot, trained on recorded commands |
| attn10m, ar10m | Corresponding model with a 50% chance per sample of reflecting the whole window and goal about the T stem |
| synthetic | Causal student trained on commands proposed by the frozen attn10 teacher for every training window |
| mixed | Causal student with an independent 50% choice between the teacher sequence and recorded sequence per draw |

Teacher forcing trains all action positions in parallel. At inference the causal model uses its own earlier outputs within each plan. The first move only sees the image context and a zero start token. The teacher supplies action labels for cached inputs. No new outcomes are measured in this process. The synthetic and mixed arms reuse the teacher's simulator data and incur its extra training compute. Comparing update timings across scripts also includes the effect of CUDA graph replay, which is enabled for the causal, reflected and distilled runs.

The suffix `_rN` means execute the first N moves and then observe and replan. Replanning discards the rest of the prediction. Every condition evaluates 24 moves, even after success. The results in `chunk_results/` include per-task scores, matched task bootstrap intervals conditional on the three seeds, and the first example from the second suite. The analysis rechecks coverage by polygon intersection and reconstructs the entire first executed prefix from the saved network outputs. The suite named `fresh` is the same second set of 100 tasks used for earlier follow-ups.

### Results on the second set of 100 tasks

The table reports mean final overlap at move 24 over the same 100 starts and three training seeds (7, 17 and 27). Each of the last two columns counts trials strictly above 95% overlap when replanning every move. "Ever" counts trials that cross the threshold at any time. "End" counts trials still above it on the last move.

| Policy | Replan every move | Every 2 | Every 5 | Every 10 | Ever / 300 | End / 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp1 | 85.38% | — | — | — | 84 | 44 |
| mlp10 | 85.39% | 83.08% | 73.10% | 54.59% | 70 | 28 |
| attn1 | 74.55% | — | — | — | 76 | 22 |
| attn10 | 72.92% | 71.92% | 65.93% | 56.14% | 74 | 18 |
| attn10m | 73.61% | 72.32% | 67.36% | 57.25% | 62 | 20 |
| ar10 | 73.11% | 74.85% | 69.87% | 62.43% | 70 | 27 |
| ar10m | 70.48% | 73.49% | 70.44% | 61.37% | 55 | 18 |
| synthetic | 76.13% | 76.51% | 73.62% | 59.24% | 61 | 13 |
| mixed | 77.37% | 75.98% | 72.19% | 60.44% | 76 | 26 |

With per-move feedback the mixed-label student improved mean final overlap by 4.26 percentage points over the recorded-label autoregressive policy. Its 95% paired task bootstrap interval was +1.59 to +6.79 points. The gain over teacher-only labels was 1.24 points with an interval of −0.41 to +2.91. The comparison is exploratory. Intervals condition on these three trained seeds, without correction for the number of comparisons. The attention and MLP runs used different learning rates, so these scores do not isolate attention alone.

Generating about 354,000 ten-action proposals took 0.18–0.50 seconds per seed on a single RTX 4090 once the input features and teacher were ready. This excludes feature extraction, teacher training, data collection, student optimization and simulator evaluation. These proposals share the same starting contexts and goals as the recorded data. They add no independent evidence about physical outcomes.
