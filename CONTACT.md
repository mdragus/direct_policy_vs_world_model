# Can a stack of ReLU interactions predict a push?

Given the exact T pose, blue dot position and velocity, and a proposed action, a learned ReLU model predicted the T pivot within 0.28 pixels on average after one action. It used 10 applications of a shared block. On the subset with appreciable T movement, the average error was 0.51 pixels. This is a forward model. A policy or planner still has to choose the action.

## Which transformations can the block express?

Let c be the simulator pivot, θ the T angle, and p any landmark. The three numbers u, v, ω specify a translation along the current T axes and an angle change. Apply them to every landmark using the same rigid transform.

$$
p' = c + R_{\theta} (u,v)^T + R_{\omega} (p-c)
$$

For any two poses of the same T, choose (u,v) by rotating the pivot displacement back into the original T frame and set ω to the wrapped difference between the two angles. This gives the required transform exactly. Using the same rotation and translation for all points keeps the bar and stem rigid. A single multiplier on all coordinates could only scale them about the origin.

This is a statement about the output representation. Finding one set of shared weights that predicts the required transformation from the available observations is a separate problem. A hard contact gate also needs to open whenever the required correction is nonzero.

We checked all 100,440 random transitions with the true pose change supplied. The maximum reconstruction errors were below 6 × 10⁻¹⁴ pixels and 3 × 10⁻¹⁶ radians. This check uses the next pose as an oracle. The prediction experiment below sees only the current state and the action.

We then held the T fixed and checked whether the proposed blue-dot trajectory could trigger a correction. Of the 27,090 transitions with appreciable T movement, 28 had no positive penetration at any of the ten proposed tick endpoints. Testing the start of the command covered 16 of those. The other 12 all had a T vertex at or beyond the inner face of an arena wall. Adding a wall check covered all 27,090 observed movements. This coverage result applies to the recorded data. Contact is permission to move, and the correction may still be zero. The trained results below predate these extra checks.

## The shared step

The simulator updates the blue dot independently of the T. On each axis the known linear servo uses the position b, velocity v and fixed absolute command a. Every 0.01 seconds it computes v′ = 0.8v + a − b and b′ = b + 0.01v′. One command lasts ten ticks. Both learned variants use the equivalent matrix. The same input command is held constant throughout each move.

At each tick the proposed dot position relative to the T pivot and its velocity are expressed along the current T axes and divided by 64 and 320. Call these four numbers z. The interaction is

$$
g = \operatorname{ReLU}(W_g z + b_g), \qquad
\delta = W_o\left[g \odot (W_v z + b_v)\right].
$$

The bias moves the gate threshold. The value branch can have either sign. The output gives a local displacement and rotation after fixed unit conversions. We **add** the correction to the proposed pose so a closed gate is the identity on the T. The blue dot continues along its proposed trajectory. All ten ticks share weights. The second learned model inserts a 96-unit ReLU hidden layer before the gate. Both use 96 interaction channels.

The structured comparison fixes the T's eight boundary segments and the puck's 15 pixel radius. It measures signed distance to the nearest boundary and feeds positive penetration into a piecewise linear response. Its five trainable numbers are two positive slopes, their breakpoint, an inertia scale and tangential gain. Force normal and torque arm come from geometry. The simulator's internal contact cache, wall collisions and free T motion are omitted.

## Prediction errors

We split the original random pool by episode into 3,766 training and 419 held-out episodes. For each initialization every method saw the same 3,000 batches, each with 128 moving and 128 quiet transitions sampled with replacement. Movement means pivot shift in pixels plus 52 times absolute angle change in radians exceeds 0.25. The only loss is squared next-pose error, combining the pivot error and the angular error scaled by 52. The rollout metric feeds the model's predicted state back with the next recorded relative command.

The entries below give mean **pivot error in pixels / absolute angle error in degrees**. Across seeds 7, 17 and 27 the data split and training batches were fixed. The geometry model starts from the same five constants, so it reproduced the same scores. The learned models differ in parameter count as well as depth.

| Model | Params | 1 action, all | 1 action, moving | 5 actions, all | 5 actions, moving |
|---|---:|---:|---:|---:|---:|
| One learned ReLU gate | 1,248 | 1.372 / 0.862 | 1.936 / 1.070 | 4.781 / 3.012 | 5.990 / 3.345 |
| Extra hidden ReLU layer | 10,560 | 0.281 / 0.200 | 0.511 / 0.362 | 0.898 / 0.642 | 1.303 / 0.919 |
| Known outline and learned response | 5 | 0.102 / 0.058 | 0.343 / 0.195 | 0.336 / 0.192 | 0.779 / 0.444 |

One-action scores cover 10,056 windows including 2,943 moving ones. Five-action scores cover 8,380 overlapping windows including 3,602 moving ones. The moving subset is defined using the endpoints of each window. All models here receive exact simulator coordinates and the dot's initial velocity. These estimates measure accuracy under recorded random commands. They do not establish the performance of a planner using the learned models.

## Reproduce

Start with the original 5× pool and run state_replay.py once as described in [the coordinate comparison](COORDINATES.md). The optional fit_contact.py smoke test fits the geometry model using only moving transitions and a shorter schedule. The table uses compare_gates.py for every model.

```bash
work=runs/autonomous/contact
python -m unittest test_contact_layer test_relu_step
python check_transforms.py "$work"
for seed in 7 17 27; do
  python compare_gates.py "$work" --seed "$seed"
done
```
