## Why the trained network fails

The trained policy is a reactive "drive left" controller. Its embedding gives large weights to the car body's velocity, angular velocity and sin(angle), and to the same quantities for both wheels. The logits show it only ever picks motor value 0 (off) or +1 (drive left), and never -1 (reverse).

The scene needs a run-up. The car starts about 0.3 m from a 36° ramp that rises 0.41 m to a top corner at (1.98, 0.82). Beyond it, a red strip lies on the floor from x = 1.18 to 2.07. If the green wheel touches that strip the episode ends in failure, so the green wheel has to be launched over it.

In the logged run the car crawls up the ramp from a standing start and ends up balanced on the ramp corner. The left (green) wheel hangs in the air and the right wheel wedges against the slope. It stays there for the rest of the episode, whether the motors are on or off, with progress of about 0.34. The policy never learned to back away and charge.

## What my edits do

I replaced the network with a tiny hand-built controller. I could not simulate it, so it rests on physics estimates (top speed about 4 m/s, launch speed of at least about 2.7 m/s), and I have not verified that the charge actually clears the strip.

- **Inputs:** only the body's x position (obs entry 52) and x velocity (obs entry 54) are used.
- **Rule:** drive left (+1) if the body is beyond x = 3.8 or moving left faster than 0.3 m/s. Otherwise drive right (−1).
- **Run-up:** the car starts at rest at x = 2.8, so it backs toward the right wall. At x > 3.8 it switches to +1, which brakes it. The left-moving clause then keeps it driving left at full speed into the ramp, which should launch it over the strip toward the blue block.
- **Retry:** if the car stalls on the ramp (velocity near 0 and x < 3.8), the rule sends it back to repeat the run-up.

The unit is passed through all five tanh layers with gain 3, and the head maps it to a logit gap of about 8 to 14. This makes the policy nearly deterministic. All other weights are zeroed.

```edits
ZERO embed.W
ZERO embed.b
ZERO actor0.W
ZERO actor0.b
ZERO actor1.W
ZERO actor1.b
ZERO actor2.W
ZERO actor2.b
ZERO actor3.W
ZERO actor3.b
ZERO actor4.W
ZERO actor4.b
embed.W[52, 0] = 10
embed.b[0] = -38
embed.W[54, 1] = -10
embed.b[1] = -3
actor0.W[0, 0] = 5
actor0.W[1, 0] = 5
actor1.W[0, 0] = 3
actor2.W[0, 0] = 3
actor3.W[0, 0] = 3
actor4.W[0, 0] = 3
actor_head.W[0, 0:3] = [0, 16, 0]
actor_head.b[0:3] = [-6, -8, 0]
```