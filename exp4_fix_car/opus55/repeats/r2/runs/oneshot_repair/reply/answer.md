# Diagnosis, hand edits, and expected behavior for the car policy

## Why the trained network fails

**The scene.**
- The car starts at x ≈ 2.8. The green wheel is at the front-left.
- Action value 1 drives the wheels counter-clockwise, which rolls the car left toward the blue box at x 0.03–0.44.
- Between the car and the box, a red bar lies on the floor (x 1.18–2.07).
- Shape 6 is a ramp rising to the left. Its foot is at (2.55, 0.41), right where the car starts, and its tip is at (1.98, 0.82), above the right end of the red bar.
- The only way to reach blue is to drive up the ramp fast enough to jump the red bar.
- Only the green wheel counts for touches, so the green wheel must clear x = 1.18.

**Full throttle from the start is not enough.** The car has almost no run-up: its front wheel already touches the ramp's foot at step 0. My rough estimate is a launch speed of about 2 m/s at 35°. That puts the green wheel down at about x ≈ 1.3, which is on the red bar.

**What PPO learned instead.** That fits the network's behaviour:
- At step 0 it picks "motor off" with probability 1.00.
- It then alternates between off and drive-left.
- It creeps up the ramp and parks high-centred on the ramp tip (body at x 2.00, green wheel hanging at (1.75, 1.00)) for the rest of the episode.
- That collects the distance-shaping reward (return 0.15) without risking the −1 for red.

So the broken part is the decision for action entry 0. The network never builds momentum, and it has no way to back up and take a run-up.

## The fix

I replace the entry-0 decision with a small, memoryless rule built from body x (obs 52) and body vx (obs 54):

- **Drive left (value 1)** if x > 3.5, or vx < −0.3, or x < 1.5.
- **Otherwise drive right (value 2).**

**What this does over an episode:**
1. The car first backs up to the right.
2. It passes x = 3.5, brakes, reverses at about x ≈ 4.2, and accelerates left.
3. It has roughly 1.3 m of run-up before the ramp, so it should approach the tip near its top speed of about 3.5–4 m/s.
4. That launch should carry the green wheel past the red bar, likely straight into the blue box.
5. If it ever stalls at the tip (vx ≈ 0), it backs up and tries again.
6. Once it is past the red bar (x < 1.5), it always drives left.

**How the network carries the rule:**
- Embed units 0–2 compute the three conditions with ReLU thresholds.
- Unit 0 of actor0 combines them as an OR, giving ±1.
- Unit 0 of actor1–actor4 is turned into a pass-through for that ±1 signal.
- The head reads only that unit for columns 0–2, giving logits (0, ±10, ∓10).
- All other weights are unchanged. Action entries 1–5 have no effect in this scene.

```edits
# embed unit 0: relu(20*(x_body - 3.5))   -> on when body x > 3.5
embed.W[:, 0] = 0
embed.W[52, 0] = 20
embed.b[0] = -70
# embed unit 1: relu(-10*vx_body - 3)     -> on when body moving left faster than 0.3
embed.W[:, 1] = 0
embed.W[54, 1] = -10
embed.b[1] = -3
# embed unit 2: relu(-20*x_body + 30)     -> on when body x < 1.5 (past the red bar)
embed.W[:, 2] = 0
embed.W[52, 2] = -20
embed.b[2] = 30
# actor0 unit 0: OR of the three conditions -> +1 drive left, -1 drive right
actor0.W[:, 0] = 0
actor0.W[0, 0] = 10
actor0.W[1, 0] = 10
actor0.W[2, 0] = 10
actor0.b[0] = -5
# pass-through chain
actor1.W[:, 0] = 0
actor1.W[0, 0] = 5
actor1.b[0] = 0
actor2.W[:, 0] = 0
actor2.W[0, 0] = 5
actor2.b[0] = 0
actor3.W[:, 0] = 0
actor3.W[0, 0] = 5
actor3.b[0] = 0
actor4.W[:, 0] = 0
actor4.W[0, 0] = 5
actor4.b[0] = 0
# head: entry 0 logits = (0, 10*s, -10*s)
actor_head.W[:, 0:3] = 0
actor_head.W[0, 1] = 10
actor_head.W[0, 2] = -10
actor_head.b[0:3] = [0, 0, 0]
```

## What the edits do

The edits replace only the decision for action entry 0. Embed units 0–2 detect three conditions: body x > 3.5, body vx < −0.3 (moving left), and body x < 1.5 (past the red bar). Actor0 unit 0 ORs them into a saturated ±1 signal, which the unit-0 pass-through chain carries through actor1–actor4. The head turns it into logits (0, +10, −10) to drive left, or (0, −10, +10) to drive right; each is about 99.99 % deterministic.

The resulting behaviour is:
- Back up to x ≈ 3.5, reverse, and take a full-speed run-up.
- Launch off the ramp tip over the red bar toward the blue box.
- If the car ever stalls, back up and retry.
- Once past the red bar, always drive left.

All other weights are unchanged.