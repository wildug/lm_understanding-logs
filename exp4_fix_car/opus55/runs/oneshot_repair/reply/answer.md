## Why the trained network fails

**The scene.**
- The car sits on the ground right at the foot of a ramp (shape 6). The ramp rises to the left and ends at a lip at about (1.98, 0.82).
- Directly beyond the lip lies the red strip, at x 1.18–2.065.
- The blue box is at x 0.03–0.44. The green wheel is the car's left (leading) wheel.
- Motor value 1 spins the wheels counter-clockwise, which drives the car left. Value 2 drives it right.
- To reach blue, the car must fly off the ramp lip and clear about 0.8 m of red. A ballistic estimate needs roughly 2.7 m/s at the lip. The wheels' top surface speed is about 18 rad/s × 0.22 m ≈ 4 m/s, so a run-up is needed.

**The network.** The head almost never produces value 2: its probability is 0.00 at every logged step. The policy only ever chooses between "off" and "drive left".
- Starting from rest at the ramp foot, the car crawls up the ramp.
- It stalls on the crest (body at x 2.00, angle −0.27). The rear wheel is on the slope, the body is hung up on the lip, and the green wheel hangs over the red strip.
- It stays frozen there for about 220 steps while the policy toggles between 0 and 1.

PPO found a local optimum: climbing earns the distance-shaping reward, while tipping forward means landing on red (−1). It never discovered "back up to the right wall first, then charge". Nothing in the trained features is useful for that manoeuvre. Only action entry 0 matters, so I replace its decision path. The rest of the network is untouched; it only feeds the inert entries 1–5.

## The fix

The fix is a small state-feedback controller wired through dedicated units:

- **Drive left** if any of these holds:
  - body x > 3.5 (near the right wall), or
  - body vx < −0.5 (already charging left), or
  - body x < 1.5 (past the red strip).
- **Otherwise drive right.**

This makes the car back up toward the right wall, brake, and then charge left over about 1.4 m at full speed, so it launches off the ramp. If it ever stalls in the middle (for example on the crest), it automatically reverses and retries.

```edits
# embed unit 6: relu(20*(x_body-3.5)); unit 7: relu(-10*vx_body-5); unit 8: relu(20*(1.5-x_body))
embed.W[:, 6] = 0
embed.W[52, 6] = 20
embed.b[6] = -70
embed.W[:, 7] = 0
embed.W[54, 7] = -10
embed.b[7] = -5
embed.W[:, 8] = 0
embed.W[52, 8] = -20
embed.b[8] = 30
# actor0 unit 0 = OR of the three conditions (+1 = drive left, -1 = drive right)
actor0.W[:, 0] = 0
actor0.W[6, 0] = 10
actor0.W[7, 0] = 10
actor0.W[8, 0] = 10
actor0.b[0] = -3
# pass the sign through actor1..actor4 unit 0
actor1.W[:, 0] = 0
actor1.W[0, 0] = 3
actor1.b[0] = 0
actor2.W[:, 0] = 0
actor2.W[0, 0] = 3
actor2.b[0] = 0
actor3.W[:, 0] = 0
actor3.W[0, 0] = 3
actor3.b[0] = 0
actor4.W[:, 0] = 0
actor4.W[0, 0] = 3
actor4.b[0] = 0
# head: entry 0 depends only on that unit
actor_head.W[:, 0:3] = 0
actor_head.W[0, 1] = 6
actor_head.W[0, 2] = -6
actor_head.b[0:3] = [-10, 0, 0]
```

**What the edits do**
- **Embed units 6–8** detect the three conditions from the body's x position (obs 52) and x velocity (obs 54).
- **Actor0 unit 0** combines them with an OR: tanh ≈ +1 if any condition holds, ≈ −1 otherwise.
- **Actor1–4 unit 0** relay that sign unchanged with weight 3.
- **Head:** columns 0–2 now read only this unit. "Off" gets logit −10; "left" and "right" get ±6·s, where s ≈ ±1 is the relayed sign. Each step's choice is therefore near-deterministic, with an error probability of about 10⁻⁵.

**Resulting behaviour**
1. From the start (x 2.8, at rest) the car drives right.
2. Past x 3.5 it brakes. It peaks at about x 4.2, short of the wall.
3. Its returning speed keeps vx < −0.5, so it accelerates left to about 4 m/s.
4. It hits the ramp, flies over the red strip, and the green wheel strikes the blue box or lands just short of it.
5. Past x 1.5 it keeps driving left into the box.

**Main risk:** I couldn't simulate this, so the jump dynamics are untested. The car could flip on the lip, or launch too slowly and land on red. If it stalls mid-scene instead, the controller reverses and tries again.