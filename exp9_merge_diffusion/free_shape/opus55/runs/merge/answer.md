## Design

**Hidden layers: [132, 131].** Both parents run side by side. A switch inside the network decides which parent is active, and the switch is held in place by a small marker that the network writes into its own image.

**Layer 1 (132 units)**
- **Units 0–63:** a copy of A's layer 1. **Units 64–127:** a copy of B's layer 1.
- Six step-encoding rows are dropped from both copies to stay within budget: 144–146 and 152–154. In both parents these weights are only about ±0.01.
- **Gate units 128 and 129:** they compute G± = relu(±50·f), where f = (sum of x_t over the top-row pixels 1–11) − (sum over the left-column pixels 12, 24, …, 132).
  - Both parents read these border pixels only weakly. A barely reads the top row, and B barely reads the left column.
  - Shapes almost never reach the outer ring of pixels.
- **Time units 130 and 131:** they compute relu(10·s + 0.15) and relu(10·s − 1.85), where s = input 150 = sin(t/1000). Their difference is the marker strength δ(t) = min(2, 0.15 + 10·s). It is 0.15 at t = 0 and reaches its full value of 2 for t ≥ ~190.

**Layer 2 (131 units)**
- **Units 0–63:** A's layer 2 (A.W2, A.b2). **Units 64–127:** B's layer 2 (B.W2, B.b2).
- When f < 0, G− adds −10·G− to all of A's units, which switches A off. When f > 0, G+ does the same to B's units. Only one parent is ever active.
- **Unit 128 (MA):** relu(δ(t) − 10·G−). It is active only in circle mode.
- **Unit 129 (MB):** relu(δ(t) − 10·G+). It is active only in square mode.
- **Unit 130 (Z):** relu(1 − 10·G−). It equals 1 in circle mode and 0 in square mode.

**Output layer**
- A.W3 and B.W3 are copied onto their units, and b3 = B.b3.
- Z adds (A.b3 − B.b3), so the output bias is exact in each mode.
- MA adds δ(t) to the top-row pixels, and MB adds δ(t) to the left-column pixels.

**How each image becomes a circle or a square**
- At the start, the sign of f in pure noise is a fair coin, so about half the images go each way.
- The active parent then brightens its own marker pixels in x0_hat. This pushes f further toward its own side, so the choice reinforces itself.
- The marker is strong at high t, so the choice is locked in by about t ≈ 350, before the circle-versus-square details form.
- The marker fades to 0.15 at the end, which is still enough to hold the switch against the small remaining noise.
- From then on the image is produced purely by A (a circle) or purely by B (a square), with each parent's own variety of sizes and positions.
- What remains in the final image is about +0.15 on 11 border pixels.

**Budget:** 47,086 nonzero parameters, under the 47,648 limit.

```edits
hidden = [132, 131]
# ---- layer 1: A copy (units 0-63), B copy (units 64-127), dropping tiny step rows 144-146, 152-154
W1[0:144, 0:64] = A.W1[0:144, :]
W1[147:152, 0:64] = A.W1[147:152, :]
W1[155:160, 0:64] = A.W1[155:160, :]
W1[0:144, 64:128] = B.W1[0:144, :]
W1[147:152, 64:128] = B.W1[147:152, :]
W1[155:160, 64:128] = B.W1[155:160, :]
b1[0:64] = A.b1[:]
b1[64:128] = B.b1[:]
# gate units: f = sum(top row px 1..11) - sum(left col px 12..132)
W1[1:12, 128] = 50
W1[12:133:12, 128] = -50
W1[1:12, 129] = -50
W1[12:133:12, 129] = 50
# time units for marker schedule delta(t) = U1 - U2 = min(2, 0.15 + 10 sin(t/1000))
W1[150, 130] = 10
b1[130] = 0.15
W1[150, 131] = 10
b1[131] = -1.85
# ---- layer 2
W2[0:64, 0:64] = A.W2[:, :]
W2[64:128, 64:128] = B.W2[:, :]
b2[0:64] = A.b2[:]
b2[64:128] = B.b2[:]
W2[129, 0:64] = -10
W2[128, 64:128] = -10
# MA: marker in circle mode
W2[130, 128] = 1
W2[131, 128] = -1
W2[129, 128] = -10
# MB: marker in square mode
W2[130, 129] = 1
W2[131, 129] = -1
W2[128, 129] = -10
# Z: bias switch (1 in circle mode)
W2[129, 130] = -10
b2[130] = 1
# ---- output layer
W3[0:64, :] = A.W3[:, :]
W3[64:128, :] = B.W3[:, :]
W3[128, 1:12] = 1
W3[129, 12:133:12] = 1
W3[130, :] = A.b3[:]
W3[130, :] -= B.b3[:]
b3[:] = B.b3[:]
```