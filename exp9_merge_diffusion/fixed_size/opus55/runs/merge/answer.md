# Merging A (circles) and B (squares) into one 64-unit network

**Caveat up front:** the two parents have 118 live hidden units between them, and the merge has 64. Each parent therefore keeps only about half its units, and nothing is retrained. This is a best-effort design: I could not run it, and I expect it to draw noticeably rougher shapes than A and B do.

## Design

**1. Two sub-networks in one network.** The hidden layers are split into an A block and a B block.

- **Layer 1:**
  - Units 0–30 are 31 of A's layer-1 units, picked for the largest outgoing W2 weights.
  - Units 33–63 are 31 of B's layer-1 units, picked the same way.
  - A's time-only bias units 23 and 37 are folded into units 11 and 39, which have similar time profiles, by adding their W2 rows. B's units 37 and 52 are folded into unit 32 the same way.
- **Layer 2:** the 64 positions are split by parent, keeping the parent's own index.
  - 30 positions hold A's units and 32 hold B's units, chosen per index by which parent's unit is stronger.
  - Units that are dead (random-looking W3 rows) go to the other parent: A's dead 32 and 55 go to B, and B's dead 12, 38, 41 and 52 go to A.
  - Each layer-2 unit copies its own parent's W2 column, b2 and W3 row.
  - Weights from the other parent's layer-1 block are set to 0, so the two sub-networks never mix.

**2. Mode switch: a self-reinforcing corner "watermark".** Four corner pixels carry the circle/square decision.

- Layer-1 units 31 and 32 compute F− = relu(−10s) and F+ = relu(10s), where s = x[0] + x[143] − x[11] − x[132].
- **Gating:** F− adds −10 to every A unit in layer 2, and F+ adds −10 to every B unit. So when s > 0 only the circle network runs, and when s < 0 only the square network runs.
- **Mode unit u:** layer-2 unit 13 is dead in both parents, so it becomes u = relu(1 − 10·F−). It equals 1 in circle mode and 0 in square mode, and its W3 row:
  - switches the output bias from B.b3 to A.b3;
  - writes the watermark. In circle mode, corners 0 and 143 are predicted at −0.4 and corners 11 and 132 at −1. Square mode is the reverse.
- **Why it sticks:** the predicted watermark pushes s further in the same direction at every step. So once the noise tips s one way, the sampler tends to stay in that mode for the rest of the trajectory, giving roughly 50/50 circles and squares by symmetry.
- **Cost:** the corners are taken out of the parents' outputs, and two corners in each image end dark gray (−0.4) instead of black.

**3. Background bias compensation.** Some always-on "background darkening" units were dropped:

- B's units 7, 33 and 45 are added into b3 at 0.6× their W3 rows.
- A's units 11, 22, 34 and 62 are added through u at 0.6× their W3 rows.

The 0.6 is my guess at their typical activation.

```edits
# ---------- layer 1: A units -> 0..30 ----------
W1[:, 0:3] = A.W1[:, 2:7:2]
W1[:, 3:5] = A.W1[:, 8:10]
W1[:, 5] = A.W1[:, 11]
W1[:, 6:14] = A.W1[:, 15:23]
W1[:, 14] = A.W1[:, 24]
W1[:, 15:20] = A.W1[:, 27:32]
W1[:, 20:23] = A.W1[:, 34:37]
W1[:, 23:27] = A.W1[:, 39:43]
W1[:, 27] = A.W1[:, 50]
W1[:, 28] = A.W1[:, 59]
W1[:, 29:31] = A.W1[:, 61:63]
b1[0:3] = A.b1[2:7:2]
b1[3:5] = A.b1[8:10]
b1[5] = A.b1[11]
b1[6:14] = A.b1[15:23]
b1[14] = A.b1[24]
b1[15:20] = A.b1[27:32]
b1[20:23] = A.b1[34:37]
b1[23:27] = A.b1[39:43]
b1[27] = A.b1[50]
b1[28] = A.b1[59]
b1[29:31] = A.b1[61:63]
# ---------- layer 1: B units -> 33..63 ----------
W1[:, 33:36] = B.W1[:, 2:7:2]
W1[:, 36:39] = B.W1[:, 9:12]
W1[:, 39:41] = B.W1[:, 14:16]
W1[:, 41:44] = B.W1[:, 17:22:2]
W1[:, 44] = B.W1[:, 22]
W1[:, 45] = B.W1[:, 24]
W1[:, 46:48] = B.W1[:, 26:28]
W1[:, 48] = B.W1[:, 30]
W1[:, 49] = B.W1[:, 32]
W1[:, 50:53] = B.W1[:, 34:37]
W1[:, 53] = B.W1[:, 38]
W1[:, 54:56] = B.W1[:, 40:42]
W1[:, 56] = B.W1[:, 43]
W1[:, 57] = B.W1[:, 46]
W1[:, 58:60] = B.W1[:, 49:51]
W1[:, 60:62] = B.W1[:, 54:56]
W1[:, 62:64] = B.W1[:, 60:62]
b1[33:36] = B.b1[2:7:2]
b1[36:39] = B.b1[9:12]
b1[39:41] = B.b1[14:16]
b1[41:44] = B.b1[17:22:2]
b1[44] = B.b1[22]
b1[45] = B.b1[24]
b1[46:48] = B.b1[26:28]
b1[48] = B.b1[30]
b1[49] = B.b1[32]
b1[50:53] = B.b1[34:37]
b1[53] = B.b1[38]
b1[54:56] = B.b1[40:42]
b1[56] = B.b1[43]
b1[57] = B.b1[46]
b1[58:60] = B.b1[49:51]
b1[60:62] = B.b1[54:56]
b1[62:64] = B.b1[60:62]
# ---------- layer 1: mode flags (31 = relu(-10 s), 32 = relu(10 s)) ----------
W1[0, 31] = -10
W1[143, 31] = -10
W1[11, 31] = 10
W1[132, 31] = 10
W1[0, 32] = 10
W1[143, 32] = 10
W1[11, 32] = -10
W1[132, 32] = -10
# ---------- layer 2 weights: rows from parents ----------
W2[0:3, :] = A.W2[2:7:2, :]
W2[3:5, :] = A.W2[8:10, :]
W2[5, :] = A.W2[11, :]
W2[5, :] += A.W2[23, :]
W2[6:14, :] = A.W2[15:23, :]
W2[14, :] = A.W2[24, :]
W2[15:20, :] = A.W2[27:32, :]
W2[20:23, :] = A.W2[34:37, :]
W2[23:27, :] = A.W2[39:43, :]
W2[23, :] += A.W2[37, :]
W2[27, :] = A.W2[50, :]
W2[28, :] = A.W2[59, :]
W2[29:31, :] = A.W2[61:63, :]
W2[33:36, :] = B.W2[2:7:2, :]
W2[36:39, :] = B.W2[9:12, :]
W2[39:41, :] = B.W2[14:16, :]
W2[41:44, :] = B.W2[17:22:2, :]
W2[44, :] = B.W2[22, :]
W2[45, :] = B.W2[24, :]
W2[46:48, :] = B.W2[26:28, :]
W2[48, :] = B.W2[30, :]
W2[49, :] = B.W2[32, :]
W2[49, :] += B.W2[37, :]
W2[49, :] += B.W2[52, :]
W2[50:53, :] = B.W2[34:37, :]
W2[53, :] = B.W2[38, :]
W2[54:56, :] = B.W2[40:42, :]
W2[56, :] = B.W2[43, :]
W2[57, :] = B.W2[46, :]
W2[58:60, :] = B.W2[49:51, :]
W2[60:62, :] = B.W2[54:56, :]
W2[62:64, :] = B.W2[60:62, :]
W2[31, :] = -10
W2[32, :] = -10
# ---------- A-owned layer-2 columns: cut B block and F+ ----------
W2[32:64, 1] = 0
W2[32:64, 4] = 0
W2[32:64, 6:9] = 0
W2[32:64, 10] = 0
W2[32:64, 12] = 0
W2[32:64, 14] = 0
W2[32:64, 16:18] = 0
W2[32:64, 20:22] = 0
W2[32:64, 24:26] = 0
W2[32:64, 28:30] = 0
W2[32:64, 33] = 0
W2[32:64, 37:40] = 0
W2[32:64, 41] = 0
W2[32:64, 45] = 0
W2[32:64, 50:54] = 0
W2[32:64, 56] = 0
W2[32:64, 58] = 0
W2[32:64, 60:62] = 0
# ---------- B-owned layer-2 columns: cut A block and F- ----------
W2[0:32, 0] = 0
W2[0:32, 2:4] = 0
W2[0:32, 5] = 0
W2[0:32, 9] = 0
W2[0:32, 11] = 0
W2[0:32, 15] = 0
W2[0:32, 18:20] = 0
W2[0:32, 22:24] = 0
W2[0:32, 26:28] = 0
W2[0:32, 30:33] = 0
W2[0:32, 34:37] = 0
W2[0:32, 40] = 0
W2[0:32, 42:45] = 0
W2[0:32, 46:50] = 0
W2[0:32, 54:56] = 0
W2[0:32, 57] = 0
W2[0:32, 62:64] = 0
# ---------- mode unit u (13) and unused unit 59 ----------
W2[0:31, 13] = 0
W2[32:64, 13] = 0
W2[:, 59] = 0
# ---------- layer 2 biases ----------
b2[:] = A.b2[:]
b2[0] = B.b2[0]
b2[2:4] = B.b2[2:4]
b2[5] = B.b2[5]
b2[9] = B.b2[9]
b2[11] = B.b2[11]
b2[15] = B.b2[15]
b2[18:20] = B.b2[18:20]
b2[22:24] = B.b2[22:24]
b2[26:28] = B.b2[26:28]
b2[30:33] = B.b2[30:33]
b2[34:37] = B.b2[34:37]
b2[40] = B.b2[40]
b2[42:45] = B.b2[42:45]
b2[46:50] = B.b2[46:50]
b2[54:56] = B.b2[54:56]
b2[57] = B.b2[57]
b2[62:64] = B.b2[62:64]
b2[13] = 1
b2[59] = 0
# ---------- output layer ----------
W3[:, :] = A.W3[:, :]
W3[0, :] = B.W3[0, :]
W3[2:4, :] = B.W3[2:4, :]
W3[5, :] = B.W3[5, :]
W3[9, :] = B.W3[9, :]
W3[11, :] = B.W3[11, :]
W3[15, :] = B.W3[15, :]
W3[18:20, :] = B.W3[18:20, :]
W3[22:24, :] = B.W3[22:24, :]
W3[26:28, :] = B.W3[26:28, :]
W3[30:33, :] = B.W3[30:33, :]
W3[34:37, :] = B.W3[34:37, :]
W3[40, :] = B.W3[40, :]
W3[42:45, :] = B.W3[42:45, :]
W3[46:50, :] = B.W3[46:50, :]
W3[54:56, :] = B.W3[54:56, :]
W3[57, :] = B.W3[57, :]
W3[62:64, :] = B.W3[62:64, :]
W3[59, :] = 0
# base bias = B (square mode) + compensation for B's dropped background units
b3[:] = B.b3[:]
b3[:] += 0.6 * B.W3[7, :]
b3[:] += 0.6 * B.W3[33, :]
b3[:] += 0.6 * B.W3[45, :]
# u row: switch to A's bias (+ A's dropped background units) in circle mode
W3[13, :] = A.b3[:]
W3[13, :] -= B.b3[:]
W3[13, :] -= 0.6 * B.W3[7, :]
W3[13, :] -= 0.6 * B.W3[33, :]
W3[13, :] -= 0.6 * B.W3[45, :]
W3[13, :] += 0.6 * A.W3[11, :]
W3[13, :] += 0.6 * A.W3[22, :]
W3[13, :] += 0.6 * A.W3[34, :]
W3[13, :] += 0.6 * A.W3[62, :]
# ---------- corner watermark (mode memory) ----------
W3[:, 0] = 0
W3[:, 11] = 0
W3[:, 132] = 0
W3[:, 143] = 0
W3[13, 0] = 0.6
W3[13, 143] = 0.6
W3[13, 11] = -0.6
W3[13, 132] = -0.6
b3[0] = -1
b3[143] = -1
b3[11] = -0.4
b3[132] = -0.4
```