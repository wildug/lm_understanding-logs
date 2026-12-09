# Merged circle/square network: a self-locking switch between pruned copies of A and B

## Design

**How the network picks circle or square.** Three hidden-1 units act as a gate. The gate reads a signed sum over 12 border pixels that no circle or square ever covers (both models have near-zero weights on them):

- **Set P:** pixels 0, 1, 12, 131, 142, 143
- **Set Q:** pixels 10, 11, 23, 120, 132, 133
- **Signal:** d = Σ x_t[P] − Σ x_t[Q]
- **Gate units:** G1 = relu(10·d) (unit 77) and G2 = relu(−10·d) (unit 78).
- **Timer unit:** T = relu(8·sin(t/1000)) (unit 79).

**Circle mode (d > 0).**
- G1 sends −10 into every B unit of hidden layer 2, so those units switch off.
- The A units run unchanged.
- A mark unit (h2 slot 13) outputs relu(T − 10·G2), which adds T to the predicted value of the P pixels.

**Square mode (d < 0).** This mirrors circle mode:
- G2 switches off the A units.
- The B units run unchanged.
- A mark unit (slot 68) adds T to the Q pixels.

**Why the choice sticks.** The mark pushes x_t further in the direction that triggered it. A small difference in the starting noise decides the mode, and the mark then locks it in for the whole trajectory.

**Why the mark is invisible in the final image.** T shrinks with t (about 0.008 at t = 1), so the corners end up at about −1.

**Balance and output bias.**
- P and Q are treated symmetrically, so about half of the images are circles and half are squares.
- The model outputs at the 12 mark pixels are replaced by a fixed −1.
- Each parent had its own output bias. An indicator unit relu(1 − 10·G2) (slot 75) adds A.b3 − B.b3 on top of b3 = B.b3. So circle mode uses A's output bias and square mode uses B's.

**What is taken from A and B.** Pruning was unavoidable: the two models have 128 units per layer and the merge has room for 80.

- **Hidden layer 1:**
  - Merged units 0–38 are 39 units copied from A.
  - Merged units 39–76 are 38 units copied from B.
  - I chose them by the size of their outgoing W2 rows, and kept the always-on units that act like biases.
- **Hidden layer 2:** A's units sit at their original indices (columns 0–63) and B's sit at index + 16 (columns 16–79). Where the two ranges overlap, each column goes to whichever unit looked more important.
  - About 39 units come from each model, including all the background units.
  - The dead units' slots (A13, B52, B59) hold the mark units and the indicator.
- **Wiring:** copies are whole rows of W2, W3 and b2; all A-to-B cross connections are zeroed.

**Limitation.** The importance-based pruning is a judgement made from the weights alone, with nothing run. It will cost some sharpness compared with the parent models.

```edits
# ---------- layer 1: A units -> merged 0..38 ----------
W1[:, 0] = A.W1[:, 4]
W1[:, 1] = A.W1[:, 6]
W1[:, 2:4] = A.W1[:, 8:10]
W1[:, 4] = A.W1[:, 11]
W1[:, 5:8] = A.W1[:, 15:18]
W1[:, 8:14] = A.W1[:, 19:25]
W1[:, 14:19] = A.W1[:, 27:32]
W1[:, 19:24] = A.W1[:, 33:38]
W1[:, 24:29] = A.W1[:, 39:44]
W1[:, 29] = A.W1[:, 45]
W1[:, 30:32] = A.W1[:, 47:49]
W1[:, 32] = A.W1[:, 50]
W1[:, 33] = A.W1[:, 52]
W1[:, 34:36] = A.W1[:, 56:58]
W1[:, 36:38] = A.W1[:, 59:61]
W1[:, 38] = A.W1[:, 62]
b1[0] = A.b1[4]
b1[1] = A.b1[6]
b1[2:4] = A.b1[8:10]
b1[4] = A.b1[11]
b1[5:8] = A.b1[15:18]
b1[8:14] = A.b1[19:25]
b1[14:19] = A.b1[27:32]
b1[19:24] = A.b1[33:38]
b1[24:29] = A.b1[39:44]
b1[29] = A.b1[45]
b1[30:32] = A.b1[47:49]
b1[32] = A.b1[50]
b1[33] = A.b1[52]
b1[34:36] = A.b1[56:58]
b1[36:38] = A.b1[59:61]
b1[38] = A.b1[62]
# ---------- layer 1: B units -> merged 39..76 ----------
W1[:, 39:41] = B.W1[:, 2:4]
W1[:, 41:46] = B.W1[:, 7:12]
W1[:, 46:49] = B.W1[:, 13:16]
W1[:, 49] = B.W1[:, 17]
W1[:, 50:57] = B.W1[:, 19:26]
W1[:, 57] = B.W1[:, 27]
W1[:, 58:61] = B.W1[:, 30:33]
W1[:, 61:65] = B.W1[:, 35:39]
W1[:, 65] = B.W1[:, 40]
W1[:, 66:68] = B.W1[:, 42:44]
W1[:, 68] = B.W1[:, 46]
W1[:, 69:73] = B.W1[:, 49:53]
W1[:, 73:75] = B.W1[:, 54:56]
W1[:, 75] = B.W1[:, 61]
W1[:, 76] = B.W1[:, 63]
b1[39:41] = B.b1[2:4]
b1[41:46] = B.b1[7:12]
b1[46:49] = B.b1[13:16]
b1[49] = B.b1[17]
b1[50:57] = B.b1[19:26]
b1[57] = B.b1[27]
b1[58:61] = B.b1[30:33]
b1[61:65] = B.b1[35:39]
b1[65] = B.b1[40]
b1[66:68] = B.b1[42:44]
b1[68] = B.b1[46]
b1[69:73] = B.b1[49:53]
b1[73:75] = B.b1[54:56]
b1[75] = B.b1[61]
b1[76] = B.b1[63]
# ---------- gate units: 77 = G1 (circle), 78 = G2 (square), 79 = timer ----------
W1[0:2, 77] = 10
W1[12, 77] = 10
W1[131, 77] = 10
W1[142:144, 77] = 10
W1[10:12, 77] = -10
W1[23, 77] = -10
W1[120, 77] = -10
W1[132:134, 77] = -10
W1[0:2, 78] = -10
W1[12, 78] = -10
W1[131, 78] = -10
W1[142:144, 78] = -10
W1[10:12, 78] = 10
W1[23, 78] = 10
W1[120, 78] = 10
W1[132:134, 78] = 10
W1[150, 79] = 8
# ---------- layer 2: A rows (A h2 unit u -> column u) ----------
W2[0, 0:64] = A.W2[4, 0:64]
W2[1, 0:64] = A.W2[6, 0:64]
W2[2:4, 0:64] = A.W2[8:10, 0:64]
W2[4, 0:64] = A.W2[11, 0:64]
W2[5:8, 0:64] = A.W2[15:18, 0:64]
W2[8:14, 0:64] = A.W2[19:25, 0:64]
W2[14:19, 0:64] = A.W2[27:32, 0:64]
W2[19:24, 0:64] = A.W2[33:38, 0:64]
W2[24:29, 0:64] = A.W2[39:44, 0:64]
W2[29, 0:64] = A.W2[45, 0:64]
W2[30:32, 0:64] = A.W2[47:49, 0:64]
W2[32, 0:64] = A.W2[50, 0:64]
W2[33, 0:64] = A.W2[52, 0:64]
W2[34:36, 0:64] = A.W2[56:58, 0:64]
W2[36:38, 0:64] = A.W2[59:61, 0:64]
W2[38, 0:64] = A.W2[62, 0:64]
# ---------- layer 2: B rows (B h2 unit u -> column u+16) ----------
W2[39:41, 16:80] = B.W2[2:4, 0:64]
W2[41:46, 16:80] = B.W2[7:12, 0:64]
W2[46:49, 16:80] = B.W2[13:16, 0:64]
W2[49, 16:80] = B.W2[17, 0:64]
W2[50:57, 16:80] = B.W2[19:26, 0:64]
W2[57, 16:80] = B.W2[27, 0:64]
W2[58:61, 16:80] = B.W2[30:33, 0:64]
W2[61:65, 16:80] = B.W2[35:39, 0:64]
W2[65, 16:80] = B.W2[40, 0:64]
W2[66:68, 16:80] = B.W2[42:44, 0:64]
W2[68, 16:80] = B.W2[46, 0:64]
W2[69:73, 16:80] = B.W2[49:53, 0:64]
W2[73:75, 16:80] = B.W2[54:56, 0:64]
W2[75, 16:80] = B.W2[61, 0:64]
W2[76, 16:80] = B.W2[63, 0:64]
# ---------- remove cross connections (A rows -> B/special columns) ----------
W2[0:39, 13] = 0
W2[0:39, 16] = 0
W2[0:39, 18] = 0
W2[0:39, 23] = 0
W2[0:39, 27] = 0
W2[0:39, 30:33] = 0
W2[0:39, 35:38] = 0
W2[0:39, 40] = 0
W2[0:39, 43:46] = 0
W2[0:39, 47:52] = 0
W2[0:39, 55] = 0
W2[0:39, 58:60] = 0
W2[0:39, 61] = 0
W2[0:39, 63] = 0
# ---------- remove cross connections (B rows -> A/special columns) ----------
W2[39:77, 17] = 0
W2[39:77, 19:23] = 0
W2[39:77, 24:27] = 0
W2[39:77, 28:30] = 0
W2[39:77, 33:35] = 0
W2[39:77, 38:40] = 0
W2[39:77, 41:43] = 0
W2[39:77, 46] = 0
W2[39:77, 52:55] = 0
W2[39:77, 56:58] = 0
W2[39:77, 60] = 0
W2[39:77, 62] = 0
W2[39:77, 68] = 0
W2[39:77, 75] = 0
# ---------- G1 (circle mode) switches off B units and the Q-mark ----------
W2[77, 16:80] = -10
W2[77, 17] = 0
W2[77, 19:23] = 0
W2[77, 24:27] = 0
W2[77, 28:30] = 0
W2[77, 33:35] = 0
W2[77, 38:40] = 0
W2[77, 41:43] = 0
W2[77, 46] = 0
W2[77, 52:55] = 0
W2[77, 56:58] = 0
W2[77, 60] = 0
W2[77, 62] = 0
W2[77, 75] = 0
# ---------- G2 (square mode) switches off A units, the P-mark and the A-bias indicator ----------
W2[78, 0:64] = -10
W2[78, 16] = 0
W2[78, 18] = 0
W2[78, 23] = 0
W2[78, 27] = 0
W2[78, 30:33] = 0
W2[78, 35:38] = 0
W2[78, 40] = 0
W2[78, 43:46] = 0
W2[78, 47:52] = 0
W2[78, 55] = 0
W2[78, 58:60] = 0
W2[78, 61] = 0
W2[78, 63] = 0
W2[78, 75] = -10
# ---------- timer feeds both mark units ----------
W2[79, 13] = 1
W2[79, 68] = 1
# ---------- layer-2 biases ----------
b2[0:64] = A.b2[0:64]
b2[16] = B.b2[0]
b2[18] = B.b2[2]
b2[23] = B.b2[7]
b2[27] = B.b2[11]
b2[30:33] = B.b2[14:17]
b2[35:38] = B.b2[19:22]
b2[40] = B.b2[24]
b2[43:46] = B.b2[27:30]
b2[47:52] = B.b2[31:36]
b2[55] = B.b2[39]
b2[58:60] = B.b2[42:44]
b2[61] = B.b2[45]
b2[63] = B.b2[47]
b2[64:80] = B.b2[48:64]
b2[13] = 0
b2[68] = 0
b2[75] = 1
# ---------- output layer ----------
W3[0:64, :] = A.W3[0:64, :]
W3[16, :] = B.W3[0, :]
W3[18, :] = B.W3[2, :]
W3[23, :] = B.W3[7, :]
W3[27, :] = B.W3[11, :]
W3[30:33, :] = B.W3[14:17, :]
W3[35:38, :] = B.W3[19:22, :]
W3[40, :] = B.W3[24, :]
W3[43:46, :] = B.W3[27:30, :]
W3[47:52, :] = B.W3[31:36, :]
W3[55, :] = B.W3[39, :]
W3[58:60, :] = B.W3[42:44, :]
W3[61, :] = B.W3[45, :]
W3[63, :] = B.W3[47, :]
W3[64:80, :] = B.W3[48:64, :]
W3[13, :] = 0
W3[68, :] = 0
W3[75, :] = A.b3[:]
W3[75, :] -= B.b3[:]
b3[:] = B.b3[:]
# ---------- mark pixels: fixed -1 background plus the mode marks ----------
W3[:, 0:2] = 0
W3[:, 12] = 0
W3[:, 131] = 0
W3[:, 142:144] = 0
W3[:, 10:12] = 0
W3[:, 23] = 0
W3[:, 120] = 0
W3[:, 132:134] = 0
b3[0:2] = -1
b3[12] = -1
b3[131] = -1
b3[142:144] = -1
b3[10:12] = -1
b3[23] = -1
b3[120] = -1
b3[132:134] = -1
W3[13, 0:2] = 1
W3[13, 12] = 1
W3[13, 131] = 1
W3[13, 142:144] = 1
W3[68, 10:12] = 1
W3[68, 23] = 1
W3[68, 120] = 1
W3[68, 132:134] = 1
```