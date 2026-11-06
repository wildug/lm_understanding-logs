## Design

The submarine stays in column 5 facing left and never moves horizontally (the left and right logits are −12). That fixes the geometry: danger in columns 0–4 of the sub's row means shoot, and danger in columns 5–9 means dodge. Vertical moves handle the rest. An idle random walk over rows 1–8 eventually aligns with enemies. An enemy one row away pulls the sub into its row. The sub surfaces only when it holds a diver and oxygen is below 60, and otherwise it never enters row 0, since surfacing with no divers ends the game.

I used only channels 0 (sub), 1 (danger), and row 9 of channel 5 (gauges). The hidden units are:

**Layer 1 (32 tanh units):**
- **0–7 (A_r):** sub in row r AND danger in columns 0–4 of row r. Fire.
- **8–15 (B_r):** sub in row r AND danger in columns 5–9 of row r. Dodge.
- **16:** sub in row ≤ 1 (top).
- **17:** diver bar present (cell 9,8 on) and oxygen short (cell 9,2 off). Surface.
- **18:** sub in row ≥ 5 (versus ≤ 4), which sets the dodge direction.
- **19–25:** sub in row r−1 AND left danger in row r. Pull down.
- **26–31:** sub in row r+1 AND left danger in row r. Pull up.

**Layer 2:** FIRE = any A, DODGE = any B, SURF, LOW, DU = dodge and row ≥ 5, DD = dodge and row ≤ 4, DN = any pull-down, UP = any pull-up. Each is a weighted sum with a bias, chosen so inactive units sit near −1 and active units near +1.

**Output:** fire = 3·FIRE − 3·DODGE. Down = 6.8 + 4·DD + 3·DN. Up = 9.8 + 6·SURF − 3·LOW + 4·DU + 3·UP, which is suppressed on the top row unless surfacing. No-op = 0. Left and right = −12. With no enemies around, the sub random-walks.

This is hand-set and untested, so I expect a modest score. It collects divers only by chance, does not distinguish enemy bullets from fish on the left, and keeps a fixed facing.

```edits
# ---------- layer 1 ----------
# input index = (row*10+col)*6+ch ; ch0 sub, ch1 danger

# units 0..7 : A_r (r=1..8) = sub in row r AND danger in cols 0-4 of row r  -> FIRE
W1[60:120:6, 0] = 3
W1[61:91:6, 0] = 3
W1[120:180:6, 1] = 3
W1[121:151:6, 1] = 3
W1[180:240:6, 2] = 3
W1[181:211:6, 2] = 3
W1[240:300:6, 3] = 3
W1[241:271:6, 3] = 3
W1[300:360:6, 4] = 3
W1[301:331:6, 4] = 3
W1[360:420:6, 5] = 3
W1[361:391:6, 5] = 3
W1[420:480:6, 6] = 3
W1[421:451:6, 6] = 3
W1[480:540:6, 7] = 3
W1[481:511:6, 7] = 3

# units 8..15 : B_r (r=1..8) = sub in row r AND danger in cols 5-9 of row r -> DODGE
W1[60:120:6, 8] = 3
W1[91:120:6, 8] = 3
W1[120:180:6, 9] = 3
W1[151:180:6, 9] = 3
W1[180:240:6, 10] = 3
W1[211:240:6, 10] = 3
W1[240:300:6, 11] = 3
W1[271:300:6, 11] = 3
W1[300:360:6, 12] = 3
W1[331:360:6, 12] = 3
W1[360:420:6, 13] = 3
W1[391:420:6, 13] = 3
W1[420:480:6, 14] = 3
W1[451:480:6, 14] = 3
W1[480:540:6, 15] = 3
W1[511:540:6, 15] = 3
b1[0:16] = -8

# unit 16 : LOW = sub in row <= 1
W1[60:120:6, 16] = -2
W1[120:180:6, 16] = -4
W1[180:240:6, 16] = -6
W1[240:300:6, 16] = -8
W1[300:360:6, 16] = -10
W1[360:420:6, 16] = -12
W1[420:480:6, 16] = -14
W1[480:540:6, 16] = -16
b1[16] = 6

# unit 17 : SURF = diver bar on (9,8) and oxygen bar off (9,2)
W1[593, 17] = 3
W1[557, 17] = -3
b1[17] = -1.5

# unit 18 : DIRU = sub row >= 5 (+) versus <= 4 (-)
W1[60:120:6, 18] = 2
W1[120:180:6, 18] = 4
W1[180:240:6, 18] = 6
W1[240:300:6, 18] = 8
W1[300:360:6, 18] = 10
W1[360:420:6, 18] = 12
W1[420:480:6, 18] = 14
W1[480:540:6, 18] = 16
b1[18] = -18

# units 19..25 : ND (r=2..8) = sub in row r-1 AND left danger in row r -> pull down
W1[60:120:6, 19] = 3
W1[121:151:6, 19] = 3
W1[120:180:6, 20] = 3
W1[181:211:6, 20] = 3
W1[180:240:6, 21] = 3
W1[241:271:6, 21] = 3
W1[240:300:6, 22] = 3
W1[301:331:6, 22] = 3
W1[300:360:6, 23] = 3
W1[361:391:6, 23] = 3
W1[360:420:6, 24] = 3
W1[421:451:6, 24] = 3
W1[420:480:6, 25] = 3
W1[481:511:6, 25] = 3

# units 26..31 : NU (r=2..7) = sub in row r+1 AND left danger in row r -> pull up
W1[180:240:6, 26] = 3
W1[121:151:6, 26] = 3
W1[240:300:6, 27] = 3
W1[181:211:6, 27] = 3
W1[300:360:6, 28] = 3
W1[241:271:6, 28] = 3
W1[360:420:6, 29] = 3
W1[301:331:6, 29] = 3
W1[420:480:6, 30] = 3
W1[361:391:6, 30] = 3
W1[480:540:6, 31] = 3
W1[421:451:6, 31] = 3
b1[19:32] = -8

# ---------- layer 2 ----------
# col 0 FIRE, col 1 DODGE, col 2 SURF, col 3 LOW, col 5 DU, col 6 DD, col 7 DN, col 8 UP
W2[0:8, 0] = 2
b2[0] = 14
W2[8:16, 1] = 2
b2[1] = 14
W2[17, 2] = 3
W2[16, 3] = 3
W2[8:16, 5] = 2
W2[18, 5] = 2
b2[5] = 12
W2[8:16, 6] = 2
W2[18, 6] = -2
b2[6] = 12
W2[19:26, 7] = 3
b2[7] = 18.3
W2[26:32, 8] = 3
b2[8] = 15.3

# ---------- output ----------
# actions: 0 n, 1 l, 2 u, 3 r, 4 d, 5 f
W3[2, 2] = 6
W3[3, 2] = -3
W3[5, 2] = 4
W3[8, 2] = 3
W3[6, 4] = 4
W3[7, 4] = 3
W3[0, 5] = 3
W3[1, 5] = -3
b3[0:6] = [0, -12, 9.8, -12, 6.8, 0]
```