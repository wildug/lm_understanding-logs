## Design

The policy is a hand-built predictor. It works out where the descending ball will land and moves the paddle there. While the ball is rising or still above row 3, it parks the paddle at the centre.

**Prediction.** A descending ball (rows 3 to 8) moves one column per step, so the diagonal index is constant along its path.
- For dx=+1, u = x − y + 8.
- For dx=−1, u = x + y − 8.
- The landing column is L = u, reflected at the side walls: L = 19 − u if u ≥ 10, and L = −1 − u if u < 0.
- The paddle moves right if L > p, left if L < p, and stays put if L = p.
- In terms of u and p, these comparisons are a handful of linear thresholds.

**Layer 1 (6 units used).**
- **Gd** (unit 0): fires when the ball is in rows 3 to 8 with dy ≥ 0, i.e. it is descending. It stays off for a ball that has just been caught on row 8 and for a rising ball.
- **G+** and **G−** (units 1, 2): fire when the ball is moving right or left, computed as x − xl from the ball and trail cells. A ball stalled against the wall counts as moving away from it.
- **X′, Y′, P′** (units 3 to 5): near-linear tanh read-outs of the ball column, ball row and paddle column. Each is centred and uses a small gain, so tanh stays accurate.

**Layer 2 (10 units).**
- Each of 8 units is a gated threshold on one linear combination of X′, Y′, P′. Each one is gated by Gd and by G+ or G−, with a large gate weight. The 8 conditions are:
  - R+1: u − p ≥ 1 (dx=+1).
  - R+2: u + p ≥ 19 (dx=+1).
  - L+1: u − p ≤ −1 (dx=+1).
  - L+2: u + p ≥ 20 (dx=+1).
  - R−1: u − p ≥ 1 (dx=−1).
  - R−2: u + p ≤ −2 (dx=−1).
  - L−1: u + p ≥ 0 (dx=−1).
  - L−2: u − p ≥ 0 (dx=−1).
- Two units park the paddle when Gd is off: one moves right if p ≤ 3, the other left if p ≥ 6.

**Output.**
- Each unit outputs ±1.
- Right = 10·(R+1 − R+2 + R−1 + R−2 + CR) + 20, and left = 10·(L+1 + L+2 + L−1 − L−2 + CL) + 20.
- Noop's logit is 0, and up, down and fire are set to −30.
- When nothing is active, noop wins by a large margin.

```edits
# ---------- Layer 1, unit 0: Gd (ball in rows 3..8 and dy >= 0, not the post-catch frame) ----------
W1[3:600:6, 0] = -300
W1[183:240:6, 0] = 60
W1[243:300:6, 0] = 80
W1[303:360:6, 0] = 100
W1[363:420:6, 0] = 120
W1[423:480:6, 0] = 140
W1[483:540:6, 0] = 140
W1[64:120:6, 0] = -20
W1[124:180:6, 0] = -40
W1[184:240:6, 0] = -60
W1[244:300:6, 0] = -80
W1[304:360:6, 0] = -100
W1[364:420:6, 0] = -120
W1[424:480:6, 0] = -140
W1[484:540:6, 0] = -160
b1[0:1] = 10

# ---------- Layer 1, unit 1: G+ (moving right, or stalled at column 0) ----------
W1[3:600:60, 1] = 20
W1[9:600:60, 1] = 20
W1[15:600:60, 1] = 40
W1[21:600:60, 1] = 60
W1[27:600:60, 1] = 80
W1[33:600:60, 1] = 100
W1[39:600:60, 1] = 120
W1[45:600:60, 1] = 140
W1[51:600:60, 1] = 160
W1[57:600:60, 1] = 180
W1[10:600:60, 1] = -20
W1[16:600:60, 1] = -40
W1[22:600:60, 1] = -60
W1[28:600:60, 1] = -80
W1[34:600:60, 1] = -100
W1[40:600:60, 1] = -120
W1[46:600:60, 1] = -140
W1[52:600:60, 1] = -160
W1[58:600:60, 1] = -180
b1[1:2] = -10

# ---------- Layer 1, unit 2: G- (moving left, or stalled at column 9) ----------
W1[9:600:60, 2] = -20
W1[15:600:60, 2] = -40
W1[21:600:60, 2] = -60
W1[27:600:60, 2] = -80
W1[33:600:60, 2] = -100
W1[39:600:60, 2] = -120
W1[45:600:60, 2] = -140
W1[51:600:60, 2] = -160
W1[57:600:60, 2] = -160
W1[10:600:60, 2] = 20
W1[16:600:60, 2] = 40
W1[22:600:60, 2] = 60
W1[28:600:60, 2] = 80
W1[34:600:60, 2] = 100
W1[40:600:60, 2] = 120
W1[46:600:60, 2] = 140
W1[52:600:60, 2] = 160
W1[58:600:60, 2] = 180
b1[2:3] = -10

# ---------- Layer 1, unit 3: X' ~ 0.04*(ball column - 4.5) ----------
W1[9:600:60, 3] = 0.04
W1[15:600:60, 3] = 0.08
W1[21:600:60, 3] = 0.12
W1[27:600:60, 3] = 0.16
W1[33:600:60, 3] = 0.2
W1[39:600:60, 3] = 0.24
W1[45:600:60, 3] = 0.28
W1[51:600:60, 3] = 0.32
W1[57:600:60, 3] = 0.36
b1[3:4] = -0.18

# ---------- Layer 1, unit 4: Y' ~ 0.04*(ball row - 6) ----------
W1[63:120:6, 4] = 0.04
W1[123:180:6, 4] = 0.08
W1[183:240:6, 4] = 0.12
W1[243:300:6, 4] = 0.16
W1[303:360:6, 4] = 0.2
W1[363:420:6, 4] = 0.24
W1[423:480:6, 4] = 0.28
W1[483:540:6, 4] = 0.32
b1[4:5] = -0.24

# ---------- Layer 1, unit 5: P' ~ 0.04*(paddle column - 4.5) ----------
W1[540:600:6, 5] = [0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.24, 0.28, 0.32, 0.36]
b1[5:6] = -0.18

# ---------- Layer 2: gated comparators (weight 400 = 16/0.04 on X',Y',P'; gate weight 500) ----------
# unit 0: R+1  (u+ - p >= 1)
W2[0:2, 0] = [500, 500]
W2[3:6, 0] = [400, -400, -400]
b2[0:1] = -976
# unit 1: R+2  (u+ + p >= 19)
W2[0:2, 1] = [500, 500]
W2[3:6, 1] = [400, -400, 400]
b2[1:2] = -1120
# unit 2: L+1  (u+ - p <= -1)
W2[0:2, 2] = [500, 500]
W2[3:6, 2] = [-400, 400, 400]
b2[2:3] = -1040
# unit 3: L+2  (u+ + p >= 20)
W2[0:2, 3] = [500, 500]
W2[3:6, 3] = [400, -400, 400]
b2[3:4] = -1136
# unit 4: R-1  (u- - p >= 1)
W2[0, 4] = 500
W2[2, 4] = 500
W2[3:6, 4] = [400, 400, -400]
b2[4:5] = -1040
# unit 5: R-2  (u- + p <= -2)
W2[0, 5] = 500
W2[2, 5] = 500
W2[3:6, 5] = [-400, -400, -400]
b2[5:6] = -1136
# unit 6: L-1  (u- + p >= 0)
W2[0, 6] = 500
W2[2, 6] = 500
W2[3:6, 6] = [400, 400, 400]
b2[6:7] = -880
# unit 7: L-2  (u- - p >= 0)
W2[0, 7] = 500
W2[2, 7] = 500
W2[3:6, 7] = [400, 400, -400]
b2[7:8] = -1024
# unit 8: CR  (not descending and paddle <= 3 -> go right)
W2[0, 8] = -500
W2[5, 8] = -400
b2[8:9] = -516
# unit 9: CL  (not descending and paddle >= 6 -> go left)
W2[0, 9] = -500
W2[5, 9] = 400
b2[9:10] = -516

# ---------- Output layer: 0 noop, 1 left, 2 up, 3 right, 4 down, 5 fire ----------
W3[0, 3] = 10
W3[1, 3] = -10
W3[4, 3] = 10
W3[5, 3] = 10
W3[8, 3] = 10
b3[3:4] = 20
W3[2, 1] = 10
W3[3, 1] = 10
W3[6, 1] = 10
W3[7, 1] = -10
W3[9, 1] = 10
b3[1:2] = 20
b3[2:3] = -30
b3[4:5] = -30
b3[5:6] = -30
```