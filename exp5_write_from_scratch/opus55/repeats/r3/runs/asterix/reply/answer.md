# Hand-written policy network for MinAtar Asterix

## Strategy

The player never moves left or right. It stays in column 5 for the whole episode, starting there, and only chooses up, no-op or down. Left, right and fire get logit −100, so they are never sampled, and sticky actions can never repeat them. Every entity crosses the whole row, so all treasure eventually passes column 5. Survival then reduces to choosing the right row.

The design relies on one fact about the game: each row holds at most one entity (slot i is row i+1). So a row with treasure has no enemy, and a row's trail cells are never ambiguous. Each configuration of a row is "one entity at column c, moving in direction d". That lets a single threshold unit recognise exact cases from a linear sum.

Each step the policy scores three target rows (r−1, r, r+1) and picks the best. The value of a target row is:
- **Lethal:** −6.
- **Warning:** −0.9.
- **Treasure approaching** (or at column 5): +0.9, or +1.0 if staying in the current row.
- **Treasure further away in the move's direction:** +0.6 decreasing to +0.35 with row distance.
- **Stay bonus:** +0.3.
- **Edge rows:** penalty (row 1 or 8: −0.5; row 2 or 7: −0.1).
- **Sticky actions:** −0.3 if the row one further in the move's direction is lethal, since a repeated move would land there.

## Hidden layer 1 (tanh units, saturated to about ±1)

- **Units 0–7, L_r (lethal), one per row r = 1..8.** Fires when row r is deadly to occupy after this step. That is an enemy at column 5, an enemy at column 4 moving right, or an enemy at column 6 moving left. Weights: enemy at columns 4/5/6 = 10/12/10, trail at columns 3/7 = +2, trail at column 5 = −8, bias −6.
- **Units 8–15, W_r (warning).** Fires when an enemy two cells away is approaching (column 3 moving right, or column 7 moving left).
- **Units 16–23, G_r (treasure).** Fires for treasure at column 5, or treasure on either side moving toward column 5. Treasure moving away and enemy trails both stay off.
- **Units 24–26:** a 3-bit binary code of the player's row.

## Hidden layer 2 (24 gated units)

There is one unit for each (player row r, action up/stay/down). Each unit's input includes ±10·(bits) minus 29.98. This term is 0 when r is the player's row and −20 otherwise, so 7 rows' units sit at −1 and the active unit outputs tanh(V). Here V is the value of that action's target row (described above), formed linearly from the L, W and G units.

## Output layer

logit = 30·Σ h, plus a bias of 210 that cancels the seven inactive units. Each logit is therefore 30·tanh(V). This gives near-deterministic choices: lethal −30, warning about −21, neutral move 0, stay +8.7, treasure about +20.

```edits
# ================= LAYER 1 =================
# Units 0-7: L_r lethal-row detectors (row r=1..8 -> unit r-1)
W1[61:120:6, 0] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[64:120:6, 0] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[121:180:6, 1] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[124:180:6, 1] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[181:240:6, 2] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[184:240:6, 2] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[241:300:6, 3] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[244:300:6, 3] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[301:360:6, 4] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[304:360:6, 4] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[361:420:6, 5] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[364:420:6, 5] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[421:480:6, 6] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[424:480:6, 6] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
W1[481:540:6, 7] = [0, 0, 0, 0, 10, 12, 10, 0, 0, 0]
W1[484:540:6, 7] = [0, 0, 0, 2, 0, -8, 0, 2, 0, 0]
# Units 8-15: W_r warning (enemy 2 cells away, approaching)
W1[61:120:6, 8] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[64:120:6, 8] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[121:180:6, 9] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[124:180:6, 9] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[181:240:6, 10] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[184:240:6, 10] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[241:300:6, 11] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[244:300:6, 11] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[301:360:6, 12] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[304:360:6, 12] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[361:420:6, 13] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[364:420:6, 13] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[421:480:6, 14] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[424:480:6, 14] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
W1[481:540:6, 15] = [0, 0, 0, 8, 0, 0, 0, 8, 0, 0]
W1[484:540:6, 15] = [0, 0, 2, 0, -6, 0, -6, 0, 2, 0]
# Units 16-23: G_r treasure approaching column 5 (or at column 5)
W1[62:120:6, 16] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[64:120:6, 16] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[122:180:6, 17] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[124:180:6, 17] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[182:240:6, 18] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[184:240:6, 18] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[242:300:6, 19] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[244:300:6, 19] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[302:360:6, 20] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[304:360:6, 20] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[362:420:6, 21] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[364:420:6, 21] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[422:480:6, 22] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[424:480:6, 22] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
W1[482:540:6, 23] = [12, 12, 24, 30, 36, 48, 30, 24, 12, 12]
W1[484:540:6, 23] = [0, -12, -12, -24, -36, -36, -24, -12, -12, 0]
b1[0:24] = -6
# Units 24-26: binary code of player row (code = row-1)
W1[60:120:6, 24] = -4
W1[120:180:6, 24] = 4
W1[180:240:6, 24] = -4
W1[240:300:6, 24] = 4
W1[300:360:6, 24] = -4
W1[360:420:6, 24] = 4
W1[420:480:6, 24] = -4
W1[480:540:6, 24] = 4
W1[60:180:6, 25] = -4
W1[180:300:6, 25] = 4
W1[300:420:6, 25] = -4
W1[420:540:6, 25] = 4
W1[60:300:6, 26] = -4
W1[300:540:6, 26] = 4

# ================= LAYER 2 =================
# unit k = 3*(row-1) + {0 up, 1 stay, 2 down}; gate on player-row bits
W2[24, 0:24] = [-10, -10, -10, 10, 10, 10, -10, -10, -10, 10, 10, 10, -10, -10, -10, 10, 10, 10, -10, -10, -10, 10, 10, 10]
W2[25, 0:24] = [-10, -10, -10, -10, -10, -10, 10, 10, 10, 10, 10, 10, -10, -10, -10, -10, -10, -10, 10, 10, 10, 10, 10, 10]
W2[26, 0:12] = -10
W2[26, 12:24] = 10
b2[0:24] = [-35.9799, -33.1299, -31.8949, -33.4799, -32.7299, -31.9699, -32.9299, -32.6299, -32.1549, -32.5799, -32.6299, -32.3549, -32.3549, -32.6299, -32.5799, -32.1549, -32.6299, -32.9299, -31.9699, -32.7299, -33.4799, -31.8949, -33.1299, -35.9799]
# stay units
W2[0, 1] = -3
W2[8, 1] = -0.45
W2[16, 1] = 0.5
W2[1, 4] = -3
W2[9, 4] = -0.45
W2[17, 4] = 0.5
W2[2, 7] = -3
W2[10, 7] = -0.45
W2[18, 7] = 0.5
W2[3, 10] = -3
W2[11, 10] = -0.45
W2[19, 10] = 0.5
W2[4, 13] = -3
W2[12, 13] = -0.45
W2[20, 13] = 0.5
W2[5, 16] = -3
W2[13, 16] = -0.45
W2[21, 16] = 0.5
W2[6, 19] = -3
W2[14, 19] = -0.45
W2[22, 19] = 0.5
W2[7, 22] = -3
W2[15, 22] = -0.45
W2[23, 22] = 0.5
# up units (rows 2..8)
W2[0:8, 3] = [-3, 0, 0, 0, 0, 0, 0, 0]
W2[8:16, 3] = [-0.45, 0, 0, 0, 0, 0, 0, 0]
W2[16:24, 3] = [0.45, 0, 0, 0, 0, 0, 0, 0]
W2[0:8, 6] = [-0.15, -3, 0, 0, 0, 0, 0, 0]
W2[8:16, 6] = [0, -0.45, 0, 0, 0, 0, 0, 0]
W2[16:24, 6] = [0.3, 0.45, 0, 0, 0, 0, 0, 0]
W2[0:8, 9] = [0, -0.15, -3, 0, 0, 0, 0, 0]
W2[8:16, 9] = [0, 0, -0.45, 0, 0, 0, 0, 0]
W2[16:24, 9] = [0.25, 0.3, 0.45, 0, 0, 0, 0, 0]
W2[0:8, 12] = [0, 0, -0.15, -3, 0, 0, 0, 0]
W2[8:16, 12] = [0, 0, 0, -0.45, 0, 0, 0, 0]
W2[16:24, 12] = [0.225, 0.25, 0.3, 0.45, 0, 0, 0, 0]
W2[0:8, 15] = [0, 0, 0, -0.15, -3, 0, 0, 0]
W2[8:16, 15] = [0, 0, 0, 0, -0.45, 0, 0, 0]
W2[16:24, 15] = [0.2, 0.225, 0.25, 0.3, 0.45, 0, 0, 0]
W2[0:8, 18] = [0, 0, 0, 0, -0.15, -3, 0, 0]
W2[8:16, 18] = [0, 0, 0, 0, 0, -0.45, 0, 0]
W2[16:24, 18] = [0.185, 0.2, 0.225, 0.25, 0.3, 0.45, 0, 0]
W2[0:8, 21] = [0, 0, 0, 0, 0, -0.15, -3, 0]
W2[8:16, 21] = [0, 0, 0, 0, 0, 0, -0.45, 0]
W2[16:24, 21] = [0.175, 0.185, 0.2, 0.225, 0.25, 0.3, 0.45, 0]
# down units (rows 1..7)
W2[0:8, 2] = [0, -3, -0.15, 0, 0, 0, 0, 0]
W2[8:16, 2] = [0, -0.45, 0, 0, 0, 0, 0, 0]
W2[16:24, 2] = [0, 0.45, 0.3, 0.25, 0.225, 0.2, 0.185, 0.175]
W2[0:8, 5] = [0, 0, -3, -0.15, 0, 0, 0, 0]
W2[8:16, 5] = [0, 0, -0.45, 0, 0, 0, 0, 0]
W2[16:24, 5] = [0, 0, 0.45, 0.3, 0.25, 0.225, 0.2, 0.185]
W2[0:8, 8] = [0, 0, 0, -3, -0.15, 0, 0, 0]
W2[8:16, 8] = [0, 0, 0, -0.45, 0, 0, 0, 0]
W2[16:24, 8] = [0, 0, 0, 0.45, 0.3, 0.25, 0.225, 0.2]
W2[0:8, 11] = [0, 0, 0, 0, -3, -0.15, 0, 0]
W2[8:16, 11] = [0, 0, 0, 0, -0.45, 0, 0, 0]
W2[16:24, 11] = [0, 0, 0, 0, 0.45, 0.3, 0.25, 0.225]
W2[0:8, 14] = [0, 0, 0, 0, 0, -3, -0.15, 0]
W2[8:16, 14] = [0, 0, 0, 0, 0, -0.45, 0, 0]
W2[16:24, 14] = [0, 0, 0, 0, 0, 0.45, 0.3, 0.25]
W2[0:8, 17] = [0, 0, 0, 0, 0, 0, -3, -0.15]
W2[8:16, 17] = [0, 0, 0, 0, 0, 0, -0.45, 0]
W2[16:24, 17] = [0, 0, 0, 0, 0, 0, 0.45, 0.3]
W2[0:8, 20] = [0, 0, 0, 0, 0, 0, 0, -3]
W2[8:16, 20] = [0, 0, 0, 0, 0, 0, 0, -0.45]
W2[16:24, 20] = [0, 0, 0, 0, 0, 0, 0, 0.45]

# ================= OUTPUT =================
W3[0:24:3, 2] = 30
W3[1:24:3, 0] = 30
W3[2:24:3, 4] = 30
b3[0:6] = [210, -100, 210, -100, 210, -100]
```