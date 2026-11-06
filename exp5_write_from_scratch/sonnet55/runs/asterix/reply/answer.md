## Design

**Strategy: an elevator in column 5.** The player starts at column 5 and the network never chooses left or right (their logits are pushed far down). It only moves up or down, and gold collection works like this:

- Every entity crosses column 5, so each treasure eventually arrives there.
- Each row holds at most one entity. A row with approaching treasure therefore has no enemy in it, and waiting there is safe.
- The player is fast relative to the entities, so it can change rows quickly.

**Layer 1 (24 of 32 units used, the rest stay 0):**
- Units 0-7, `Y_k`: "player is in row k" (weights 6 on the player channel across row k).
- Units 8-15, `G_r`: "treasure in row r is moving toward column 5 or sits on it". The pre-activation is `4(|trail_col-5| - |gold_col-5|)-0`. The trail cell lies farther from column 5 than the treasure exactly when the treasure is approaching.
- Units 16-23, `TH_r`: the same test on the enemy channel, restricted to enemies within 2 columns of column 5. These are the rows that are dangerous to enter or stay in.

**Layer 2 (28 units, each gated by `Y_k` with a large weight so only the player's row is active):**
- `seek_up_k` / `seek_down_k`: move toward the nearer treasure row. Gold weights decay with row distance. The unit is vetoed if the player's own row has treasure (stay and wait), if its own row is threatened, or if the target row is threatened (blocked).
- `flee_up_k` / `flee_down_k`: fire when the player's row is threatened and the neighbouring row is free. If both neighbours are blocked, both fire, so the player moves anyway.
- Rows 1 and 8 have no up or down units respectively, because clamped moves do nothing.

**Layer 3:**
- Logit up is 8 times the sum of the up units, plus 104. This gives about +8 when an up unit is on and -8 otherwise.
- Down works the same way.
- No-op sits at 0, and left, right and fire sit at -30. The default is therefore to wait.

```edits
# ---------- Layer 1: player row indicators Y_k (units 0..7) ----------
W1[60:120:6, 0] = 6
W1[120:180:6, 1] = 6
W1[180:240:6, 2] = 6
W1[240:300:6, 3] = 6
W1[300:360:6, 4] = 6
W1[360:420:6, 5] = 6
W1[420:480:6, 6] = 6
W1[480:540:6, 7] = 6
# ---------- Layer 1: approaching gold per row (units 8..15) ----------
W1[62:120:6, 8] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[64:120:6, 8] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[122:180:6, 9] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[124:180:6, 9] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[182:240:6, 10] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[184:240:6, 10] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[242:300:6, 11] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[244:300:6, 11] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[302:360:6, 12] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[304:360:6, 12] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[362:420:6, 13] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[364:420:6, 13] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[422:480:6, 14] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[424:480:6, 14] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[482:540:6, 15] = [4, 8, 12, 16, 20, 24, 20, 16, 12, 8]
W1[484:540:6, 15] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
# ---------- Layer 1: approaching enemy within 2 columns of col 5 (units 16..23) ----------
W1[61:120:6, 16] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[64:120:6, 16] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[121:180:6, 17] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[124:180:6, 17] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[181:240:6, 18] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[184:240:6, 18] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[241:300:6, 19] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[244:300:6, 19] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[301:360:6, 20] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[304:360:6, 20] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[361:420:6, 21] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[364:420:6, 21] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[421:480:6, 22] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[424:480:6, 22] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
W1[481:540:6, 23] = [-4, 0, 4, 16, 20, 24, 20, 16, 4, 0]
W1[484:540:6, 23] = [20, 16, 12, 8, 4, 0, 4, 8, 12, 16]
b1[8:24] = -24
# ---------- Layer 2: seek_up_k for k=2..8 (units 0..6) ----------
W2[1, 0] = 200
W2[8:16, 0] = [9, -60, -9, -8, -7, -6, -5, -4]
W2[16:18, 0] = [-50, -60]
W2[2, 1] = 200
W2[8:16, 1] = [8, 9, -60, -9, -8, -7, -6, -5]
W2[17:19, 1] = [-50, -60]
W2[3, 2] = 200
W2[8:16, 2] = [7, 8, 9, -60, -9, -8, -7, -6]
W2[18:20, 2] = [-50, -60]
W2[4, 3] = 200
W2[8:16, 3] = [6, 7, 8, 9, -60, -9, -8, -7]
W2[19:21, 3] = [-50, -60]
W2[5, 4] = 200
W2[8:16, 4] = [5, 6, 7, 8, 9, -60, -9, -8]
W2[20:22, 4] = [-50, -60]
W2[6, 5] = 200
W2[8:16, 5] = [4, 5, 6, 7, 8, 9, -60, -9]
W2[21:23, 5] = [-50, -60]
W2[7, 6] = 200
W2[8:16, 6] = [3, 4, 5, 6, 7, 8, 9, -60]
W2[22:24, 6] = [-50, -60]
# ---------- Layer 2: seek_down_k for k=1..7 (units 7..13) ----------
W2[0, 7] = 200
W2[8:16, 7] = [-60, 9, 8, 7, 6, 5, 4, 3]
W2[16:18, 7] = [-60, -50]
W2[1, 8] = 200
W2[8:16, 8] = [-9, -60, 9, 8, 7, 6, 5, 4]
W2[17:19, 8] = [-60, -50]
W2[2, 9] = 200
W2[8:16, 9] = [-8, -9, -60, 9, 8, 7, 6, 5]
W2[18:20, 9] = [-60, -50]
W2[3, 10] = 200
W2[8:16, 10] = [-7, -8, -9, -60, 9, 8, 7, 6]
W2[19:21, 10] = [-60, -50]
W2[4, 11] = 200
W2[8:16, 11] = [-6, -7, -8, -9, -60, 9, 8, 7]
W2[20:22, 11] = [-60, -50]
W2[5, 12] = 200
W2[8:16, 12] = [-5, -6, -7, -8, -9, -60, 9, 8]
W2[21:23, 12] = [-60, -50]
W2[6, 13] = 200
W2[8:16, 13] = [-4, -5, -6, -7, -8, -9, -60, 9]
W2[22:24, 13] = [-60, -50]
# ---------- Layer 2: flee_up_k for k=2..8 (units 14..20) ----------
W2[1, 14] = 100
W2[16:19, 14] = [-6, 10, 5]
W2[2, 15] = 100
W2[17:20, 15] = [-6, 10, 5]
W2[3, 16] = 100
W2[18:21, 16] = [-6, 10, 5]
W2[4, 17] = 100
W2[19:22, 17] = [-6, 10, 5]
W2[5, 18] = 100
W2[20:23, 18] = [-6, 10, 5]
W2[6, 19] = 100
W2[21:24, 19] = [-6, 10, 5]
W2[7, 20] = 100
W2[22:24, 20] = [-6, 10]
# ---------- Layer 2: flee_down_k for k=1..7 (units 21..27) ----------
W2[0, 21] = 100
W2[16:18, 21] = [10, -6]
W2[1, 22] = 100
W2[16:19, 22] = [5, 10, -6]
W2[2, 23] = 100
W2[17:20, 23] = [5, 10, -6]
W2[3, 24] = 100
W2[18:21, 24] = [5, 10, -6]
W2[4, 25] = 100
W2[19:22, 25] = [5, 10, -6]
W2[5, 26] = 100
W2[20:23, 26] = [5, 10, -6]
W2[6, 27] = 100
W2[21:24, 27] = [5, 10, -6]
# ---------- Layer 2 biases ----------
b2[0:7] = [-401, -389, -377, -365, -353, -341, -329]
b2[7:14] = [-329, -341, -353, -365, -377, -389, -401]
b2[14:20] = -105
b2[20] = -100
b2[21] = -100
b2[22:28] = -105
# ---------- Layer 3: outputs ----------
W3[0:7, 2] = 8
W3[14:21, 2] = 8
W3[7:14, 4] = 8
W3[21:28, 4] = 8
b3[0:6] = [0, -30, 104, -30, 104, -30]
```