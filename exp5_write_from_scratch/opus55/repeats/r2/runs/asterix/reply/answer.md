## Design

**Strategy: stay in column 5 and dodge vertically.** The player starts at column 5. The policy never chooses left or right, so it always stays in column 5. This means every danger and gold feature can be measured relative to that one fixed column. Each row holds at most one entity, and its trail tells which way it moves. That makes "how soon does something reach column 5 in row r" a purely linear function of row r's cells. I solved a small linear system so that one weighted sum gives a chosen value for each (column, direction) of an approaching entity, and exactly 0 for an entity that is moving away.

**Layer 1 (32 units)**
- **Units 0–7, P_r:** the player is in row r (any column), outputting ±1.
- **Units 8–15, D_r:** graded danger of standing at (r,5) after this step:
  - lethal: an enemy at column 5, or 1 cell away and approaching;
  - medium: 2 cells away;
  - small: 3 cells away;
  - tiny: 4–5 cells away;
  - safe: no enemy, or the enemy is moving away.
- **Units 16–23, G_r:** row r has gold that is still approaching column 5, or is at column 5.
- **Units 24–31, NL_r:** row r will probably be lethal on the next step (enemy at distance ≤ 2 or at column 5). This covers sticky actions: after a move, a repeated move would land two rows away.

**Layer 2 (22 units used)**
- There is one gated unit per (player row, action): stay in rows 1–8, up from rows 2–8, down from rows 1–7.
- A gate of weight +6 on P_r saturates each unit at −1 unless the player is in row r. When the gate is open, the unit computes a value for the target row:
  - −2·D(target) + 0.39·G(target);
  - plus a pull toward gold further away in the same direction (weights decay with distance);
  - minus 0.325·NL for the row two away (sticky-repeat risk);
  - plus a small bonus for staying (needless moves are risky with sticky actions);
  - minus a penalty for the edge rows 1 and 8.
- The closed units always contribute exactly −1 × 7 to each logit, which the output bias cancels.

**Output layer**
- Logits are 12 × (the open unit's value).
- "Up" in row 1 and "down" in row 8 reuse the stay unit, since those moves do nothing.
- Left, right and fire get −40, so they are never chosen.
- Resulting ordering of logits: gold about +9 to +10, safe stay +6.5, safe move +3.6, small danger about +2 (stay) or −1.7 (move), medium about −3.4 (stay) or −6.3 (move), lethal −12.

```edits
# ===== Layer 1 =====
# units 0-7: player in row r (r=1..8)
W1[60:120:6, 0] = 10
W1[120:180:6, 1] = 10
W1[180:240:6, 2] = 10
W1[240:300:6, 3] = 10
W1[300:360:6, 4] = 10
W1[360:420:6, 5] = 10
W1[420:480:6, 6] = 10
W1[480:540:6, 7] = 10
b1[0:8] = -5
# units 8-15: D_r danger at (r,5)  (enemy ch1, trail ch4)
W1[61:120:6, 8] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[64:120:6, 8] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[121:180:6, 9] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[124:180:6, 9] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[181:240:6, 10] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[184:240:6, 10] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[241:300:6, 11] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[244:300:6, 11] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[301:360:6, 12] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[304:360:6, 12] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[361:420:6, 13] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[364:420:6, 13] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[421:480:6, 14] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[424:480:6, 14] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
W1[481:540:6, 15] = [0.5, 0.8, 2.0, 2.7, 8.0, 8.7, 8.0, 2.7, 2.0, 0.8]
W1[484:540:6, 15] = [0, -0.5, -0.8, -2.0, -2.7, -8.0, -2.7, -2.0, -0.8, -0.5]
b1[8:16] = -2.5
# units 16-23: G_r approaching gold in row r (gold ch2, trail ch4)
W1[62:120:6, 16] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[64:120:6, 16] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[122:180:6, 17] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[124:180:6, 17] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[182:240:6, 18] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[184:240:6, 18] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[242:300:6, 19] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[244:300:6, 19] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[302:360:6, 20] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[304:360:6, 20] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[362:420:6, 21] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[364:420:6, 21] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[422:480:6, 22] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[424:480:6, 22] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
W1[482:540:6, 23] = [4, 4, 8, 8, 12, 12, 12, 8, 8, 4]
W1[484:540:6, 23] = [0, -4, -4, -8, -8, -12, -8, -8, -4, -4]
b1[16:24] = -3
# units 24-31: NL_r row r lethal next step (enemy at col5 or approaching within 2)
W1[61:120:6, 24] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[64:120:6, 24] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[121:180:6, 25] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[124:180:6, 25] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[181:240:6, 26] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[184:240:6, 26] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[241:300:6, 27] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[244:300:6, 27] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[301:360:6, 28] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[304:360:6, 28] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[361:420:6, 29] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[364:420:6, 29] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[421:480:6, 30] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[424:480:6, 30] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
W1[481:540:6, 31] = [0, 0, 0, 6, 6, 12, 6, 6, 0, 0]
W1[484:540:6, 31] = [0, 0, 0, 0, -6, -6, -6, 0, 0, 0]
b1[24:32] = -3

# ===== Layer 2 =====
# Stay units S_r (units 0-7)
W2[0, 0] = 6
W2[8, 0] = -2
W2[16, 0] = 0.39
W2[1, 1] = 6
W2[9, 1] = -2
W2[17, 1] = 0.39
W2[2, 2] = 6
W2[10, 2] = -2
W2[18, 2] = 0.39
W2[3, 3] = 6
W2[11, 3] = -2
W2[19, 3] = 0.39
W2[4, 4] = 6
W2[12, 4] = -2
W2[20, 4] = 0.39
W2[5, 5] = 6
W2[13, 5] = -2
W2[21, 5] = 0.39
W2[6, 6] = 6
W2[14, 6] = -2
W2[22, 6] = 0.39
W2[7, 7] = 6
W2[15, 7] = -2
W2[23, 7] = 0.39
# Up units U_r, r=2..8 (units 8-14), target row r-1
W2[1, 8] = 6
W2[8, 8] = -2
W2[16, 8] = 0.39
W2[2, 9] = 6
W2[9, 9] = -2
W2[16:18, 9] = [0.25, 0.39]
W2[24, 9] = -0.325
W2[3, 10] = 6
W2[10, 10] = -2
W2[16:19, 10] = [0.22, 0.25, 0.39]
W2[25, 10] = -0.325
W2[4, 11] = 6
W2[11, 11] = -2
W2[16:20, 11] = [0.19, 0.22, 0.25, 0.39]
W2[26, 11] = -0.325
W2[5, 12] = 6
W2[12, 12] = -2
W2[16:21, 12] = [0.16, 0.19, 0.22, 0.25, 0.39]
W2[27, 12] = -0.325
W2[6, 13] = 6
W2[13, 13] = -2
W2[16:22, 13] = [0.13, 0.16, 0.19, 0.22, 0.25, 0.39]
W2[28, 13] = -0.325
W2[7, 14] = 6
W2[14, 14] = -2
W2[16:23, 14] = [0.10, 0.13, 0.16, 0.19, 0.22, 0.25, 0.39]
W2[29, 14] = -0.325
# Down units Dn_r, r=1..7 (units 15-21), target row r+1
W2[0, 15] = 6
W2[9, 15] = -2
W2[17:24, 15] = [0.39, 0.25, 0.22, 0.19, 0.16, 0.13, 0.10]
W2[26, 15] = -0.325
W2[1, 16] = 6
W2[10, 16] = -2
W2[18:24, 16] = [0.39, 0.25, 0.22, 0.19, 0.16, 0.13]
W2[27, 16] = -0.325
W2[2, 17] = 6
W2[11, 17] = -2
W2[19:24, 17] = [0.39, 0.25, 0.22, 0.19, 0.16]
W2[28, 17] = -0.325
W2[3, 18] = 6
W2[12, 18] = -2
W2[20:24, 18] = [0.39, 0.25, 0.22, 0.19]
W2[29, 18] = -0.325
W2[4, 19] = 6
W2[13, 19] = -2
W2[21:24, 19] = [0.39, 0.25, 0.22]
W2[30, 19] = -0.325
W2[5, 20] = 6
W2[14, 20] = -2
W2[22:24, 20] = [0.39, 0.25]
W2[31, 20] = -0.325
W2[6, 21] = 6
W2[15, 21] = -2
W2[23, 21] = 0.39
b2[0:8] = [-7.475, -7.025, -6.975, -6.975, -6.975, -6.975, -7.025, -7.475]
b2[8:15] = [-7.775, -7.4, -7.13, -6.94, -6.78, -6.65, -6.6]
b2[15:22] = [-6.6, -6.65, -6.78, -6.94, -7.13, -7.4, -7.775]

# ===== Output =====
W3[0:8, 0] = 12
W3[8:15, 2] = 12
W3[0, 2] = 12
W3[15:22, 4] = 12
W3[7, 4] = 12
b3[0:6] = [84, -40, 84, -40, 84, -40]
```