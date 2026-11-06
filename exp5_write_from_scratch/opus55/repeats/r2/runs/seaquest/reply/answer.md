**Design.** The policy uses a fixed home position: front cell at column 8, facing left. From there every enemy and diver to the left can be shot. Enemies that spawn at column 9 behind the sub get about 5 steps of warning and must be dodged vertically. Firing is the default action. Vertical moves seek targets, dodge danger, and handle surfacing.

**Layer 1 (24 units used, 8 left at zero)**
- **Units 0–7, "up" desirability for rows 1–8.** Each unit is gated by the player channel in its own row (weight 40, large negative bias). It sits at exactly −1 unless the sub is in that row, so only one unit per family is ever active. The active unit computes a linear score:
  - danger in the sub's own row (enemy at column 9, enemy bullets at columns 5–7) pushes toward moving;
  - targets in the own row (enemies, or divers that will reach the sub) push toward staying;
  - the row above adds an "entry value": a large penalty for enemies or bullets at columns 7–9, a bonus for targets;
  - rows further above add decaying attraction to targets.
  - Gauge terms add +6 when oxygen < 40 and +12 when oxygen < 20 (surfacing).
  - Unit 1 (row 2) refuses to enter row 1 unless a diver is on board, because a sticky repeat of "up" there would end the episode.
  - Unit 0 (row 1) fires only when surfacing is allowed: oxygen < 40 with a diver on board, or oxygen < 20 as a last resort.
- **Units 8–14, the same "down" family for rows 1–7.** It is suppressed when oxygen is low, with a slight drift toward the middle rows when idle.
- **Unit 15, XR:** the sub occupies a column ≤ 7, so press right.
- **Units 16–20, XL:** detect "front at column 9 facing right" using the back-cell trail, one unit per row pair, so press left.
- **Unit 21, SURF:** (diver on board and oxygen < 40) or oxygen < 20.
- **Unit 22:** the sub is in row 1. **Unit 23:** the sub is at the surface.

**Layer 2**
- Hup and Hdn: sum each family (the inactive units add a known constant, removed by the bias).
- Hxr and Hxl: pass the alignment signals through.
- Hnoup: in row 1 and not surfacing, which strongly blocks "up".
- Hrow0dive: at the surface and aligned, so dive.

**Logits:** fire is the baseline at 3. Up and down are 3 ± 8. Left and right are about 8 when needed. No-op is −10.

```edits
# ---------- U family (up desirability), units 0..7 = rows 1..8 ----------
W1[60:120:6, 0] = 40
W1[593, 0] = 6
W1[551, 0] = -6
W1[545, 0] = -9
b1[0] = -74
# U row2 (unit 1)
W1[120:180:6, 1] = 40
W1[121:180:6, 1] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[122:180:6, 1] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[61:120:6, 1] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[62:120:6, 1] = [4,4,4,4,4,5,5,4,3,2]
W1[593, 1] = 12
W1[581, 1] = -12
W1[551, 1] = -18
W1[545, 1] = -6
b1[1] = -69.2
# U row3 (unit 2)
W1[180:240:6, 2] = 40
W1[181:240:6, 2] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[182:240:6, 2] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[121:180:6, 2] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[122:180:6, 2] = [4,4,4,4,4,5,5,4,3,2]
W1[61:120:6, 2] = -0.7
W1[62:120:6, 2] = 2.5
# U row4 (unit 3)
W1[240:300:6, 3] = 40
W1[241:300:6, 3] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[242:300:6, 3] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[181:240:6, 3] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[182:240:6, 3] = [4,4,4,4,4,5,5,4,3,2]
W1[121:180:6, 3] = -0.7
W1[122:180:6, 3] = 2.5
W1[61:120:6, 3] = -0.5
W1[62:120:6, 3] = 1.8
# U row5 (unit 4)
W1[300:360:6, 4] = 40
W1[301:360:6, 4] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[302:360:6, 4] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[241:300:6, 4] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[242:300:6, 4] = [4,4,4,4,4,5,5,4,3,2]
W1[181:240:6, 4] = -0.7
W1[182:240:6, 4] = 2.5
W1[61:180:6, 4] = -0.5
W1[62:180:6, 4] = 1.8
# U row6 (unit 5)
W1[360:420:6, 5] = 40
W1[361:420:6, 5] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[362:420:6, 5] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[301:360:6, 5] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[302:360:6, 5] = [4,4,4,4,4,5,5,4,3,2]
W1[241:300:6, 5] = -0.7
W1[242:300:6, 5] = 2.5
W1[61:240:6, 5] = -0.5
W1[62:240:6, 5] = 1.8
# U row7 (unit 6)
W1[420:480:6, 6] = 40
W1[421:480:6, 6] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[422:480:6, 6] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[361:420:6, 6] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[362:420:6, 6] = [4,4,4,4,4,5,5,4,3,2]
W1[301:360:6, 6] = -0.7
W1[302:360:6, 6] = 2.5
W1[61:300:6, 6] = -0.5
W1[62:300:6, 6] = 1.8
# U row8 (unit 7)
W1[480:540:6, 7] = 40
W1[481:540:6, 7] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[482:540:6, 7] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[421:480:6, 7] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[422:480:6, 7] = [4,4,4,4,4,5,5,4,3,2]
W1[361:420:6, 7] = -0.7
W1[362:420:6, 7] = 2.5
W1[61:360:6, 7] = -0.5
W1[62:360:6, 7] = 1.8
# U gauge (oxygen<40 / <20 boost) and biases
W1[551, 2:8] = -6
W1[545, 2:8] = -6
b1[2:6] = -69.2
b1[6] = -68
b1[7] = -67.5
# ---------- Dn family (down desirability), units 8..14 = rows 1..7 ----------
W1[60:120:6, 8] = 40
W1[61:120:6, 8] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[62:120:6, 8] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[121:180:6, 8] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[122:180:6, 8] = [4,4,4,4,4,5,5,4,3,2]
W1[181:240:6, 8] = -0.7
W1[182:240:6, 8] = 2.5
W1[241:540:6, 8] = -0.5
W1[242:540:6, 8] = 1.8
# Dn row2 (unit 9)
W1[120:180:6, 9] = 40
W1[121:180:6, 9] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[122:180:6, 9] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[181:240:6, 9] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[182:240:6, 9] = [4,4,4,4,4,5,5,4,3,2]
W1[241:300:6, 9] = -0.7
W1[242:300:6, 9] = 2.5
W1[301:540:6, 9] = -0.5
W1[302:540:6, 9] = 1.8
# Dn row3 (unit 10)
W1[180:240:6, 10] = 40
W1[181:240:6, 10] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[182:240:6, 10] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[241:300:6, 10] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[242:300:6, 10] = [4,4,4,4,4,5,5,4,3,2]
W1[301:360:6, 10] = -0.7
W1[302:360:6, 10] = 2.5
W1[361:540:6, 10] = -0.5
W1[362:540:6, 10] = 1.8
# Dn row4 (unit 11)
W1[240:300:6, 11] = 40
W1[241:300:6, 11] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[242:300:6, 11] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[301:360:6, 11] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[302:360:6, 11] = [4,4,4,4,4,5,5,4,3,2]
W1[361:420:6, 11] = -0.7
W1[362:420:6, 11] = 2.5
W1[421:540:6, 11] = -0.5
W1[422:540:6, 11] = 1.8
# Dn row5 (unit 12)
W1[300:360:6, 12] = 40
W1[301:360:6, 12] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[302:360:6, 12] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[361:420:6, 12] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[362:420:6, 12] = [4,4,4,4,4,5,5,4,3,2]
W1[421:480:6, 12] = -0.7
W1[422:480:6, 12] = 2.5
W1[481:540:6, 12] = -0.5
W1[482:540:6, 12] = 1.8
# Dn row6 (unit 13)
W1[360:420:6, 13] = 40
W1[361:420:6, 13] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[362:420:6, 13] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[421:480:6, 13] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[422:480:6, 13] = [4,4,4,4,4,5,5,4,3,2]
W1[481:540:6, 13] = -0.7
W1[482:540:6, 13] = 2.5
# Dn row7 (unit 14)
W1[420:480:6, 14] = 40
W1[421:480:6, 14] = [-1,-1,-1,-1,-1,5,5,8,0,11]
W1[422:480:6, 14] = [-3,-3,-3,-3,-3,-8,-8,-8,0,-2]
W1[481:540:6, 14] = [-1,-1,-1,-1,-1,-2.5,-2.5,-8,-15,-10]
W1[482:540:6, 14] = [4,4,4,4,4,5,5,4,3,2]
# Dn gauge (no down when oxygen<40) and biases (drift to middle rows)
W1[551, 8:15] = 6
b1[8] = -85
b1[9] = -85.5
b1[10] = -86
b1[11:15] = -87.2
# ---------- XR: sub occupies a column <= 7 -> press right ----------
W1[0:600:6, 15] = 4
W1[48:600:60, 15] = 0
W1[54:600:60, 15] = 0
b1[15] = -2
# ---------- XL: front at col 9 facing right (back at col 8), row-group gated ----------
W1[54, 16] = 8
W1[52, 16] = 4
W1[58, 16] = -4
W1[114:175:60, 17] = 8
W1[112:173:60, 17] = 4
W1[118:179:60, 17] = -4
W1[234:295:60, 18] = 8
W1[232:293:60, 18] = 4
W1[238:299:60, 18] = -4
W1[354:415:60, 19] = 8
W1[352:413:60, 19] = 4
W1[358:419:60, 19] = -4
W1[474:535:60, 20] = 8
W1[472:533:60, 20] = 4
W1[478:539:60, 20] = -4
b1[16:21] = -10
# ---------- SURF: (diver aboard and oxygen<40) or oxygen<20 ----------
W1[593, 21] = 6
W1[551, 21] = -6
W1[545, 21] = -9
b1[21] = 6
# ---------- row 1 / row 0 indicators ----------
W1[60:120:6, 22] = 4
b1[22] = -4
W1[0:60:6, 23] = 4
b1[23] = -4
# ---------- layer 2 ----------
W2[0:8, 0] = 2
b2[0] = 14
W2[8:15, 1] = 2
b2[1] = 12
W2[15, 2] = 2
W2[16:21, 3] = 3
b2[3] = 12
W2[22, 4] = 3
W2[21, 4] = -3
b2[4] = -3
W2[23, 5] = 3
W2[15, 5] = -3
W2[16, 5] = -3
b2[5] = -6
# ---------- output: 0 noop, 1 L, 2 U, 3 R, 4 D, 5 F ----------
W3[3, 1] = 6.5
W3[0, 2] = 8
W3[4, 2] = -12
W3[2, 3] = 6.5
W3[1, 4] = 8
W3[5, 4] = 8
b3[0:6] = [-10, 1.5, -9, 1.5, 11, 3]
```