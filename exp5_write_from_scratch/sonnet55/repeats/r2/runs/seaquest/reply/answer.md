**Design**

The policy is a row-tracking hunter. Targets are everything in the reward channel (fish, enemy subs and divers). The net moves to a target's row, turns toward it and fires. Divers are picked up when the sub runs into them.

Layer 1 (32 units, saturated near ±1):
- Units 0-5 (`Up_r`, sub in row r = 3..8): sub is in row r and a target is in rows 2..r-1, so it should climb.
- Units 6-12 (`Dn_r`, r = 1..7): sub is in row r and a target is in a deeper row.
- Units 13-20 (`Same_r`, r = 1..8): sub and a target share row r.
- Units 21-28 (`O_r`): signed horizontal offset, target column minus sub mid-column, within row r.
- Unit 29: ascend flag. A diver is on board (diver gauge cell at column 8) and oxygen is below 60 (oxygen gauge cell at column 2 is off).
- Unit 30: sub is on the surface row.
- Unit 31 is unused.

Layer 2:
- Units 0-4 are pooled flags: up, down, same-row, ascend, top.
- Units 5-12 (`RIGHT_r`) fire when `Same_r` is on and the offset is positive.
- Units 13-20 (`LEFT_r`) fire when `Same_r` is on and the offset is negative.

Output logits:
- Up: climb when a target is above. Suppress it in the same row. Climb strongly when ascending. Otherwise it is strongly negative, so the sub never surfaces by accident with no diver.
- Down: descend when a target is below, and strongly from the surface row. It has a mild default drift when idle.
- Left/right: step toward a same-row target. This sets the sub's facing and lets it reach divers.
- Fire: strongly favored when a target is in the sub's row, mildly otherwise.

I could not run or test this, so the biases and gains were checked only by hand.

```edits
# ---------- layer 1 biases ----------
b1[0:13] = -26
b1[13:21] = -15
b1[29] = -2.5
b1[30] = -4
# ---------- Up_r units (j = r-3), sub row r = 3..8, targets in rows 2..r-1 ----------
W1[180:240:6, 0] = 12
W1[122:180:6, 0] = 4
W1[240:300:6, 1] = 12
W1[122:240:6, 1] = 4
W1[300:360:6, 2] = 12
W1[122:300:6, 2] = 4
W1[360:420:6, 3] = 12
W1[122:360:6, 3] = 4
W1[420:480:6, 4] = 12
W1[122:420:6, 4] = 4
W1[480:540:6, 5] = 12
W1[122:480:6, 5] = 4
# ---------- Dn_r units (j = r+5), sub row r = 1..7, targets in rows r+1..8 ----------
W1[60:120:6, 6] = 12
W1[122:540:6, 6] = 4
W1[120:180:6, 7] = 12
W1[182:540:6, 7] = 4
W1[180:240:6, 8] = 12
W1[242:540:6, 8] = 4
W1[240:300:6, 9] = 12
W1[302:540:6, 9] = 4
W1[300:360:6, 10] = 12
W1[362:540:6, 10] = 4
W1[360:420:6, 11] = 12
W1[422:540:6, 11] = 4
W1[420:480:6, 12] = 12
W1[482:540:6, 12] = 4
# ---------- Same_r units (j = r+12), sub and target both in row r ----------
W1[60:120:6, 13] = 6
W1[62:120:6, 13] = 6
W1[120:180:6, 14] = 6
W1[122:180:6, 14] = 6
W1[180:240:6, 15] = 6
W1[182:240:6, 15] = 6
W1[240:300:6, 16] = 6
W1[242:300:6, 16] = 6
W1[300:360:6, 17] = 6
W1[302:360:6, 17] = 6
W1[360:420:6, 18] = 6
W1[362:420:6, 18] = 6
W1[420:480:6, 19] = 6
W1[422:480:6, 19] = 6
W1[480:540:6, 20] = 6
W1[482:540:6, 20] = 6
# ---------- O_r units (j = r+20): target column minus sub mid-column in row r ----------
W1[62:120:6, 21] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[60:120:6, 21] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[122:180:6, 22] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[120:180:6, 22] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[182:240:6, 23] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[180:240:6, 23] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[242:300:6, 24] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[240:300:6, 24] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[302:360:6, 25] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[300:360:6, 25] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[362:420:6, 26] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[360:420:6, 26] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[422:480:6, 27] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[420:480:6, 27] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
W1[482:540:6, 28] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
W1[480:540:6, 28] = [0, -0.5, -1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5]
# ---------- ascend flag: diver gauge col 8 on, oxygen gauge col 2 off ----------
W1[593, 29] = 5
W1[557, 29] = -5
# ---------- sub on surface row ----------
W1[0:60:6, 30] = 4
# ---------- layer 2 pooled flags ----------
W2[0:6, 0] = 2.5
b2[0] = 12.5
W2[6:13, 1] = 2.5
b2[1] = 15
W2[13:21, 2] = 2.5
b2[2] = 17.5
W2[29, 3] = 2
W2[30, 4] = 2
# ---------- RIGHT_r units (k = r+4): same row and target to the right ----------
b2[5:21] = -3.5
W2[21, 5] = 3
W2[13, 5] = 3
W2[22, 6] = 3
W2[14, 6] = 3
W2[23, 7] = 3
W2[15, 7] = 3
W2[24, 8] = 3
W2[16, 8] = 3
W2[25, 9] = 3
W2[17, 9] = 3
W2[26, 10] = 3
W2[18, 10] = 3
W2[27, 11] = 3
W2[19, 11] = 3
W2[28, 12] = 3
W2[20, 12] = 3
# ---------- LEFT_r units (k = r+12): same row and target to the left ----------
W2[21, 13] = -3
W2[13, 13] = 3
W2[22, 14] = -3
W2[14, 14] = 3
W2[23, 15] = -3
W2[15, 15] = 3
W2[24, 16] = -3
W2[16, 16] = 3
W2[25, 17] = -3
W2[17, 17] = 3
W2[26, 18] = -3
W2[18, 18] = 3
W2[27, 19] = -3
W2[19, 19] = 3
W2[28, 20] = -3
W2[20, 20] = 3
# ---------- output logits: 0 noop, 1 left, 2 up, 3 right, 4 down, 5 fire ----------
W3[13:21, 1] = 3
b3[1] = 24
W3[0, 2] = 5
W3[2, 2] = -3
W3[3, 2] = 12
b3[2] = 8
W3[5:13, 3] = 3
b3[3] = 24
W3[1, 4] = 2.5
W3[2, 4] = -3
W3[3, 4] = -6
W3[4, 4] = 4
b3[4] = -2
W3[2, 5] = 3
b3[5] = 3.5
```