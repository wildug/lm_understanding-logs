## Design

The network is a reactive "sentinel" policy. It parks the submarine at column 8 facing left, so every target is in front of it, and slides it up and down to line up with targets. I haven't run anything, so none of this is tested.

**Setup (row 0, safe).**
- Hidden units detect "sub occupies column 9" and "sub back cell at column 9" (the sub's cell in the player channel plus the same cell in the trail channel).
- If the sub is not at column 9, it presses right. If it is at column 9 facing right, it presses left once.
- It ends at x=8 facing left. After that no left or right action is ever favoured.

**Layer 1 (31 of 32 units).** Each unit is a row-gated threshold: it only fires when the sub is in row r.
- `Up_r` (r=3..8): sub in row r and a target in rows 2..r-1.
- `Dn_r` (r=0..7): sub in row r and a target in rows below it.
- Target weights: an enemy counts +8 and a diver +24. Enemy bullets count -16, and enemies at columns 8-9 count negative. So rows containing bullets or a fresh enemy at the spawn column are not chased. Row 1 is ignored so the sub never drifts to row 0 without a diver, which would end the episode.
- `Same_r` (r=2..8): sub in row r and an enemy at columns 0-7, or a diver at columns 8-9. This means "stay and fire".
- `Dodge_r` (r=2..8): sub in row r and an enemy bullet in the row, or an enemy at columns 8-9 (a fresh spawn right behind the sub).
- `Surf`: diver gauge cell on and oxygen cell 2 off (oxygen below 60).
- `A` and `B`: the two setup detectors.

**Layer 2.**
- ORs over the row units: `same_any`, `up_any`, `dn_only` (down only if nothing is above), `dodge_up` (rows 5-8), `dodge_down` (rows 2-4).
- Pass-through for `Surf` and `A`.
- `A and not B`, which triggers the left press.

**Output logits.**

| Condition | Effect |
|---|---|
| Idle | fire 1, noop 0, up and down -8, left and right -10 |
| `Same` | fire +6 |
| Target above | up +12 |
| Target below, none above | down +12 |
| `Dodge` | +18 on the escape direction |
| `Surf` (diver held, oxygen low) | up +24 |
| Setup | left or right about +10 |

```edits
# ---------- Layer 1: Up_r (units 0..5 for r=3..8) ----------
W1[180:240:6, 0] = 60
W1[122:180:6, 0] = 24
W1[121:180:6, 0] = -16
W1[169:180:60, 0] = -40
W1[175:180:60, 0] = -40
b1[0] = -124
W1[240:300:6, 1] = 60
W1[122:240:6, 1] = 24
W1[121:240:6, 1] = -16
W1[169:240:60, 1] = -40
W1[175:240:60, 1] = -40
b1[1] = -124
W1[300:360:6, 2] = 60
W1[122:300:6, 2] = 24
W1[121:300:6, 2] = -16
W1[169:300:60, 2] = -40
W1[175:300:60, 2] = -40
b1[2] = -124
W1[360:420:6, 3] = 60
W1[122:360:6, 3] = 24
W1[121:360:6, 3] = -16
W1[169:360:60, 3] = -40
W1[175:360:60, 3] = -40
b1[3] = -124
W1[420:480:6, 4] = 60
W1[122:420:6, 4] = 24
W1[121:420:6, 4] = -16
W1[169:420:60, 4] = -40
W1[175:420:60, 4] = -40
b1[4] = -124
W1[480:540:6, 5] = 60
W1[122:480:6, 5] = 24
W1[121:480:6, 5] = -16
W1[169:480:60, 5] = -40
W1[175:480:60, 5] = -40
b1[5] = -124
# ---------- Layer 1: Dn_r (units 6..13 for r=0..7) ----------
W1[0:60:6, 6] = 60
W1[122:540:6, 6] = 24
W1[121:540:6, 6] = -16
W1[169:540:60, 6] = -40
W1[175:540:60, 6] = -40
b1[6] = -124
W1[60:120:6, 7] = 60
W1[122:540:6, 7] = 24
W1[121:540:6, 7] = -16
W1[169:540:60, 7] = -40
W1[175:540:60, 7] = -40
b1[7] = -124
W1[120:180:6, 8] = 60
W1[182:540:6, 8] = 24
W1[181:540:6, 8] = -16
W1[229:540:60, 8] = -40
W1[235:540:60, 8] = -40
b1[8] = -124
W1[180:240:6, 9] = 60
W1[242:540:6, 9] = 24
W1[241:540:6, 9] = -16
W1[289:540:60, 9] = -40
W1[295:540:60, 9] = -40
b1[9] = -124
W1[240:300:6, 10] = 60
W1[302:540:6, 10] = 24
W1[301:540:6, 10] = -16
W1[349:540:60, 10] = -40
W1[355:540:60, 10] = -40
b1[10] = -124
W1[300:360:6, 11] = 60
W1[362:540:6, 11] = 24
W1[361:540:6, 11] = -16
W1[409:540:60, 11] = -40
W1[415:540:60, 11] = -40
b1[11] = -124
W1[360:420:6, 12] = 60
W1[422:540:6, 12] = 24
W1[421:540:6, 12] = -16
W1[469:540:60, 12] = -40
W1[475:540:60, 12] = -40
b1[12] = -124
W1[420:480:6, 13] = 60
W1[482:540:6, 13] = 24
W1[481:540:6, 13] = -16
W1[529:540:60, 13] = -40
W1[535:540:60, 13] = -40
b1[13] = -124
# ---------- Layer 1: Same_r (units 14..20 for r=2..8) ----------
W1[120:180:6, 14] = 60
W1[121:168:6, 14] = 8
W1[122:168:6, 14] = 8
W1[169:180:6, 14] = -16
W1[170:180:6, 14] = 16
b1[14] = -132
W1[180:240:6, 15] = 60
W1[181:228:6, 15] = 8
W1[182:228:6, 15] = 8
W1[229:240:6, 15] = -16
W1[230:240:6, 15] = 16
b1[15] = -132
W1[240:300:6, 16] = 60
W1[241:288:6, 16] = 8
W1[242:288:6, 16] = 8
W1[289:300:6, 16] = -16
W1[290:300:6, 16] = 16
b1[16] = -132
W1[300:360:6, 17] = 60
W1[301:348:6, 17] = 8
W1[302:348:6, 17] = 8
W1[349:360:6, 17] = -16
W1[350:360:6, 17] = 16
b1[17] = -132
W1[360:420:6, 18] = 60
W1[361:408:6, 18] = 8
W1[362:408:6, 18] = 8
W1[409:420:6, 18] = -16
W1[410:420:6, 18] = 16
b1[18] = -132
W1[420:480:6, 19] = 60
W1[421:468:6, 19] = 8
W1[422:468:6, 19] = 8
W1[469:480:6, 19] = -16
W1[470:480:6, 19] = 16
b1[19] = -132
W1[480:540:6, 20] = 60
W1[481:528:6, 20] = 8
W1[482:528:6, 20] = 8
W1[529:540:6, 20] = -16
W1[530:540:6, 20] = 16
b1[20] = -132
# ---------- Layer 1: Dodge_r (units 21..27 for r=2..8) ----------
W1[120:180:6, 21] = 60
W1[121:180:6, 21] = 8
W1[122:168:6, 21] = -8
b1[21] = -124
W1[180:240:6, 22] = 60
W1[181:240:6, 22] = 8
W1[182:228:6, 22] = -8
b1[22] = -124
W1[240:300:6, 23] = 60
W1[241:300:6, 23] = 8
W1[242:288:6, 23] = -8
b1[23] = -124
W1[300:360:6, 24] = 60
W1[301:360:6, 24] = 8
W1[302:348:6, 24] = -8
b1[24] = -124
W1[360:420:6, 25] = 60
W1[361:420:6, 25] = 8
W1[362:408:6, 25] = -8
b1[25] = -124
W1[420:480:6, 26] = 60
W1[421:480:6, 26] = 8
W1[422:468:6, 26] = -8
b1[26] = -124
W1[480:540:6, 27] = 60
W1[481:540:6, 27] = 8
W1[482:528:6, 27] = -8
b1[27] = -124
# ---------- Layer 1: Surf (28), A (29), B (30) ----------
W1[593, 28] = 8
W1[557, 28] = -8
b1[28] = -4
W1[54:600:60, 29] = 8
b1[29] = -4
W1[54:600:60, 30] = 16
W1[58:600:60, 30] = 8
b1[30] = -20
# ---------- Layer 2 ----------
W2[14:21, 0] = 3
b2[0] = 18
W2[0:6, 1] = 3
b2[1] = 15
W2[6:14, 2] = 3
W2[0:6, 2] = -3
b2[2] = 3
W2[24:28, 3] = 3
b2[3] = 9
W2[21:24, 4] = 3
b2[4] = 6
W2[28, 5] = 3
W2[29, 6] = 3
W2[29, 7] = 3
W2[30, 7] = -3
b2[7] = -3
# ---------- Output (0 noop, 1 left, 2 up, 3 right, 4 down, 5 fire) ----------
W3[0, 5] = 3
W3[1, 2] = 6
W3[2, 4] = 6
W3[3, 2] = 9
W3[4, 4] = 9
W3[5, 2] = 12
W3[6, 3] = -10
W3[7, 1] = 10
b3[0] = 0
b3[1] = 0
b3[2] = 19
b3[3] = 0
b3[4] = 7
b3[5] = 4
```