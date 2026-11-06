**Design**

The network is a hand-wired rule policy. It dives, lines up with targets, shoots them, and surfaces for air when oxygen runs low. Its main weakness is that it chases divers and enemies the same way, so diver pickup is unreliable.

**Layer 1 (32 units, each reading raw cells, all saturating to about ±1):**
- Units 0–7 are "R_s", one per row s = 1..8. Each is on when the sub is in row s and a reward object (enemy or diver) in that row lies to the right of the sub's centre. The sub weights are 50 − c and the target weights are 2 + 2c, so the pre-activation is 2·(target column − sub centre). Units 8–15 are the mirror image "L_s", for targets to the left.
- Units 16–22 are "Up_s", s = 2..8: the sub is in row s and some reward object is in a higher row (rows 1..s−1).
- Units 23–29 are "Dn_s", s = 1..7: the sub is in row s and some reward object is in a lower row.
- Unit 30 is on when the oxygen gauge cell at column 1 is dark (oxygen below 40) and the diver gauge cell at column 8 is lit (a diver is on board). It means "go surface now". Without a diver, surfacing ends the game, so the sub keeps hunting instead.
- Unit 31 is on when the sub is in row 0.

**Layer 2 (6 used units):** these are OR-aggregators over the layer-1 groups: any R, any L, any Up, any Dn, "must surface", and "at surface".

**Output logits:**
- Aligned with a target in its row: fire strongly, step toward the target at lower probability (which also turns the sub to face it), and suppress up/down.
- Not aligned: move up or down toward targets.
- At row 0: dive (strong "down").
- Surface condition: strong "up", dominating everything else.
- No targets: a mild random walk plus firing, which flips orientation and sprays bullets.
- Idle "up" is strongly disfavoured, because reaching row 0 without a diver ends the game.

```edits
# ---- Layer 1: R_s units (j = s-1): target to the right in the sub's row ----
W1[60:120:6, 0] = [50,49,48,47,46,45,44,43,42,41]
W1[62:122:6, 0] = [2,4,6,8,10,12,14,16,18,20]
W1[120:180:6, 1] = [50,49,48,47,46,45,44,43,42,41]
W1[122:182:6, 1] = [2,4,6,8,10,12,14,16,18,20]
W1[180:240:6, 2] = [50,49,48,47,46,45,44,43,42,41]
W1[182:242:6, 2] = [2,4,6,8,10,12,14,16,18,20]
W1[240:300:6, 3] = [50,49,48,47,46,45,44,43,42,41]
W1[242:302:6, 3] = [2,4,6,8,10,12,14,16,18,20]
W1[300:360:6, 4] = [50,49,48,47,46,45,44,43,42,41]
W1[302:362:6, 4] = [2,4,6,8,10,12,14,16,18,20]
W1[360:420:6, 5] = [50,49,48,47,46,45,44,43,42,41]
W1[362:422:6, 5] = [2,4,6,8,10,12,14,16,18,20]
W1[420:480:6, 6] = [50,49,48,47,46,45,44,43,42,41]
W1[422:482:6, 6] = [2,4,6,8,10,12,14,16,18,20]
W1[480:540:6, 7] = [50,49,48,47,46,45,44,43,42,41]
W1[482:542:6, 7] = [2,4,6,8,10,12,14,16,18,20]
b1[0:8] = -102
# ---- Layer 1: L_s units (j = s+7): target to the left in the sub's row ----
W1[60:120:6, 8] = [41,42,43,44,45,46,47,48,49,50]
W1[62:122:6, 8] = [20,18,16,14,12,10,8,6,4,2]
W1[120:180:6, 9] = [41,42,43,44,45,46,47,48,49,50]
W1[122:182:6, 9] = [20,18,16,14,12,10,8,6,4,2]
W1[180:240:6, 10] = [41,42,43,44,45,46,47,48,49,50]
W1[182:242:6, 10] = [20,18,16,14,12,10,8,6,4,2]
W1[240:300:6, 11] = [41,42,43,44,45,46,47,48,49,50]
W1[242:302:6, 11] = [20,18,16,14,12,10,8,6,4,2]
W1[300:360:6, 12] = [41,42,43,44,45,46,47,48,49,50]
W1[302:362:6, 12] = [20,18,16,14,12,10,8,6,4,2]
W1[360:420:6, 13] = [41,42,43,44,45,46,47,48,49,50]
W1[362:422:6, 13] = [20,18,16,14,12,10,8,6,4,2]
W1[420:480:6, 14] = [41,42,43,44,45,46,47,48,49,50]
W1[422:482:6, 14] = [20,18,16,14,12,10,8,6,4,2]
W1[480:540:6, 15] = [41,42,43,44,45,46,47,48,49,50]
W1[482:542:6, 15] = [20,18,16,14,12,10,8,6,4,2]
b1[8:16] = -102
# ---- Layer 1: Up_s units (j = 14+s, s=2..8): sub in row s and a target above ----
W1[120:180:6, 16] = 25
W1[62:122:6, 16] = 5
W1[180:240:6, 17] = 25
W1[62:182:6, 17] = 5
W1[240:300:6, 18] = 25
W1[62:242:6, 18] = 5
W1[300:360:6, 19] = 25
W1[62:302:6, 19] = 5
W1[360:420:6, 20] = 25
W1[62:362:6, 20] = 5
W1[420:480:6, 21] = 25
W1[62:422:6, 21] = 5
W1[480:540:6, 22] = 25
W1[62:482:6, 22] = 5
# ---- Layer 1: Dn_s units (j = 22+s, s=1..7): sub in row s and a target below ----
W1[60:120:6, 23] = 25
W1[122:540:6, 23] = 5
W1[120:180:6, 24] = 25
W1[182:540:6, 24] = 5
W1[180:240:6, 25] = 25
W1[242:540:6, 25] = 5
W1[240:300:6, 26] = 25
W1[302:540:6, 26] = 5
W1[300:360:6, 27] = 25
W1[362:540:6, 27] = 5
W1[360:420:6, 28] = 25
W1[422:540:6, 28] = 5
W1[420:480:6, 29] = 25
W1[482:540:6, 29] = 5
b1[16:30] = -52.5
# ---- Layer 1: unit 30 = oxygen low AND diver on board ----
W1[551, 30] = -8
W1[593, 30] = 8
b1[30] = -4
# ---- Layer 1: unit 31 = sub in row 0 ----
W1[0:60:6, 31] = 3
b1[31] = -3
# ---- Layer 2: OR-aggregators ----
W2[0:8, 0] = 2
b2[0] = 14
W2[8:16, 1] = 2
b2[1] = 14
W2[16:23, 2] = 2
b2[2] = 12
W2[23:30, 3] = 2
b2[3] = 12
W2[30, 4] = 3
W2[31, 5] = 3
# ---- Output: logits (noop, left, up, right, down, fire) ----
b3[0] = -1
W3[1, 1] = 1.0
W3[0, 1] = -0.75
b3[1] = 0.55
W3[2, 2] = 3
W3[0, 2] = -2.5
W3[1, 2] = -2.5
W3[4, 2] = 7
b3[2] = 2
W3[0, 3] = 1.0
W3[1, 3] = -0.75
b3[3] = 0.55
W3[3, 4] = 1.75
W3[0, 4] = -2
W3[1, 4] = -2
W3[5, 4] = 5
b3[4] = 1.75
W3[0, 5] = 1.3
W3[1, 5] = 1.3
b3[5] = 3.1
```