## Design

**Strategy.** The submarine stays in columns 4–5 and moves vertically to hunt.

1. **Vertical chase.** It moves to the row of a target (enemy or diver). When there are targets both above and below, it prefers down.
2. **In-row attack.** When a target is in its own row, it stays in that row. It turns toward the target if needed, then fires.
3. **Dodging.** An enemy bullet close in its row (danger without reward) makes it move vertically. It goes up instead of down when it is in row 8 or the row below is blocked.
4. **Collision avoidance.** It never moves vertically into a row that has danger in columns 3–6 next to it.
5. **Surface safety.** It never moves up into rows 1–2 voluntarily, so sticky "up" actions cannot cause an empty surfacing. Objects in rows 1–2 are not chased from below.
6. **Oxygen.** When oxygen is below 60 (gauge column 2 off) and it carries at least one diver (gauge column 8 on), it rises to the surface. It waits only if the row above is blocked.

**Row-relative features.** These use a base-4 magnitude trick. Object cells in row r get weight 10·4^(r−1), or 10·4^(8−r) for upward tests. The sub's own cells get a threshold weight of −4·4^e, where e depends on the sub's row. One tanh unit can then test "an object exists in rows ≥ y+s" or "≤ y−s" relative to the sub's row y. In layer 2, a pair of these gives "exactly in my row" or "exactly in the adjacent row".

**Layer 1 units:**
- 0 ABOVE: target in rows 3..y−1.
- 1 and 13: danger in columns 3–6 in rows ≤ y−1 and ≤ y−2.
- 2–5: rows ≥ y for left targets (columns 0–3), right targets (columns 6–9), near danger (columns 1–8) and near reward (columns 1–8).
- 6–11: the same tests for rows > y: BELOW (rows 2–8), left, right, near danger, near reward, and danger in columns 3–6.
- 12: danger in columns 3–6 in rows ≥ y+2.
- 14 and 15: facing right / facing left while the sub occupies columns {4,5}. These use the sub-back cell in the trail channel, corrected for enemy trails.
- 16: horizontal offset from the centre.
- 17: surface needed.
- 18: sub in row 8.
- 19: sub in rows 1–2.

**Layer 2 gates:** fire-left, fire-right, turn-left, turn-right, in-row-left, in-row-right, up-target, down-target, centring, bullet-near, reward-near, block-below, block-above, surface, row 8, high.

**Outputs:** a weighted sum of the layer-2 gates. Fire is the idle default.

```edits
# ---- sub-row thresholds (ch0) ----
W1[0:60:6, 0:2] = -262144
W1[60:120:6, 0:2] = -262144
W1[120:180:6, 0:2] = -65536
W1[180:240:6, 0:2] = -16384
W1[240:300:6, 0:2] = -4096
W1[300:360:6, 0:2] = -1024
W1[360:420:6, 0:2] = -256
W1[420:480:6, 0:2] = -64
W1[480:540:6, 0:2] = -16
W1[0:60:6, 2:6] = -1
W1[60:120:6, 2:6] = -4
W1[120:180:6, 2:6] = -16
W1[180:240:6, 2:6] = -64
W1[240:300:6, 2:6] = -256
W1[300:360:6, 2:6] = -1024
W1[360:420:6, 2:6] = -4096
W1[420:480:6, 2:6] = -16384
W1[480:540:6, 2:6] = -65536
W1[0:60:6, 6:12] = -4
W1[60:120:6, 6:12] = -16
W1[120:180:6, 6:12] = -64
W1[180:240:6, 6:12] = -256
W1[240:300:6, 6:12] = -1024
W1[300:360:6, 6:12] = -4096
W1[360:420:6, 6:12] = -16384
W1[420:480:6, 6:12] = -65536
W1[480:540:6, 6:12] = -262144
W1[0:60:6, 12] = -16
W1[60:120:6, 12] = -64
W1[120:180:6, 12] = -256
W1[180:240:6, 12] = -1024
W1[240:300:6, 12] = -4096
W1[300:360:6, 12] = -16384
W1[360:420:6, 12] = -65536
W1[420:480:6, 12] = -262144
W1[480:540:6, 12] = -262144
W1[0:180:6, 13] = -262144
W1[180:240:6, 13] = -65536
W1[240:300:6, 13] = -16384
W1[300:360:6, 13] = -4096
W1[360:420:6, 13] = -1024
W1[420:480:6, 13] = -256
W1[480:540:6, 13] = -64
# ---- ABOVE (unit 0): ch2 rows 3..8 ----
W1[182:240:6, 0] = 10240
W1[242:300:6, 0] = 2560
W1[302:360:6, 0] = 640
W1[362:420:6, 0] = 160
W1[422:480:6, 0] = 40
W1[482:540:6, 0] = 10
# ---- BELOW (unit 6): ch2 rows 2..8 ----
W1[122:180:6, 6] = 40
W1[182:240:6, 6] = 160
W1[242:300:6, 6] = 640
W1[302:360:6, 6] = 2560
W1[362:420:6, 6] = 10240
W1[422:480:6, 6] = 40960
W1[482:540:6, 6] = 163840
# ---- left targets ch2 cols 0-3 (units 2,7) ----
W1[62:81:6, 2:8:5] = 10
W1[122:141:6, 2:8:5] = 40
W1[182:201:6, 2:8:5] = 160
W1[242:261:6, 2:8:5] = 640
W1[302:321:6, 2:8:5] = 2560
W1[362:381:6, 2:8:5] = 10240
W1[422:441:6, 2:8:5] = 40960
W1[482:501:6, 2:8:5] = 163840
# ---- right targets ch2 cols 6-9 (units 3,8) ----
W1[98:120:6, 3:9:5] = 10
W1[158:180:6, 3:9:5] = 40
W1[218:240:6, 3:9:5] = 160
W1[278:300:6, 3:9:5] = 640
W1[338:360:6, 3:9:5] = 2560
W1[398:420:6, 3:9:5] = 10240
W1[458:480:6, 3:9:5] = 40960
W1[518:540:6, 3:9:5] = 163840
# ---- near danger ch1 cols 1-8 (units 4,9) ----
W1[67:110:6, 4:10:5] = 10
W1[127:170:6, 4:10:5] = 40
W1[187:230:6, 4:10:5] = 160
W1[247:290:6, 4:10:5] = 640
W1[307:350:6, 4:10:5] = 2560
W1[367:410:6, 4:10:5] = 10240
W1[427:470:6, 4:10:5] = 40960
W1[487:530:6, 4:10:5] = 163840
# ---- near reward ch2 cols 1-8 (units 5,10) ----
W1[68:111:6, 5:11:5] = 10
W1[128:171:6, 5:11:5] = 40
W1[188:231:6, 5:11:5] = 160
W1[248:291:6, 5:11:5] = 640
W1[308:351:6, 5:11:5] = 2560
W1[368:411:6, 5:11:5] = 10240
W1[428:471:6, 5:11:5] = 40960
W1[488:531:6, 5:11:5] = 163840
# ---- danger cols 3-6 below (units 11,12) ----
W1[79:98:6, 11:13] = 10
W1[139:158:6, 11:13] = 40
W1[199:218:6, 11:13] = 160
W1[259:278:6, 11:13] = 640
W1[319:338:6, 11:13] = 2560
W1[379:398:6, 11:13] = 10240
W1[439:458:6, 11:13] = 40960
W1[499:518:6, 11:13] = 163840
# ---- danger cols 3-6 above (units 1,13) ----
W1[79:98:6, 1:14:12] = 163840
W1[139:158:6, 1:14:12] = 40960
W1[199:218:6, 1:14:12] = 10240
W1[259:278:6, 1:14:12] = 2560
W1[319:338:6, 1:14:12] = 640
W1[379:398:6, 1:14:12] = 160
W1[439:458:6, 1:14:12] = 40
W1[499:518:6, 1:14:12] = 10
# ---- facing (14 right, 15 left) ----
W1[24:600:60, 14:16] = 4
W1[30:600:60, 14:16] = 4
W1[28:600:60, 14] = 4
W1[20:600:60, 14] = -4
W1[32:600:60, 14] = -4
W1[34:600:60, 15] = 4
W1[26:600:60, 15] = -4
W1[38:600:60, 15] = -4
b1[14:16] = -10
# ---- horizontal offset (16) ----
W1[0:600:60, 16] = -2.25
W1[6:600:60, 16] = -1.75
W1[12:600:60, 16] = -1.25
W1[18:600:60, 16] = -0.75
W1[24:600:60, 16] = -0.25
W1[30:600:60, 16] = 0.25
W1[36:600:60, 16] = 0.75
W1[42:600:60, 16] = 1.25
W1[48:600:60, 16] = 1.75
W1[54:600:60, 16] = 2.25
# ---- surface needed (17), row8 (18), high rows 1-2 (19) ----
W1[557, 17] = -4
W1[593, 17] = 4
b1[17] = -2
W1[480:540:6, 18] = 2
b1[18] = -2
W1[60:180:6, 19] = 2
b1[19] = -2
# ---- layer 2 gates ----
W2[2, 0] = 3
W2[7, 0] = -3
W2[15, 0] = 3
b2[0] = -6
W2[3, 1] = 3
W2[8, 1] = -3
W2[14, 1] = 3
b2[1] = -6
W2[2, 2] = 3
W2[7, 2] = -3
W2[14, 2] = 3
b2[2] = -6
W2[3, 3] = 3
W2[8, 3] = -3
W2[15, 3] = 3
b2[3] = -6
W2[2, 4] = 3
W2[7, 4] = -3
b2[4] = -3
W2[3, 5] = 3
W2[8, 5] = -3
b2[5] = -3
W2[0, 6] = 3
W2[6, 6] = -3
b2[6] = -3
W2[6, 7] = 3
W2[16, 8] = 2
W2[4, 9] = 3
W2[9, 9] = -3
b2[9] = -3
W2[5, 10] = 3
W2[10, 10] = -3
b2[10] = -3
W2[11, 11] = 3
W2[12, 11] = -3
b2[11] = -3
W2[1, 12] = 3
W2[13, 12] = -3
b2[12] = -3
W2[17, 13] = 3
W2[18, 14] = 3
W2[19, 15] = 3
# ---- outputs: 0 noop, 1 left, 2 up, 3 right, 4 down, 5 fire ----
W3[0, 5] = 4
W3[1, 5] = 4
W3[13, 5] = -3
W3[2, 1] = 4
W3[3, 3] = 4
W3[8, 1] = 8
W3[8, 3] = -8
W3[4, 2] = -4
W3[4, 4] = -4
W3[5, 2] = -4
W3[5, 4] = -4
W3[6, 2] = 7
W3[7, 4] = 4
W3[9, 2] = 12
W3[9, 4] = 12
W3[10, 2] = -12
W3[10, 4] = -12
W3[11, 4] = -20
W3[12, 2] = -20
W3[13, 2] = 20
W3[13, 4] = -20
W3[14, 4] = -10
W3[15, 2] = -10
b3[0:6] = [0, 1, -19, 1, -57, 6]
```