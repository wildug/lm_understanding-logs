# Hand-written Seaquest policy: a turret at column 1

## Strategy

The submarine works as a turret parked at **column 1, facing right**. It never spawns on top of an enemy there, and every enemy in its row ends up in its line of fire. It then only moves up and down, and fires by default.

1. **Row 0 (surface, safe):** steer to column 1 facing right. Press left until reaching column 0, then press right once. Then dive, but only if row 1 is clear near columns 0–2.
2. **Underwater:** choose a vertical move by priority.
   - If the current row is dangerous, dodge into a safe adjacent row.
   - Otherwise, if oxygen is low and at least one diver is aboard, go up to surface.
   - Otherwise, if the current row holds a target, stay and fire.
   - Otherwise, move toward the nearest target row. Nearer rows are weighted more, and up wins ties.
   - Never enter a row with danger near column 1.
   - When idle, drift to the middle (row 5).
3. **Row 1 is avoided.** Targets in row 1 are ignored, and the sub never presses up from row 1 unless it is surfacing. This protects against sticky actions popping it to the surface with no diver.

## Layer 1: what each hidden unit computes

All units are near-binary, using large gains.

| Units | Name | Fires when |
|---|---|---|
| 0–7 | S_s | The sub is in row s (rows 1–8). |
| 8–15 | D_r | Row r is dangerous near the turret: any enemy or bullet in columns 0–2, or an enemy bullet in columns 3–5. Bullets are detected as channel 1 minus channel 2. |
| 16–22 | T_r | Row r has a target (rows 2–8): enemy or diver in columns 2–4, enemy in columns 5–9 (channel 1), or a diver in columns 0–1 (channel 2 minus channel 1). |
| 23 | SURF | The diver bar has at least one diver (column 8) and the oxygen bar's column 1 is off, meaning oxygen is below 40. |
| 24 | L0 | At the surface, the sub occupies a column ≥ 2: press left. |
| 25 | R0 | At the surface, the sub's front is at column 0: press right. |
| 26 | D0 | At the surface, the sub's back cell is at column 0, so it is at column 1 facing right: dive. |

## Layer 2: gated per-row decisions

- **Up_s and Dn_s** are each one threshold unit per sub row, gated by S_s.
  - Each is vetoed if the destination row is dangerous.
  - Each is forced on if the sub's own row is dangerous.
  - Each is held off if the own row has a target.
  - Otherwise each compares distance-weighted target sums above and below.
  - SURF pushes up and suppresses down.
- **Dn_0** = D0 and not D_1.
- **Copies** of L0, R0 and SURF are passed through.

## Output layer

| Action | Logit |
|---|---|
| Fire | 8 (default) |
| Up / Down | 16 when the matching unit is active; SURF adds +3 to up |
| Left / Right | +20 at the surface when navigating, −20 otherwise |
| No-op | −20 |

```edits
# ---------- Layer 1 ----------
# S_s: sub in row s (units 0..7)
W1[60:120:6, 0] = 6
W1[120:180:6, 1] = 6
W1[180:240:6, 2] = 6
W1[240:300:6, 3] = 6
W1[300:360:6, 4] = 6
W1[360:420:6, 5] = 6
W1[420:480:6, 6] = 6
W1[480:540:6, 7] = 6
b1[0:8] = -6
# D_r: danger near column 1 in row r (units 8..15)
W1[61:78:6, 8] = 30
W1[79:96:6, 8] = 10
W1[80:97:6, 8] = -10
W1[121:138:6, 9] = 30
W1[139:156:6, 9] = 10
W1[140:157:6, 9] = -10
W1[181:198:6, 10] = 30
W1[199:216:6, 10] = 10
W1[200:217:6, 10] = -10
W1[241:258:6, 11] = 30
W1[259:276:6, 11] = 10
W1[260:277:6, 11] = -10
W1[301:318:6, 12] = 30
W1[319:336:6, 12] = 10
W1[320:337:6, 12] = -10
W1[361:378:6, 13] = 30
W1[379:396:6, 13] = 10
W1[380:397:6, 13] = -10
W1[421:438:6, 14] = 30
W1[439:456:6, 14] = 10
W1[440:457:6, 14] = -10
W1[481:498:6, 15] = 30
W1[499:516:6, 15] = 10
W1[500:517:6, 15] = -10
b1[8:16] = -5
# T_r: target in row r, rows 2..8 (units 16..22)
W1[134:147:6, 16] = 10
W1[151:180:6, 16] = 10
W1[122:129:6, 16] = 10
W1[121:128:6, 16] = -10
W1[194:207:6, 17] = 10
W1[211:240:6, 17] = 10
W1[182:189:6, 17] = 10
W1[181:188:6, 17] = -10
W1[254:267:6, 18] = 10
W1[271:300:6, 18] = 10
W1[242:249:6, 18] = 10
W1[241:248:6, 18] = -10
W1[314:327:6, 19] = 10
W1[331:360:6, 19] = 10
W1[302:309:6, 19] = 10
W1[301:308:6, 19] = -10
W1[374:387:6, 20] = 10
W1[391:420:6, 20] = 10
W1[362:369:6, 20] = 10
W1[361:368:6, 20] = -10
W1[434:447:6, 21] = 10
W1[451:480:6, 21] = 10
W1[422:429:6, 21] = 10
W1[421:428:6, 21] = -10
W1[494:507:6, 22] = 10
W1[511:540:6, 22] = 10
W1[482:489:6, 22] = 10
W1[481:488:6, 22] = -10
b1[16:23] = -5
# SURF: has diver and oxygen < 40
W1[593, 23] = 10
W1[551, 23] = -20
b1[23] = -5
# Row-0 navigation
W1[12:60:6, 24] = 10
b1[24] = -5
W1[0, 25] = 10
W1[4, 25] = -10
b1[25] = -5
W1[4, 26] = 10
b1[26] = -5

# ---------- Layer 2 ----------
# Up_1 (only when surfacing)
W2[0, 0] = 312.5
W2[23, 0] = 75
b2[0] = -312.5
# Up_2 (surfacing, or trapped by danger in rows 2 and 3)
W2[1, 1] = 312.5
W2[8, 1] = -312.5
W2[23, 1] = 125
W2[9, 1] = 50
W2[10, 1] = 50
b2[1] = -550
# Up_3..Up_8
W2[2, 2] = 312.5
W2[9, 2] = -312.5
W2[10, 2] = 137.5
W2[23, 2] = 75
W2[16:23, 2] = [14.375, -37.5, -12.5, -6.25, -3.75, -2.5, -1.875]
b2[2] = -463.75
W2[3, 3] = 312.5
W2[10, 3] = -312.5
W2[11, 3] = 137.5
W2[23, 3] = 75
W2[16:23, 3] = [7.1875, 14.375, -37.5, -12.5, -6.25, -3.75, -2.5]
b2[3] = -454.6875
W2[4, 4] = 312.5
W2[11, 4] = -312.5
W2[12, 4] = 137.5
W2[23, 4] = 75
W2[16:23, 4] = [4.3125, 7.1875, 14.375, -37.5, -12.5, -6.25, -3.75]
b2[4] = -447.875
W2[5, 5] = 312.5
W2[12, 5] = -312.5
W2[13, 5] = 137.5
W2[23, 5] = 75
W2[16:23, 5] = [2.875, 4.3125, 7.1875, 14.375, -37.5, -12.5, -6.25]
b2[5] = -439.25
W2[6, 6] = 312.5
W2[13, 6] = -312.5
W2[14, 6] = 137.5
W2[23, 6] = 75
W2[16:23, 6] = [2.15625, 2.875, 4.3125, 7.1875, 14.375, -37.5, -12.5]
b2[6] = -430.84375
W2[7, 7] = 312.5
W2[14, 7] = -312.5
W2[15, 7] = 137.5
W2[23, 7] = 75
W2[16:23, 7] = [1.725, 2.15625, 2.875, 4.3125, 7.1875, 14.375, -37.5]
b2[7] = -416.61875
# Dn_1 (always leave row 1 unless surfacing)
W2[0, 8] = 312.5
W2[9, 8] = -312.5
W2[23, 8] = -75
b2[8] = -625
# Dn_2..Dn_7
W2[1, 9] = 312.5
W2[10, 9] = -312.5
W2[9, 9] = 137.5
W2[23, 9] = -50
W2[16:23, 9] = [-37.5, 12.5, 6.25, 3.75, 2.5, 1.875, 1.5]
b2[9] = -545.875
W2[2, 10] = 312.5
W2[11, 10] = -312.5
W2[10, 10] = 137.5
W2[23, 10] = -50
W2[16:23, 10] = [-14.375, -37.5, 12.5, 6.25, 3.75, 2.5, 1.875]
b2[10] = -561.75
W2[3, 11] = 312.5
W2[12, 11] = -312.5
W2[11, 11] = 137.5
W2[23, 11] = -50
W2[16:23, 11] = [-7.1875, -14.375, -37.5, 12.5, 6.25, 3.75, 2.5]
b2[11] = -570.8125
W2[4, 12] = 312.5
W2[13, 12] = -312.5
W2[12, 12] = 137.5
W2[23, 12] = -50
W2[16:23, 12] = [-4.3125, -7.1875, -14.375, -37.5, 12.5, 6.25, 3.75]
b2[12] = -579.625
W2[5, 13] = 312.5
W2[14, 13] = -312.5
W2[13, 13] = 137.5
W2[23, 13] = -50
W2[16:23, 13] = [-2.875, -4.3125, -7.1875, -14.375, -37.5, 12.5, 6.25]
b2[13] = -586.25
W2[6, 14] = 312.5
W2[15, 14] = -312.5
W2[14, 14] = 137.5
W2[23, 14] = -50
W2[16:23, 14] = [-2.15625, -2.875, -4.3125, -7.1875, -14.375, -37.5, 12.5]
b2[14] = -594.65625
# Dn_0: dive from surface when in position and row 1 is clear
W2[26, 15] = 312.5
W2[8, 15] = -312.5
b2[15] = -550
# copies: L0, R0, SURF
W2[24, 16] = 3
W2[25, 17] = 3
W2[23, 18] = 3

# ---------- Output ----------
W3[0:8, 2] = 8
W3[18, 2] = 1.5
b3[2] = 65.5
W3[8:16, 4] = 8
b3[4] = 64
W3[16, 1] = 20
W3[17, 3] = 20
b3[1] = 0
b3[3] = 0
b3[5] = 8
b3[0] = -20
```