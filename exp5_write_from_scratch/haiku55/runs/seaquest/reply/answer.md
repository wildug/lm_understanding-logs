## Design

The policy is a rule-based controller with the rules written as linear threshold logic.

**Strategy, in priority order:**
1. **Surface** (move up) when oxygen is below 60 and at least one diver is aboard.
2. **Entity in my row** (enemy fish, enemy sub, or diver): if it is far (3+ cells), move toward it, which also turns the sub to face it. If it is near (1–2 cells), fire. Firing is a no-op during the 5-step cooldown, so the sub stays still.
3. **Enemy bullet in my row:** move down to dodge.
4. **Otherwise:** move vertically toward the centroid of enemies and divers. With no targets, the sub drifts back to rows 4–5.

**Hidden units:**
- **Layer 1, Y_r (r = 0..9):** Gated per row. It is near −1 unless the sub and a target share row r. When they do, it outputs a signed, graded value of the target's column offset from the sub, tanh(0.5·offset).
- **Layer 1, G_r:** +1 if the sub shares row r with a target, −1 otherwise.
- **Layer 1, Vd:** Vertical pull. Targets pull with weight 0.6·(row − 4.5), and the sub's cells push back with weight −0.3·(row − 4.5). The equilibrium is the target's row, so the sub aligns with targets.
- **Layer 1, Surf:** Gauge cells (9,8) and (9,2). It is on when at least one diver is aboard and oxygen is below 60.
- **Layer 1, BG_r:** On when the sub and an enemy bullet share row r.
- **Layer 2:** N1/N2 threshold ΣY at ±0.2 (target is on the right or left, close enough to shoot). F1/F2 threshold ΣY at ±0.8 (target is far on that side). Act sums G. VD, SURF, and BA pass through the vertical, surface, and bullet signals.
- **Output (linear, with activity gating):**
  - fire = 6(N1+N2−F1−F2) + 4·Act − 8
  - right = 10·F1 + 6·Act − 10
  - left = 10·F2 + 6·Act − 10
  - up = −3·VD − 2·Act + 6·Surf + 6
  - down = 3·VD − 2·Act + 5·BA + 5
  - no-op = 0

**Known limitations:** Facing direction is never observed directly, so firing side is inferred from the target's offset, with about one cell of error. Rows with several targets are averaged, so the policy can misjudge them. Divers are collected only when they move onto the sub, so oxygen management is weak. I expect a modest score, well below a trained network.

```edits
# ---- Layer 1: Y_r (threat/target gate + signed offset), units 0..9 ----
W1[0:60:6, 0] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[2:60:6, 0] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[60:120:6, 1] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[62:120:6, 1] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[120:180:6, 2] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[122:180:6, 2] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[180:240:6, 3] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[182:240:6, 3] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[240:300:6, 4] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[242:300:6, 4] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[300:360:6, 5] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[302:360:6, 5] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[360:420:6, 6] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[362:420:6, 6] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[420:480:6, 7] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[422:480:6, 7] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[480:540:6, 8] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[482:540:6, 8] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
W1[540:600:6, 9] = [8, 7.75, 7.5, 7.25, 7, 6.75, 6.5, 6.25, 6, 5.75]
W1[542:600:6, 9] = [8, 8.5, 9, 9.5, 10, 10.5, 11, 11.5, 12, 12.5]
b1[0:10] = -24

# ---- Layer 1: G_r (sub shares row with a target), units 10..19 ----
W1[0:60:6, 10] = 8
W1[2:60:6, 10] = 8
W1[60:120:6, 11] = 8
W1[62:120:6, 11] = 8
W1[120:180:6, 12] = 8
W1[122:180:6, 12] = 8
W1[180:240:6, 13] = 8
W1[182:240:6, 13] = 8
W1[240:300:6, 14] = 8
W1[242:300:6, 14] = 8
W1[300:360:6, 15] = 8
W1[302:360:6, 15] = 8
W1[360:420:6, 16] = 8
W1[362:420:6, 16] = 8
W1[420:480:6, 17] = 8
W1[422:480:6, 17] = 8
W1[480:540:6, 18] = 8
W1[482:540:6, 18] = 8
W1[540:600:6, 19] = 8
W1[542:600:6, 19] = 8
b1[10:20] = -20

# ---- Layer 1: Vd (vertical pull), unit 20 ----
W1[0:60:6, 20] = 1.35
W1[2:60:6, 20] = -2.7
W1[60:120:6, 20] = 1.05
W1[62:120:6, 20] = -2.1
W1[120:180:6, 20] = 0.75
W1[122:180:6, 20] = -1.5
W1[180:240:6, 20] = 0.45
W1[182:240:6, 20] = -0.9
W1[240:300:6, 20] = 0.15
W1[242:300:6, 20] = -0.3
W1[300:360:6, 20] = -0.15
W1[302:360:6, 20] = 0.3
W1[360:420:6, 20] = -0.45
W1[362:420:6, 20] = 0.9
W1[420:480:6, 20] = -0.75
W1[422:480:6, 20] = 1.5
W1[480:540:6, 20] = -1.05
W1[482:540:6, 20] = 2.1
W1[540:600:6, 20] = -1.35
W1[542:600:6, 20] = 2.7

# ---- Layer 1: Surf (oxygen gauge col 2 off AND diver bar col 8 on), unit 21 ----
W1[593, 21] = 4
W1[557, 21] = -4
b1[21] = -2

# ---- Layer 1: BG_r (sub and enemy bullet share row r), units 22..31 ----
W1[0:60:6, 22] = 8
W1[1:60:6, 22] = 8
W1[2:60:6, 22] = -8
W1[60:120:6, 23] = 8
W1[61:120:6, 23] = 8
W1[62:120:6, 23] = -8
W1[120:180:6, 24] = 8
W1[121:180:6, 24] = 8
W1[122:180:6, 24] = -8
W1[180:240:6, 25] = 8
W1[181:240:6, 25] = 8
W1[182:240:6, 25] = -8
W1[240:300:6, 26] = 8
W1[241:300:6, 26] = 8
W1[242:300:6, 26] = -8
W1[300:360:6, 27] = 8
W1[301:360:6, 27] = 8
W1[302:360:6, 27] = -8
W1[360:420:6, 28] = 8
W1[361:420:6, 28] = 8
W1[362:420:6, 28] = -8
W1[420:480:6, 29] = 8
W1[421:480:6, 29] = 8
W1[422:480:6, 29] = -8
W1[480:540:6, 30] = 8
W1[481:540:6, 30] = 8
W1[482:540:6, 30] = -8
W1[540:600:6, 31] = 8
W1[541:600:6, 31] = 8
W1[542:600:6, 31] = -8
b1[22:32] = -20

# ---- Layer 2: N1, N2, F1, F2 on sum of Y; Act on sum of G; pass-throughs ----
W2[0:10, 0] = 20
b2[0] = 176
W2[0:10, 1] = -20
b2[1] = -184
W2[0:10, 2] = 20
b2[2] = 164
W2[0:10, 3] = -20
b2[3] = -196
W2[10:20, 4] = 3
b2[4] = 27
W2[20, 5] = 3
W2[21, 6] = 3
W2[22:32, 7] = 3
b2[7] = 27

# ---- Output: logits for n, l, u, r, d, f ----
W3[0, 5] = 6
W3[1, 5] = 6
W3[2, 3] = 10
W3[2, 5] = -6
W3[3, 1] = 10
W3[3, 5] = -6
W3[4, 1] = 6
W3[4, 2] = -2
W3[4, 3] = 6
W3[4, 4] = -2
W3[4, 5] = 4
W3[5, 2] = -3
W3[5, 4] = 3
W3[6, 2] = 6
W3[7, 4] = 5
b3[1] = -10
b3[2] = 6
b3[3] = -10
b3[4] = 5
b3[5] = -8
```