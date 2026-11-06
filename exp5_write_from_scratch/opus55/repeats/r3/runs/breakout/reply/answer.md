## Design

**Strategy: predict where the ball will land, go there, and wait.** The paddle moves at the same speed as the ball's horizontal motion, so following the ball leaves almost no margin for sticky-action errors. Instead, the network predicts the catch columns and moves the paddle there early.

**Landing prediction.** The source code gives these facts:
- The ball's horizontal path is a reflection ("fold") pattern with period 20. Columns run 0..9..9..0, with the ball spending two steps at each wall.
- When the ball is in row 8 moving down at unfolded position `u`, the paddle catches it if, after the paddle's move, it sits at `fold(u)` (centre hit) or `fold(u+1)` (side hit). So every landing has a catch set `{lo, hi}` of one or two columns.
- For a ball at row y:
  - **Moving down:** it reaches the catch row after `k = 8 − y` steps.
  - **Moving up:** I assume it turns at row R = min(4, y), which is right whenever row 3 still holds a brick in its path. That gives `k = y + 1` for y ≥ 4 and `k = 9 − y` for y ≤ 4.
- If the ball climbs higher than assumed, each extra row moves the target by up to 2 columns but adds 2 steps, so the margin is kept.
- Right after any bounce there are 10 actions for at most 9 columns of travel.

**True direction from ball and trail cells.** Both of these are linear and exact, with margin 0.5:
- Horizontal: `VX: x − tx − 1 + [x=0] + 0.5 > 0` means moving right. This handles wall clamps, where the trail equals the ball cell.
- Vertical: `VY: (y − ty) + [y≤7] − 0.5 > 0` means moving down. When the ball shows no vertical move, this treats it as a top turn (moving down) in rows ≤ 7 and as a paddle bounce (moving up) in row 8.

**Layer 1 (10 units used):**
- Unit 0 is VX and unit 1 is VY.
- Units 2–9 cover the four direction hypotheses (DR, DL, UR, UL), two units each:
  - `C+ = tanh(5·(lo_d(ball cell) − paddle − 0.5))` means the target is to the right.
  - `C− = tanh(5·(paddle − hi_d(ball cell) − 0.5))` means the target is to the left.
- `lo_d` and `hi_d` are 9×10 lookup tables placed on the ball channel. The paddle column enters linearly.

**Layer 2 (8 units):** each unit is AND(VX matches, VY matches, C±) for one hypothesis: `8·(±VX ±VY + C − 2)`.

**Output:**
- Right logit = 20·Σ(right ANDs) + 60, which is ±20.
- Left logit is built the same way from the left ANDs.
- No-op = 0, and up/down/fire = −30.
- Result: the paddle moves toward the catch set and does nothing once inside it. A one-step sticky overshoot when it stops still leaves it inside the two-column set.

```edits
# ===== Layer 1 =====
# unit 0: VX (+1 = ball moving right)
W1[3:600:60, 0] = 1
W1[9:600:60, 0] = 1
W1[15:600:60, 0] = 2
W1[21:600:60, 0] = 3
W1[27:600:60, 0] = 4
W1[33:600:60, 0] = 5
W1[39:600:60, 0] = 6
W1[45:600:60, 0] = 7
W1[51:600:60, 0] = 8
W1[57:600:60, 0] = 9
W1[10:600:60, 0] = -1
W1[16:600:60, 0] = -2
W1[22:600:60, 0] = -3
W1[28:600:60, 0] = -4
W1[34:600:60, 0] = -5
W1[40:600:60, 0] = -6
W1[46:600:60, 0] = -7
W1[52:600:60, 0] = -8
W1[58:600:60, 0] = -9
W1[:, 0] *= 6
b1[0] = -3
# unit 1: VY (+1 = ball moving down)
W1[3:60:6, 1] = 1
W1[63:120:6, 1] = 2
W1[123:180:6, 1] = 3
W1[183:240:6, 1] = 4
W1[243:300:6, 1] = 5
W1[303:360:6, 1] = 6
W1[363:420:6, 1] = 7
W1[423:480:6, 1] = 8
W1[483:540:6, 1] = 8
W1[543:600:6, 1] = 9
W1[64:120:6, 1] = -1
W1[124:180:6, 1] = -2
W1[184:240:6, 1] = -3
W1[244:300:6, 1] = -4
W1[304:360:6, 1] = -5
W1[364:420:6, 1] = -6
W1[424:480:6, 1] = -7
W1[484:540:6, 1] = -8
W1[544:600:6, 1] = -9
W1[:, 1] *= 6
b1[1] = -3
# unit 2: C+ down-right (lo table)
W1[3:60:6, 2] = [8,9,8,7,6,5,4,3,2,1]
W1[63:120:6, 2] = [7,8,9,8,7,6,5,4,3,2]
W1[123:180:6, 2] = [6,7,8,9,8,7,6,5,4,3]
W1[183:240:6, 2] = [5,6,7,8,9,8,7,6,5,4]
W1[243:300:6, 2] = [4,5,6,7,8,9,8,7,6,5]
W1[303:360:6, 2] = [3,4,5,6,7,8,9,8,7,6]
W1[363:420:6, 2] = [2,3,4,5,6,7,8,9,8,7]
W1[423:480:6, 2] = [1,2,3,4,5,6,7,8,9,8]
W1[483:540:6, 2] = [0,1,2,3,4,5,6,7,8,9]
W1[540:600:6, 2] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 2] *= 5
# unit 3: C- down-right (hi table)
W1[3:60:6, 3] = [9,9,9,8,7,6,5,4,3,2]
W1[63:120:6, 3] = [8,9,9,9,8,7,6,5,4,3]
W1[123:180:6, 3] = [7,8,9,9,9,8,7,6,5,4]
W1[183:240:6, 3] = [6,7,8,9,9,9,8,7,6,5]
W1[243:300:6, 3] = [5,6,7,8,9,9,9,8,7,6]
W1[303:360:6, 3] = [4,5,6,7,8,9,9,9,8,7]
W1[363:420:6, 3] = [3,4,5,6,7,8,9,9,9,8]
W1[423:480:6, 3] = [2,3,4,5,6,7,8,9,9,9]
W1[483:540:6, 3] = [1,2,3,4,5,6,7,8,9,9]
W1[540:600:6, 3] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 3] *= -5
# unit 4: C+ down-left
W1[3:60:6, 4] = [7,6,5,4,3,2,1,0,0,0]
W1[63:120:6, 4] = [6,5,4,3,2,1,0,0,0,1]
W1[123:180:6, 4] = [5,4,3,2,1,0,0,0,1,2]
W1[183:240:6, 4] = [4,3,2,1,0,0,0,1,2,3]
W1[243:300:6, 4] = [3,2,1,0,0,0,1,2,3,4]
W1[303:360:6, 4] = [2,1,0,0,0,1,2,3,4,5]
W1[363:420:6, 4] = [1,0,0,0,1,2,3,4,5,6]
W1[423:480:6, 4] = [0,0,0,1,2,3,4,5,6,7]
W1[483:540:6, 4] = [0,0,1,2,3,4,5,6,7,8]
W1[540:600:6, 4] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 4] *= 5
# unit 5: C- down-left
W1[3:60:6, 5] = [8,7,6,5,4,3,2,1,0,1]
W1[63:120:6, 5] = [7,6,5,4,3,2,1,0,1,2]
W1[123:180:6, 5] = [6,5,4,3,2,1,0,1,2,3]
W1[183:240:6, 5] = [5,4,3,2,1,0,1,2,3,4]
W1[243:300:6, 5] = [4,3,2,1,0,1,2,3,4,5]
W1[303:360:6, 5] = [3,2,1,0,1,2,3,4,5,6]
W1[363:420:6, 5] = [2,1,0,1,2,3,4,5,6,7]
W1[423:480:6, 5] = [1,0,1,2,3,4,5,6,7,8]
W1[483:540:6, 5] = [0,1,2,3,4,5,6,7,8,9]
W1[540:600:6, 5] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 5] *= -5
# unit 6: C+ up-right
W1[3:60:6, 6] = [9,8,7,6,5,4,3,2,1,0]
W1[63:120:6, 6] = [8,9,8,7,6,5,4,3,2,1]
W1[123:180:6, 6] = [7,8,9,8,7,6,5,4,3,2]
W1[183:240:6, 6] = [6,7,8,9,8,7,6,5,4,3]
W1[243:300:6, 6] = [5,6,7,8,9,8,7,6,5,4]
W1[303:360:6, 6] = [6,7,8,9,8,7,6,5,4,3]
W1[363:420:6, 6] = [7,8,9,8,7,6,5,4,3,2]
W1[423:480:6, 6] = [8,9,8,7,6,5,4,3,2,1]
W1[483:540:6, 6] = [9,8,7,6,5,4,3,2,1,0]
W1[540:600:6, 6] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 6] *= 5
# unit 7: C- up-right
W1[3:60:6, 7] = [9,9,8,7,6,5,4,3,2,1]
W1[63:120:6, 7] = [9,9,9,8,7,6,5,4,3,2]
W1[123:180:6, 7] = [8,9,9,9,8,7,6,5,4,3]
W1[183:240:6, 7] = [7,8,9,9,9,8,7,6,5,4]
W1[243:300:6, 7] = [6,7,8,9,9,9,8,7,6,5]
W1[303:360:6, 7] = [7,8,9,9,9,8,7,6,5,4]
W1[363:420:6, 7] = [8,9,9,9,8,7,6,5,4,3]
W1[423:480:6, 7] = [9,9,9,8,7,6,5,4,3,2]
W1[483:540:6, 7] = [9,9,8,7,6,5,4,3,2,1]
W1[540:600:6, 7] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 7] *= -5
# unit 8: C+ up-left
W1[3:60:6, 8] = [8,7,6,5,4,3,2,1,0,0]
W1[63:120:6, 8] = [7,6,5,4,3,2,1,0,0,0]
W1[123:180:6, 8] = [6,5,4,3,2,1,0,0,0,1]
W1[183:240:6, 8] = [5,4,3,2,1,0,0,0,1,2]
W1[243:300:6, 8] = [4,3,2,1,0,0,0,1,2,3]
W1[303:360:6, 8] = [5,4,3,2,1,0,0,0,1,2]
W1[363:420:6, 8] = [6,5,4,3,2,1,0,0,0,1]
W1[423:480:6, 8] = [7,6,5,4,3,2,1,0,0,0]
W1[483:540:6, 8] = [8,7,6,5,4,3,2,1,0,0]
W1[540:600:6, 8] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 8] *= 5
# unit 9: C- up-left
W1[3:60:6, 9] = [9,8,7,6,5,4,3,2,1,0]
W1[63:120:6, 9] = [8,7,6,5,4,3,2,1,0,1]
W1[123:180:6, 9] = [7,6,5,4,3,2,1,0,1,2]
W1[183:240:6, 9] = [6,5,4,3,2,1,0,1,2,3]
W1[243:300:6, 9] = [5,4,3,2,1,0,1,2,3,4]
W1[303:360:6, 9] = [6,5,4,3,2,1,0,1,2,3]
W1[363:420:6, 9] = [7,6,5,4,3,2,1,0,1,2]
W1[423:480:6, 9] = [8,7,6,5,4,3,2,1,0,1]
W1[483:540:6, 9] = [9,8,7,6,5,4,3,2,1,0]
W1[540:600:6, 9] = [0,-1,-2,-3,-4,-5,-6,-7,-8,-9]
W1[:, 9] *= -5
b1[2:10] = -2.5
# ===== Layer 2: AND(direction hypothesis, comparison) =====
W2[0, 0:8] = [8, 8, -8, -8, 8, 8, -8, -8]
W2[1, 0:8] = [8, 8, 8, 8, -8, -8, -8, -8]
W2[2, 0] = 8
W2[3, 1] = 8
W2[4, 2] = 8
W2[5, 3] = 8
W2[6, 4] = 8
W2[7, 5] = 8
W2[8, 6] = 8
W2[9, 7] = 8
b2[0:8] = -16
# ===== Output =====
W3[0, 3] = 20
W3[2, 3] = 20
W3[4, 3] = 20
W3[6, 3] = 20
W3[1, 1] = 20
W3[3, 1] = 20
W3[5, 1] = 20
W3[7, 1] = 20
b3[0:6] = [0, 60, -30, 60, -30, -30]
```