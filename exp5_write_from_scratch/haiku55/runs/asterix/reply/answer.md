**Design**

- **Key structure:** Each row holds at most one entity, and only the entity in the player's row can hit the player horizontally. The policy is therefore row-local:
  1. If an enemy shares my row, step vertically toward the middle (up if row ≥ 5, down if row ≤ 4).
  2. Otherwise, if treasure shares my row, step horizontally toward it.
  3. Otherwise, no-op.
- **Layer 1 (units 0–24):**
  - Units 0–7, `threat_r`: `tanh(6·[player in row r] + 6·[enemy in row r] − 9)`. This is +1 only when both hold.
  - Units 8–15, `goldR_r`: gated on the player being in row r, with per-column weights 20−2c on player cells and 20+2c on treasure cells, bias −41. This gives `tanh(2·(gold_col − player_col − ½))`, which is ≈+1 when treasure is strictly right of me in my row and ≈−1 otherwise.
  - Units 16–23, `goldL_r`: the mirror image.
  - Unit 24: `tanh(3·(player_row − 4.5))`, whose sign gives the board half.
  - Units 25–31 are unused.
- **Layer 2:**
  - `h2[1] = tanh(4·Σthreat + 4·u24 + 22)`: an AND that is +1 only when threatened and in the lower half. The threat sum is ≈−6 when threatened and ≈−8 otherwise.
  - `h2[2]`: the same with −4·u24, for threatened and in the upper half.
  - `h2[3] = tanh(4·ΣgoldR + 28)` and `h2[4]` for goldL: an OR over rows, which works because only the player's row is gated on.
- **Output:** logits are up = 6·h2[1], down = 6·h2[2], right = 6·h2[3], left = 6·h2[4], and no-op = fire = 0. When idle, all moves sit at about −6, so no-op dominates. When triggered, the action sits at about +6 and is chosen with high probability despite sampling.
- **Known gaps:** The dodge does not check the adjacent row, so it can step into an enemy there. There is no distance limit, so the player dodges distant enemies too. There is no vertical search for treasure rows. I expect a modest positive score, not expert play.

```edits
# ---- layer 1, units 0..7: threat_r = player and an enemy share row r (unit = r-1)
# channel 0 = player, channel 1 = enemy; row r cells start at r*60, column c at +6c
W1[60:120:6, 0] = 6
W1[61:120:6, 0] = 6
W1[120:180:6, 1] = 6
W1[121:180:6, 1] = 6
W1[180:240:6, 2] = 6
W1[181:240:6, 2] = 6
W1[240:300:6, 3] = 6
W1[241:300:6, 3] = 6
W1[300:360:6, 4] = 6
W1[301:360:6, 4] = 6
W1[360:420:6, 5] = 6
W1[361:420:6, 5] = 6
W1[420:480:6, 6] = 6
W1[421:480:6, 6] = 6
W1[480:540:6, 7] = 6
W1[481:540:6, 7] = 6
b1[0:8] = -9

# ---- layer 1, units 8..15: goldR_r = treasure strictly right of player in row r
# channel 0 = player (weight 20-2c), channel 2 = gold (weight 20+2c), bias -41
W1[60:120:6, 8] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[62:120:6, 8] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[120:180:6, 9] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[122:180:6, 9] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[180:240:6, 10] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[182:240:6, 10] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[240:300:6, 11] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[242:300:6, 11] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[300:360:6, 12] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[302:360:6, 12] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[360:420:6, 13] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[362:420:6, 13] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[420:480:6, 14] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[422:480:6, 14] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[480:540:6, 15] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[482:540:6, 15] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]

# ---- layer 1, units 16..23: goldL_r = treasure strictly left of player in row r
# channel 0 = player (weight 20+2c), channel 2 = gold (weight 20-2c), bias -41
W1[60:120:6, 16] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[62:120:6, 16] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[120:180:6, 17] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[122:180:6, 17] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[180:240:6, 18] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[182:240:6, 18] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[240:300:6, 19] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[242:300:6, 19] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[300:360:6, 20] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[302:360:6, 20] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[360:420:6, 21] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[362:420:6, 21] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[420:480:6, 22] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[422:480:6, 22] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
W1[480:540:6, 23] = [20, 22, 24, 26, 28, 30, 32, 34, 36, 38]
W1[482:540:6, 23] = [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]
b1[8:24] = -41

# ---- layer 1, unit 24: player row, centred: tanh(3*(row-4.5))
W1[60:120:6, 24] = 3
W1[120:180:6, 24] = 6
W1[180:240:6, 24] = 9
W1[240:300:6, 24] = 12
W1[300:360:6, 24] = 15
W1[360:420:6, 24] = 18
W1[420:480:6, 24] = 21
W1[480:540:6, 24] = 24
b1[24] = -13.5

# ---- layer 2
# h2[1] = AND(threatened, lower half): tanh(4*sum(threat) + 4*u24 + 22)
W2[0:8, 1] = 4
W2[24, 1] = 4
b2[1] = 22
# h2[2] = AND(threatened, upper half)
W2[0:8, 2] = 4
W2[24, 2] = -4
b2[2] = 22
# h2[3] = treasure to the right in my row (OR over rows)
W2[8:16, 3] = 4
b2[3] = 28
# h2[4] = treasure to the left in my row
W2[16:24, 4] = 4
b2[4] = 28

# ---- output logits: 0 no-op, 1 left, 2 up, 3 right, 4 down, 5 fire (b3 stays 0)
W3[1, 2] = 6     # dodge up
W3[2, 4] = 6     # dodge down
W3[3, 3] = 6     # chase right
W3[4, 1] = 6     # chase left
```