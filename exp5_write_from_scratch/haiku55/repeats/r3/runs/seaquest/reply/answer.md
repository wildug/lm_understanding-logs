**Design.** The network is a hand-built rule policy. Each row-specific hidden unit is an AND of "sub is in row r" with a feature of row r, so summing over rows picks out the sub's own row.

- **Layer 1, units 0–7 (diver to the left):** for row r, `tanh(0.3c+1.5 per sub cell + diver term − 9)`. The sub contributes ≈0.6·x_sub, and a diver in column c contributes (6−0.6c). Enemies cancel because they appear in both channel 1 and channel 2, and bullets push the unit negative. The result is ≈ +0.6·(x_sub − x_diver) when a diver is in the sub's row, and strongly negative otherwise.
- **Units 8–15 (diver to the right):** the mirror image of units 0–7.
- **Units 16–23 (danger in own row):** `tanh(sub cells + 2·danger cells − 3)`, where danger is channel 1 (fish, subs, bullets).
- **Unit 24 (oxygen low with a diver aboard):** fires when the diver bar is nonempty (cell (9,8)) and oxygen is under 40 (cell (9,1) off).
- **Unit 25 (vertical error):** `tanh(y_sub − 4)`, computed linearly from channel 0. It keeps the sub near row 4 and pushes it away from the top row, where a surfacing with no divers would end the episode.
- **Unit 26 (horizontal error):** `tanh(x_sub − 4.5)`, a mild centering force.
- **Layer 2:** the row sums are scaled and biased into roughly binary features. The oxygen unit saturates to ±1.
- **Output:** the left and right logits follow the diver-direction units plus a small centering term. Fire follows the danger feature; down gets a weaker dodge term from the same feature. Up follows the surfacing feature and the vertical restoring term, with a bias so it is near zero when inactive.

```edits
# ---------- layer 1 ----------
# units 0..7 : diver to the LEFT of the sub in row r (unit j = r-1)
#   ch0 weight 0.3c+1.5, ch2 (diver/enemy) weight 6-0.6c, ch1 (danger) weight 0.6c-6, bias -9
W1[60:120:6, 0] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[61:120:6, 0] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[62:120:6, 0] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[120:180:6, 1] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[121:180:6, 1] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[122:180:6, 1] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[180:240:6, 2] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[181:240:6, 2] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[182:240:6, 2] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[240:300:6, 3] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[241:300:6, 3] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[242:300:6, 3] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[300:360:6, 4] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[301:360:6, 4] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[302:360:6, 4] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[360:420:6, 5] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[361:420:6, 5] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[362:420:6, 5] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[420:480:6, 6] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[421:480:6, 6] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[422:480:6, 6] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]
W1[480:540:6, 7] = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.2]
W1[481:540:6, 7] = [-6, -5.4, -4.8, -4.2, -3.6, -3.0, -2.4, -1.8, -1.2, -0.6]
W1[482:540:6, 7] = [6, 5.4, 4.8, 4.2, 3.6, 3.0, 2.4, 1.8, 1.2, 0.6]

# units 8..15 : diver to the RIGHT of the sub in row r (unit j = 7+r)
#   ch0 weight 1.5-0.3c, ch2 weight 6+0.6c, ch1 weight -(6+0.6c), bias -9
W1[60:120:6, 8] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[61:120:6, 8] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[62:120:6, 8] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[120:180:6, 9] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[121:180:6, 9] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[122:180:6, 9] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[180:240:6, 10] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[181:240:6, 10] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[182:240:6, 10] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[240:300:6, 11] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[241:300:6, 11] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[242:300:6, 11] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[300:360:6, 12] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[301:360:6, 12] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[302:360:6, 12] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[360:420:6, 13] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[361:420:6, 13] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[362:420:6, 13] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[420:480:6, 14] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[421:480:6, 14] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[422:480:6, 14] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]
W1[480:540:6, 15] = [1.5, 1.2, 0.9, 0.6, 0.3, 0, -0.3, -0.6, -0.9, -1.2]
W1[481:540:6, 15] = [-6, -6.6, -7.2, -7.8, -8.4, -9.0, -9.6, -10.2, -10.8, -11.4]
W1[482:540:6, 15] = [6, 6.6, 7.2, 7.8, 8.4, 9.0, 9.6, 10.2, 10.8, 11.4]

# units 16..23 : danger (channel 1) in own row r (unit j = 15+r): sub cells 1, danger 2, bias -3
W1[60:120:6, 16] = 1
W1[61:120:6, 16] = 2
W1[120:180:6, 17] = 1
W1[121:180:6, 17] = 2
W1[180:240:6, 18] = 1
W1[181:240:6, 18] = 2
W1[240:300:6, 19] = 1
W1[241:300:6, 19] = 2
W1[300:360:6, 20] = 1
W1[301:360:6, 20] = 2
W1[360:420:6, 21] = 1
W1[361:420:6, 21] = 2
W1[420:480:6, 22] = 1
W1[421:480:6, 22] = 2
W1[480:540:6, 23] = 1
W1[481:540:6, 23] = 2

# unit 24 : diver carried (diver bar cell (9,8)) AND oxygen < 40 (oxygen bar cell (9,1) off)
W1[593, 24] = 2
W1[551, 24] = -2

# unit 25 : vertical error = tanh(y_sub - 4); ch0 cells in row r weight r/2
W1[60:120:6, 25] = 0.5
W1[120:180:6, 25] = 1
W1[180:240:6, 25] = 1.5
W1[240:300:6, 25] = 2
W1[300:360:6, 25] = 2.5
W1[360:420:6, 25] = 3
W1[420:480:6, 25] = 3.5
W1[480:540:6, 25] = 4

# unit 26 : horizontal error = tanh(x_sub - 4.5); ch0 cells in column c weight c/2
W1[6:600:60, 26] = 0.5
W1[12:600:60, 26] = 1
W1[18:600:60, 26] = 1.5
W1[24:600:60, 26] = 2
W1[30:600:60, 26] = 2.5
W1[36:600:60, 26] = 3
W1[42:600:60, 26] = 3.5
W1[48:600:60, 26] = 4
W1[54:600:60, 26] = 4.5

b1[0:16] = -9
b1[16:24] = -3
b1[24] = -1
b1[25] = -4
b1[26] = -4.5

# ---------- layer 2 (units 0..5 are used; the rest stay zero) ----------
# h2[0] ~ diver-left in own row, h2[1] ~ diver-right, h2[2] ~ danger in own row
W2[0:8, 0] = 0.25
b2[0] = 2
W2[8:16, 1] = 0.25
b2[1] = 2
W2[16:24, 2] = 0.25
b2[2] = 2
# h2[3] ~ surfacing trigger (saturated +-1)
W2[24, 3] = 4
# h2[4] ~ vertical error, h2[5] ~ horizontal error
W2[25, 4] = 2
W2[26, 5] = 2

# ---------- output logits (cols: 0 noop, 1 left, 2 up, 3 right, 4 down, 5 fire) ----------
W3[0, 1] = 10       # diver to the left  -> left
W3[1, 3] = 10       # diver to the right -> right
W3[2, 5] = 10       # danger in own row  -> fire
W3[2, 4] = 6        # danger in own row  -> dodge down
W3[3, 2] = 5        # surfacing trigger  -> up
b3[2] = 5           # up bias: cancels the 5*(-1) when the trigger is off
W3[4, 2] = 4        # below centre -> up
W3[4, 4] = -4       # below centre -> not down (and reversed above centre)
W3[5, 1] = 2        # right of centre -> left
W3[5, 3] = -2       # right of centre -> not right
```