## Design

The policy is a paddle controller built from interpretable gates.

- **Ball in rows 0–4:** move the paddle toward the ball's column X.
- **Ball moving down in rows 5–8:** the ball reaches row 9 after c = 9 − Y more steps, so aim for L = X + c·DX, where DX = ±1 is the horizontal direction. Move right if P < L, left if P > L, otherwise stay.
- **Ball moving up in rows 5–8:** do nothing.

**Hidden layer 1** (8 units used, the rest are zero):
- h0 = tanh(0.25·(X − P)), where X is the ball column and P the paddle column.
- h1 = tanh(6·DX), DX = ball column − trail column.
- h2 = tanh(6·DY), DY = ball row − trail row (+1 means moving down).
- h3 = tanh(6·[ball in rows 5–8] − 3).
- h4–h7 = tanh(6·[ball in row Y] − 3) for Y = 5, 6, 7, 8.

**Hidden layer 2** (18 units used) are AND gates over (DX sign, DY sign, row indicator, threshold on h0):
- RR, RL, LL, LR for each Y ∈ {5..8}, with c = 9 − Y. RR moves right when X − P ≥ 1 − c. RL moves left when X − P ≤ −c − 1. LL moves left when X − P ≤ c − 1. LR moves right when X − P ≥ c + 1.
- TR and TL track the ball when it is outside rows 5–8 and X − P ≥ 1 or ≤ −1.

Each gate's bias is set so it fires only when all its inputs hold and h0 crosses its threshold.

**Output:** the right logit is 8 times the number of firing right gates plus 72, so it is 0 when none fire and 16 when one fires. The left logit works the same way. The other actions have logit 4. At most one gate fires at a time, so the softmax is close to deterministic.

**Limitations:** the lookahead ignores wall reflections, so it misjudges landings after a wall bounce. Rows 0–4 are tracked rather than predicted, and the paddle idles while the ball rises through rows 5–8. I could not test any of this.

```edits
# ---- layer 1 ----
# unit 0: h0 = tanh(0.25*(ball col - paddle col))
W1[9:600:60, 0] = 0.25
W1[15:600:60, 0] = 0.5
W1[21:600:60, 0] = 0.75
W1[27:600:60, 0] = 1
W1[33:600:60, 0] = 1.25
W1[39:600:60, 0] = 1.5
W1[45:600:60, 0] = 1.75
W1[51:600:60, 0] = 2
W1[57:600:60, 0] = 2.25
W1[540:600:6, 0] = [0, -0.25, -0.5, -0.75, -1, -1.25, -1.5, -1.75, -2, -2.25]
# unit 1: h1 = tanh(6*DX), DX = ball col - trail col
W1[9:600:60, 1] = 6
W1[15:600:60, 1] = 12
W1[21:600:60, 1] = 18
W1[27:600:60, 1] = 24
W1[33:600:60, 1] = 30
W1[39:600:60, 1] = 36
W1[45:600:60, 1] = 42
W1[51:600:60, 1] = 48
W1[57:600:60, 1] = 54
W1[10:600:60, 1] = -6
W1[16:600:60, 1] = -12
W1[22:600:60, 1] = -18
W1[28:600:60, 1] = -24
W1[34:600:60, 1] = -30
W1[40:600:60, 1] = -36
W1[46:600:60, 1] = -42
W1[52:600:60, 1] = -48
W1[58:600:60, 1] = -54
# unit 2: h2 = tanh(6*DY), DY = ball row - trail row
W1[63:120:6, 2] = 6
W1[123:180:6, 2] = 12
W1[183:240:6, 2] = 18
W1[243:300:6, 2] = 24
W1[303:360:6, 2] = 30
W1[363:420:6, 2] = 36
W1[423:480:6, 2] = 42
W1[483:540:6, 2] = 48
W1[543:600:6, 2] = 54
W1[64:120:6, 2] = -6
W1[124:180:6, 2] = -12
W1[184:240:6, 2] = -18
W1[244:300:6, 2] = -24
W1[304:360:6, 2] = -30
W1[364:420:6, 2] = -36
W1[424:480:6, 2] = -42
W1[484:540:6, 2] = -48
W1[544:600:6, 2] = -54
# unit 3: h3 = tanh(6*[ball in rows 5..8] - 3)
W1[303:540:6, 3] = 6
# units 4..7: h4..h7 = tanh(6*[ball in row 5..8] - 3)
W1[303:360:6, 4] = 6
W1[363:420:6, 5] = 6
W1[423:480:6, 6] = 6
W1[483:540:6, 7] = 6
b1[3:8] = -3

# ---- layer 2 (AND gates) ----
# units 0..3 RR (move right, lookahead), 4..7 RL (move left, right-moving ball),
# 8..11 LL (move left, lookahead), 12..15 LR (move right, left-moving ball),
# 16 TR (track right), 17 TL (track left)
W2[0, 0:4] = 100
W2[0, 4:12] = -100
W2[0, 12:17] = 100
W2[0, 17] = -100
W2[1, 0:8] = 200
W2[1, 8:16] = -200
W2[2, 0:16] = 200
W2[3, 16:18] = -100
W2[4, 0:16:4] = 200
W2[5, 1:16:4] = 200
W2[6, 2:16:4] = 200
W2[7, 3:16:4] = 200
b2[0:18] = [-529.7, -544.6, -564.2, -587.6, -680.9, -670.3, -655.5, -635.8, -529.7, -544.6, -564.2, -587.6, -680.9, -670.3, -655.5, -635.8, -111.75, -111.75]

# ---- output layer ----
# right logit: right gates (0..3, 12..16); left logit: left gates (4..11, 17)
W3[0:4, 3] = 8
W3[12:17, 3] = 8
W3[4:12, 1] = 8
W3[17, 1] = 8
b3[0:6] = [4, 72, 4, 72, 4, 4]
```