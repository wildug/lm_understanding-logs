**Design.** One hidden unit does nearly all the work, and the other 31 units are zero.

- **Layer 1, unit 0** computes D = 2·(ball column) − (trail column) − (paddle column), scaled by 3, then applies tanh. The trail is the ball's previous cell, so ball minus trail gives its horizontal direction, and 2·ball − trail is the column one step ahead. D is therefore the signed distance from the paddle to that predicted column.
- **Layer 2, unit 0** is a saturating amplifier, tanh(10·h1). It is about +1 when the paddle should move right, about −1 when it should move left, and 0 when aligned.
- **Output:** right gets +40·h2, left gets −40·h2, and no-op gets a +10 bias. If D ≠ 0 the paddle moves toward the target, and if D = 0 it stays. Up, down and fire stay at 0.

The ball and paddle each move one column per step, so a paddle that tracks the ball's next column at row 9 should intercept it. The one-cell lead gives a margin against a sticky action repeating an old move. The policy is deterministic apart from sticky actions. I could not run it, so the score is unverified.

```edits
# layer 1, unit 0: pre = 3 * (2*ball_col - trail_col - paddle_col)
# ball (channel 3): column c -> weight 6c, all rows
W1[9:600:60, 0] = 6
W1[15:600:60, 0] = 12
W1[21:600:60, 0] = 18
W1[27:600:60, 0] = 24
W1[33:600:60, 0] = 30
W1[39:600:60, 0] = 36
W1[45:600:60, 0] = 42
W1[51:600:60, 0] = 48
W1[57:600:60, 0] = 54
# trail (channel 4): column c -> weight -3c, all rows
W1[10:600:60, 0] = -3
W1[16:600:60, 0] = -6
W1[22:600:60, 0] = -9
W1[28:600:60, 0] = -12
W1[34:600:60, 0] = -15
W1[40:600:60, 0] = -18
W1[46:600:60, 0] = -21
W1[52:600:60, 0] = -24
W1[58:600:60, 0] = -27
# paddle (channel 0, row 9): column c -> weight -3c
W1[540:600:6, 0] = [0, -3, -6, -9, -12, -15, -18, -21, -24, -27]
# layer 2, unit 0: saturating sign of layer-1 unit 0
W2[0, 0] = 10
# output: right = +40, left = -40, no-op bias +10
W3[0, 3] = 40
W3[0, 1] = -40
b3[0] = 10
```