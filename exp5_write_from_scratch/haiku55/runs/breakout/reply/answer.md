**Design**

The policy tracks the ball's column. The paddle moves toward the ball's column and stays put when aligned. If the paddle is within one cell of the ball when the ball reaches the bottom row, the ball is always caught, and only sticky-action slips cause occasional misses.

The network uses only the paddle and ball channels (the trail is ignored):

- **Layer 1, units 0-9 (ball-column detectors):** unit c sums the ball channel over column c (weight 4, bias -2). It outputs about +0.96 if the ball is in column c and -0.96 otherwise.
- **Layer 1, units 10-19 (paddle-column detectors):** unit 10+c reads the paddle cell at row 9, column c, in the same way.
- **Layer 1, units 20-31:** unused, left at 0.
- **Layer 2, unit 0 (G1):** tanh(3.08·(ball_x − paddle_x) − 1.54). Weights 1.6·c on the ball detectors and −1.6·c on the paddle detectors make the offsets cancel. G1 ≈ +0.91 when the ball is at least one column right of the paddle and ≈ −0.91 otherwise.
- **Layer 2, unit 1 (G2):** the mirror image, ≈ +0.91 when the ball is at least one column left of the paddle.
- **Output:** right = 4·(G1−G2), left = −4·(G1−G2), and no-op = −6·(G1+G2). The no-op logit is large (≈ 11) only when aligned, which keeps the paddle still and avoids sticky-action drift. up, down and fire stay at 0.

```edits
# layer 1: units 0..9 = ball in column c ; units 10..19 = paddle in column c
W1[3:600:60, 0] = 4
W1[9:600:60, 1] = 4
W1[15:600:60, 2] = 4
W1[21:600:60, 3] = 4
W1[27:600:60, 4] = 4
W1[33:600:60, 5] = 4
W1[39:600:60, 6] = 4
W1[45:600:60, 7] = 4
W1[51:600:60, 8] = 4
W1[57:600:60, 9] = 4
W1[540, 10] = 4
W1[546, 11] = 4
W1[552, 12] = 4
W1[558, 13] = 4
W1[564, 14] = 4
W1[570, 15] = 4
W1[576, 16] = 4
W1[582, 17] = 4
W1[588, 18] = 4
W1[594, 19] = 4
b1[0:20] = -2
# layer 2: unit 0 = G1 (ball right of paddle), unit 1 = G2 (ball left of paddle)
W2[0:10, 0] = [0, 1.6, 3.2, 4.8, 6.4, 8.0, 9.6, 11.2, 12.8, 14.4]
W2[10:20, 0] = [0, -1.6, -3.2, -4.8, -6.4, -8.0, -9.6, -11.2, -12.8, -14.4]
W2[0:10, 1] = [0, -1.6, -3.2, -4.8, -6.4, -8.0, -9.6, -11.2, -12.8, -14.4]
W2[10:20, 1] = [0, 1.6, 3.2, 4.8, 6.4, 8.0, 9.6, 11.2, 12.8, 14.4]
b2[0:2] = -1.54
# output: 0 no-op, 1 left, 3 right
W3[0, 3] = 4
W3[1, 3] = -4
W3[0, 1] = -4
W3[1, 1] = 4
W3[0, 0] = -6
W3[1, 0] = -6
```